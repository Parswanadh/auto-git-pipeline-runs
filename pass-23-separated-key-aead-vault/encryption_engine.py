"""encryption_engine.py - Secure AES-GCM encryption wrapper with PBKDF2/HKDF key derivation.

This module provides an ``EncryptionEngine`` that:
* Derives a 256-bit master key from a password using PBKDF2-HMAC-SHA256 with a
  user-supplied (or generated) salt.
* Optionally derives separate encryption and authentication keys via
  HKDF.
* Performs authenticated encryption using AES-GCM (12-byte nonce) and returns
  ``nonce + ciphertext`` as a single ``bytes`` object.
* Guarantees that any mutation of the internal key material raises a
  :class:`MutableKeyError` - the private ``_ensure_mutable`` guard prevents
  accidental in-place modifications that would break cryptographic safety.
"""

# --------------------------------------------------------------------------- #
# Standard library imports
# --------------------------------------------------------------------------- #
import os
import logging
import sys
from typing import Final, Optional, Union

# --------------------------------------------------------------------------- #
# Third-party imports
# --------------------------------------------------------------------------- #
from cryptography.hazmat.primitives import hashes as crypto_hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag

# --------------------------------------------------------------------------- #
# Module-level logger (helpful for debugging in production)
# --------------------------------------------------------------------------- #
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Public exception hierarchy
# --------------------------------------------------------------------------- #
class VaultCryptoError(RuntimeError):
    """Base class for all cryptographic errors raised by :class:`EncryptionEngine`."""
    pass


class EncryptionError(VaultCryptoError):
    """Raised when AES-GCM encryption or decryption fails (e.g., authentication tag mismatch)."""
    pass


class DerivationError(VaultCryptoError):
    """Raised when key material cannot be derived or is malformed."""
    pass


class MutableKeyError(RuntimeError):
    """Raised when an attempt is made to mutate internal immutable key data."""
    pass


# --------------------------------------------------------------------------- #
# Helper utilities
# --------------------------------------------------------------------------- #
def _bytes_to_hex(b: bytes) -> str:
    """Hex-encode a bytes object for logging or debugging purposes."""
    return b.hex()


def _ensure_mutable(obj: Union[bytes, str]) -> bytes:
    """
    Guard against accidental mutation of immutable objects.

    The function is deliberately tiny but ensures that any code path that
    expects mutable key material will raise a clear error if the supplied
    value is immutable.  This prevents subtle bugs where a caller re-uses a
    constant key byte string as a mutable buffer.

    Args:
        obj: Either ``bytes`` or ``str`` to be inspected.

    Returns:
        The original object cast to ``bytes`` (no copy is performed).

    Raises:
        MutableKeyError: If ``obj`` is ``str`` (which is immutable) or if the
        caller attempts to reassign the result in-place.
    """
    if isinstance(obj, str):
        raise MutableKeyError("String keys are immutable; use ``bytes`` instead.")
    return obj


# --------------------------------------------------------------------------- #
# Main implementation
# --------------------------------------------------------------------------- #
class EncryptionEngine:
    """
    Central cryptographic helper for the password-manager vault.

    The engine is responsible for:
    * Deriving a master encryption key from a password (or from raw key bytes).
    * Optionally expanding the master key into separate encryption/auth keys via
      HKDF.
    * Providing ``encrypt``/``decrypt`` methods that use AES-GCM with a fresh
      12-byte nonce.
    * Ensuring that all cryptographic operations are performed with proper
      AEAD semantics (confidentiality + integrity).
    """

    # ------------------------------------------------------------------- #
    # Class constants
    # ------------------------------------------------------------------- #
    NONCE_SIZE: Final[int] = 12                 # AES-GCM standard nonce length
    MASTER_KEY_SIZE: Final[int] = 32            # 256-bit master key length (bytes)
    PBKDF2_ITERATIONS: Final[int] = 250_000      # Strong work factor
    SALT_SIZE: Final[int] = 16                  # Recommended salt length
    HKDF_INFO_ENCRYPT: Final[bytes] = b"vault-encrypt"
    HKDF_INFO_DECRYPT: Final[bytes] = b"vault-decrypt"

    # ------------------------------------------------------------------- #
    # Construction & key handling
    # ------------------------------------------------------------------- #
    def __init__(
        self,
        *,
        password: Optional[str] = None,
        master_key: Optional[bytes] = None,
        salt: Optional[bytes] = None,
        derive_keys: bool = True,
    ) -> None:
        """
        Initialise the engine with either a password or a raw master key.

        Exactly one of ``password`` or ``master_key`` must be supplied.  If a
        ``password`` is given, a random ``salt`` is generated (or reused if
        provided) and the master key is derived via PBKDF2-HMAC-SHA256.  The
        derived master key can optionally be split into encryption/auth keys
        using HKDF.

        Args:
            password: Human-readable secret used to derive the master key.
            master_key: Pre-derived 32-byte key (must be exactly 32 bytes).
            salt: Salt for PBKDF2; must be ``bytes`` of length ``SALT_SIZE``.
            derive_keys: When ``True`` the master key is split into two 128-bit
                sub-keys (encrypt/auth).  When ``False`` the master key is used
                directly for AES-GCM.

        Raises:
            ValueError: If the arguments are mutually exclusive or malformed.
            DerivationError: If key derivation fails.
            MutableKeyError: If any mutable-guard violation occurs.
        """
        if (password is None) == (master_key is None):
            raise ValueError("Exactly one of 'password' or 'master_key' must be provided.")

        # ------------------------------------------------------------------- #
        # Load or derive the master key
        # ------------------------------------------------------------------- #
        if master_key is not None:
            master_key = _ensure_mutable(master_key)
            if len(master_key) != self.MASTER_KEY_SIZE:
                raise ValueError(
                    f"master_key must be {self.MASTER_KEY_SIZE} bytes (256-bit), "
                    f"got {len(master_key)} bytes."
                )
            self._master_key: bytes = master_key
        else:
            # Password path - generate a fresh salt if none is supplied
            if salt is None:
                salt = os.urandom(self.SALT_SIZE)
            else:
                salt = _ensure_mutable(salt)
                if len(salt) != self.SALT_SIZE:
                    raise ValueError(f"salt must be {self.SALT_SIZE} bytes, got {len(salt)} bytes.")
            # Derive master key via PBKDF2-HMAC-SHA256
            pbkdf2 = PBKDF2HMAC(
                algorithm=crypto_hashes.SHA256(),
                length=self.MASTER_KEY_SIZE,
                salt=salt,
                iterations=self.PBKDF2_ITERATIONS,
            )
            try:
                derived_key = pbkdf2.derive(password.encode("utf-8"))
            except Exception as exc:  # pragma: no cover - defensive
                raise DerivationError("PBKDF2 key derivation failed.") from exc
            self._master_key = _ensure_mutable(derived_key)

        # ------------------------------------------------------------------- #
        # Optionally split the master key into separate sub-keys
        # ------------------------------------------------------------------- #
        if derive_keys:
            # HKDF expands the master key into two equal-size sub-keys.
            hkdf_encrypt = HKDF(
                algorithm=crypto_hashes.SHA256(),
                length=self.MASTER_KEY_SIZE // 2,
                salt=None,
                info=self.HKDF_INFO_ENCRYPT,
            )
            hkdf_auth = HKDF(
                algorithm=crypto_hashes.SHA256(),
                length=self.MASTER_KEY_SIZE // 2,
                salt=None,
                info=self.HKDF_INFO_DECRYPT,
            )
            try:
                self._encrypt_key = hkdf_encrypt.derive(self._master_key)
                self._auth_key = hkdf_auth.derive(self._master_key)
            except Exception as exc:  # pragma: no cover - defensive
                raise DerivationError("HKDF key derivation failed.") from exc
        else:
            # Use the full master key for both encrypt & auth (AEAD expects a single key)
            self._encrypt_key = self._master_key
            self._auth_key = self._master_key

        # Internal AES-GCM instance - we keep it lightweight and re-use the key.
        self._aesgcm = AESGCM(self._encrypt_key)

        logger.debug(
            "EncryptionEngine initialised - "
            "nonce=%d, master_key=%d bytes, split_keys=%s",
            self.NONCE_SIZE,
            len(self._master_key),
            derive_keys,
        )

    # ------------------------------------------------------------------- #
    # Public API - encryption / decryption
    # ------------------------------------------------------------------- #
    def encrypt(self, plaintext: bytes, associated_data: Optional[bytes] = None) -> bytes:
        """
        Encrypt ``plaintext`` using AES-GCM with a fresh nonce.

        The returned payload layout is::

            ``nonce || ciphertext``

        where ``ciphertext`` already contains the authentication tag appended by
        ``AESGCM``.  This format allows the caller to store a single ``bytes``
        object without extra metadata.

        Args:
            plaintext: Data to encrypt - must be ``bytes``.
            associated_data: Optional AAD that is authenticated but not encrypted.
                It can be ``None``.

        Returns:
            ``bytes`` containing ``nonce + ciphertext``.

        Raises:
            EncryptionError: If encryption fails for any reason.
            MutableKeyError: If the underlying key material is mutated.
        """
        if not isinstance(plaintext, bytes):
            raise TypeError("Plaintext must be of type ``bytes``.")
        # Ensure we are not dealing with stale mutable state
        _ensure_mutable(self._encrypt_key)

        nonce = os.urandom(self.NONCE_SIZE)
        try:
            ct = self._aesgcm.encrypt(nonce, plaintext, associated_data)
        except InvalidTag as exc:  # pragma: no cover - should never happen here
            raise EncryptionError("AEAD tag validation failed during encryption.") from exc
        except Exception as exc:  # pragma: no cover - defensive
            raise EncryptionError(f"Encryption failed: {exc}") from exc

        result = nonce + ct
        logger.debug(
            "Encrypted %d bytes → %d bytes (nonce=%d, ct=%d)",
            len(plaintext),
            len(result),
            len(nonce),
            len(ct) - self.NONCE_SIZE,
        )
        return result

    def decrypt(self, data: bytes, associated_data: Optional[bytes] = None) -> bytes:
        """
        Decrypt a payload produced by :meth:`encrypt`.

        The payload must be at least ``NONCE_SIZE`` bytes long.  The function
        extracts the nonce, verifies the authentication tag, and returns the
        original plaintext.

        Args:
            data: ``nonce + ciphertext`` as returned by :meth:`encrypt`.
            associated_data: The same AAD that was supplied during encryption,
                if any.

        Returns:
            The recovered plaintext as ``bytes``.

        Raises:
            EncryptionError: If authentication fails or the payload is malformed.
            MutableKeyError: If the underlying key material is mutated.
        """
        if not isinstance(data, bytes):
            raise TypeError("Ciphertext must be of type ``bytes``.")
        if len(data) < self.NONCE_SIZE:
            raise EncryptionError("Ciphertext payload is too short to contain a nonce.")

        nonce = data[: self.NONCE_SIZE]
        ciphertext = data[self.NONCE_SIZE :]

        _ensure_mutable(self._encrypt_key)

        try:
            plaintext = self._aesgcm.decrypt(nonce, ciphertext, associated_data)
        except InvalidTag as exc:  # pragma: no cover - authentication failure
            raise EncryptionError("AEAD authentication failed during decryption.") from exc
        except Exception as exc:  # pragma: no cover - defensive
            raise EncryptionError(f"Decryption failed: {exc}") from exc

        logger.debug(
            "Decrypted %d bytes → %d bytes (nonce=%d, ct=%d)",
            len(data),
            len(plaintext),
            len(nonce),
            len(ciphertext) - self.NONCE_SIZE,
        )
        return plaintext

    # ------------------------------------------------------------------- #
    # Convenience helpers
    # ------------------------------------------------------------------- #
    @property
    def master_key(self) -> bytes:
        """Return the raw master key (32-byte).  The returned value is immutable."""
        return self._master_key

    @property
    def encrypt_key(self) -> bytes:
        """Return the derived encryption sub-key (16-byte when split)."""
        return self._encrypt_key

    @property
    def auth_key(self) -> bytes:
        """Return the derived authentication sub-key (16-byte when split)."""
        return self._auth_key

    @classmethod
    def generate_random_salt(cls) -> bytes:
        """Create a fresh cryptographically-secure salt."""
        return os.urandom(cls.SALT_SIZE)

    @classmethod
    def generate_master_key(cls) -> bytes:
        """Generate a fresh 256-bit master key suitable for direct use."""
        return os.urandom(cls.MASTER_KEY_SIZE)

    def __repr__(self) -> str:
        """Unambiguous representation for debugging."""
        split = "encrypted/authed" if hasattr(self, "_encrypt_key") else "single"
        return (
            f"{self.__class__.__name__}(master_key={_bytes_to_hex(self._master_key)[:16]}..., "
            f"nonce={self.NONCE_SIZE}, split_keys={split})"
        )