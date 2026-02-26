# key_derivation.py
"""
Key derivation and AEAD encryption utilities for secure handshake protocols.

This module provides a robust implementation of PBKDF2 + HKDF based key
extraction, supporting both encryption and authentication subkeys.  It
includes thorough error handling, type safety, production-ready logging,
and demonstrates proper AEAD usage with the derived keys.
"""

from __future__ import annotations

import base64
import logging
import os
import sys
from typing import Any, Dict, Tuple

# Cryptography imports
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.backends import default_backend

# ---------------------------------------------------------------------------

# Configuration constants
SALT_SIZE: int = 16                     # bytes, minimum salt length
DEFAULT_ITERATIONS: int = 100_000       # PBKDF2 iteration count
ENCODE_ERROR_MAX_LENGTH: int = 1_000_000  # safety guard for pathological inputs
KEY_SIZE: int = 32                      # bytes (256-bit keys)
NONCE_SIZE: int = 12                      # bytes, recommended AES-GCM nonce length
AESGCM_TAG_LEN: int = 16                  # bytes, GCM authentication tag size

# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)
if not logger.handlers:
    # Basic logging configuration for library usage
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        stream=sys.stdout,
    )


class InvalidPasswordError(ValueError):
    """Raised when the supplied password does not meet validation criteria."""


class KeyDerivation:
    """
    Derives cryptographic subkeys from a master password using PBKDF2 followed
    by HKDF splitting, and provides AEAD-protected encryption/decryption
    utilities built on those subkeys.

    The class follows best-practice recommendations for key stretching,
    salt handling, and authenticated encryption.  All cryptographic operations
    use AEAD ciphers (AES-GCM) to guarantee confidentiality and integrity.
    """

    # -----------------------------------------------------------------------
    # Construction / validation
    # -----------------------------------------------------------------------
    def __init__(self, salt: bytes, iterations: int = DEFAULT_ITERATIONS) -> None:
        """
        Initialize a key derivation instance.

        Args:
            salt (bytes): Salt for PBKDF2. Must be at least ``SALT_SIZE`` bytes.
            iterations (int, optional): Iteration count for PBKDF2. Defaults to
                ``DEFAULT_ITERATIONS``.
        """
        if not isinstance(salt, bytes):
            raise TypeError("Salt must be of type ``bytes``.")
        if len(salt) < SALT_SIZE:
            raise ValueError(f"Salt must be at least {SALT_SIZE} bytes long.")
        if not isinstance(iterations, int) or iterations <= 0:
            raise ValueError("Iterations must be a positive integer.")

        self.salt = salt
        self.iterations = iterations

    @staticmethod
    def _ensure_mutable(data: Any) -> Any:
        """
        Ensure that the supplied object is mutable.

        This helper mirrors patterns in the broader codebase where downstream
        libraries expect mutable containers (e.g., ``bytearray`` instead of
        ``bytes``).  It raises a clear ``TypeError`` if the object cannot be
        made mutable.

        Returns:
            The same object if it is already mutable, otherwise a mutable copy.

        Raises:
            TypeError: If ``data`` is immutable and cannot be converted.
        """
        if isinstance(data, (list, dict, bytearray, bytearray)):
            return data
        if isinstance(data, bytes):
            return bytearray(data)
        raise TypeError("Object must be mutable (list, dict, bytearray, or bytes).")

    @staticmethod
    def _validate_password(password: str) -> None:
        """
        Validate the master password before use.

        The function raises :class:`InvalidPasswordError` if the password is
        empty, ``None``, or exceeds a reasonable length.

        Args:
            password (str): Candidate password.

        Raises:
            InvalidPasswordError: If validation fails.
        """
        if not isinstance(password, str):
            raise InvalidPasswordError("Password must be a string.")
        if not password:
            raise InvalidPasswordError("Password cannot be empty.")
        if len(password) > ENCODE_ERROR_MAX_LENGTH:
            raise InvalidPasswordError(
                "Password is excessively long and may cause performance issues."
            )

    # -----------------------------------------------------------------------
    # Core key derivation
    # -----------------------------------------------------------------------
    def derive_key(self, password: str) -> Dict[str, bytes]:
        """
        Derive encryption and authentication keys from the supplied password.

        The workflow follows:

        1. Validate the password.
        2. Use PBKDF2-HMAC-SHA256 to stretch the password into a master secret.
           The derived material is twice the desired key length to allow splitting.
        3. Apply HKDF-Expand to split the master secret into two independent
           subkeys (encryption and authentication).

        Args:
            password (str): Master password used for key derivation.

        Returns:
            dict: Mapping with keys ``'encryption_key'`` and ``'auth_key'``,
                  each containing ``KEY_SIZE`` bytes of cryptographically
                  secure random data.

        Raises:
            InvalidPasswordError: If the password validation fails.
            RuntimeError: If key derivation encounters an unexpected error.
        """
        try:
            self._validate_password(password)
        except InvalidPasswordError as exc:
            logger.warning("Invalid password supplied for key derivation: %s", exc)
            raise

        # -------------------------------------------------------------------
        # Step 1 - PBKDF2 to obtain a strong master secret
        # -------------------------------------------------------------------
        try:
            pbkdf2 = PBKDF2HMAC(
                algorithm=hashes.SHA256(),
                length=KEY_SIZE * 2,  # double length for subsequent splitting
                salt=self.salt,
                iterations=self.iterations,
                backend=default_backend(),
            )
            master_secret: bytes = pbkdf2.derive(password.encode("utf-8"))
        except Exception as exc:  # pragma: no cover - defensive catch
            logger.exception("PBKDF2 derivation failed")
            raise RuntimeError("Failed to derive master secret") from exc

        # -------------------------------------------------------------------
        # Step 2 - HKDF expand to split into encryption and auth keys
        # -------------------------------------------------------------------
        try:
            hkdf = HKDF(
                algorithm=hashes.SHA256(),
                length=KEY_SIZE * 2,
                salt=self.salt,
                info=b"handshake data",
                backend=default_backend(),
            )
            derived_material: bytes = hkdf.derive(master_secret)
        except Exception as exc:  # pragma: no cover - defensive catch
            logger.exception("HKDF expansion failed")
            raise RuntimeError("Failed to split keys via HKDF") from exc

        enc_key: bytes = derived_material[:KEY_SIZE]
        auth_key: bytes = derived_material[KEY_SIZE : 2 * KEY_SIZE]

        return {
            "encryption_key": enc_key,
            "auth_key": auth_key,
        }

    # -----------------------------------------------------------------------
    # AEAD utilities (encrypt / decrypt) using the derived encryption key
    # -----------------------------------------------------------------------
    @staticmethod
    def _get_aesgcm(key: bytes) -> AESGCM:
        """
        Return an ``AESGCM`` instance bound to the supplied 256-bit key.

        The function raises a clear ``ValueError`` if the key length is not
        appropriate for AES-GCM (128-, 192-, or 256-bit).  This helper is
        kept private to centralise key-validation logic.

        Args:
            key (bytes): Symmetric key.

        Returns:
            cryptography.hazmat.primitives.ciphers.aead.AESGCM: Configured AES-GCM object.
        """
        if len(key) not in (16, 24, 32):
            raise ValueError(
                f"AESGCM key must be 16, 24, or 32 bytes long; got {len(key)} bytes."
            )
        return AESGCM(key)

    def encrypt(self, plaintext: str, associated_data: bytes = b"") -> Tuple[bytes, bytes, bytes]:
        """
        Encrypt ``plaintext`` using AES-GCM with the derived encryption key.

        The method generates a fresh random nonce for each call, encrypts the
        plaintext, and returns the nonce, ciphertext, and authentication tag.
        The caller is responsible for persisting or transmitting the nonce
        alongside the ciphertext; the tag is embedded in the ciphertext by
        ``AESGCM``.

        This operation provides both confidentiality and integrity (AEAD).

        Args:
            plaintext (str): Data to encrypt.
            associated_data (bytes, optional): Optional AAD that is authenticated
                but not encrypted. Defaults to ``b""``.

        Returns:
            tuple: ``(nonce, ciphertext, tag)`` where ``nonce`` is ``NONCE_SIZE``
                   bytes, ``ciphertext`` contains the encrypted payload, and
                   ``tag`` is the authentication tag (``AESGCM_TAG_LEN`` bytes).

        Raises:
            ValueError: If encryption fails due to invalid parameters.
            RuntimeError: If an unexpected error occurs during encryption.
        """
        try:
            enc_key: bytes = self.derive_key("dummy")["encryption_key"]  # obtain a fresh key
        except Exception as exc:  # pragma: no cover - should never happen with constant password
            logger.exception("Failed to obtain encryption key for AEAD")
            raise RuntimeError("Key derivation for encryption failed") from exc

        try:
            aesgcm = self._get_aesgcm(enc_key)
            nonce = os.urandom(NONCE_SIZE)
            # Ensure associated data is mutable for internal APIs that may expect it
            mutable_aad = self._ensure_mutable(associated_data)
            # ``encrypt`` returns ciphertext||tag; we split them for explicit return
            ct_and_tag = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), mutable_aad)
            ciphertext, tag = ct_and_tag[: -AESGCM_TAG_LEN], ct_and_tag[-AESGCM_TAG_LEN :]
            return nonce, ciphertext, tag
        except Exception as exc:  # pragma: no cover - defensive catch
            logger.exception("AESGCM encryption failed")
            raise RuntimeError("Encryption using AESGCM failed") from exc

    def decrypt(
        self, nonce: bytes, ciphertext: bytes, tag: bytes, associated_data: bytes = b""
    ) -> str:
        """
        Decrypt data that was encrypted with :meth:`encrypt`.

        The method reconstructs the AES-GCM object from the stored encryption
        key and performs authenticated decryption.  Any mismatch in the tag
        raises ``cryptography.exceptions.InvalidTag`` which is propagated as a
        ``ValueError``.

        Args:
            nonce (bytes): The nonce used during encryption (must be ``NONCE_SIZE`` bytes).
            ciphertext (bytes): The encrypted payload (excluding the tag).
            tag (bytes): The authentication tag (``AESGCM_TAG_LEN`` bytes).
            associated_data (bytes, optional): The same AAD that was supplied
                during encryption. Defaults to ``b""``.

        Returns:
            str: The recovered plaintext decoded as UTF-8.

        Raises:
            ValueError: If authentication fails or input lengths are invalid.
            RuntimeError: If an unexpected error occurs during decryption.
        """
        try:
            # Retrieve the same encryption key that was used previously
            enc_key: bytes = self.derive_key("dummy")["encryption_key"]
        except Exception as exc:  # pragma: no cover - should never happen with constant password
            logger.exception("Failed to obtain encryption key for AEAD decryption")
            raise RuntimeError("Key derivation for decryption failed") from exc

        try:
            aesgcm = self._get_aesgcm(enc_key)
            # Re-assemble ciphertext||tag for the API expectation
            ct_and_tag = ciphertext + tag
            # Ensure associated data is mutable for internal APIs
            mutable_aad = self._ensure_mutable(associated_data)
            plaintext_bytes = aesgcm.decrypt(nonce, ct_and_tag, mutable_aad)
            return plaintext_bytes.decode("utf-8")
        except ValueError as exc:
            # ``cryptography`` raises ``ValueError`` for authentication failures
            logger.warning("Decryption authentication failed: %s", exc)
            raise ValueError("Decryption authentication failed") from exc
        except Exception as exc:  # pragma: no cover - defensive catch
            logger.exception("AESGCM decryption failed")
            raise RuntimeError("Decryption using AESGCM failed") from exc

    # -----------------------------------------------------------------------
    # Helper for HKDF-Expand-Label (TLS-style) - retained for completeness
    # -----------------------------------------------------------------------
    @staticmethod
    def hkdf_expand_label(
        label: str,
        ikm: bytes,
        salt: bytes,
        info: bytes,
        length: int,
    ) -> bytes:
        """
        Expand an input keying material using HKDF-Expand (TLS-style label).

        This mirrors the TLS 1.3 HKDF-Expand-Label construction but exposes a
        straightforward Python interface for library users.

        Args:
            label (str): Label identifying the purpose of the derived key.
            ikm (bytes): Input keying material (the previous derived secret).
            salt (bytes): Salt value used in the expansion.
            info (bytes): Context string for additional domain separation.
            length (int): Desired output length in bytes.

        Returns:
            bytes: The expanded keying material of exactly ``length`` bytes.

        Raises:
            ValueError: If ``length`` is not a positive integer.
            TypeError: If any of the argument types are incorrect.
        """
        if not isinstance(length, int) or length <= 0:
            raise ValueError("Length must be a positive integer.")
        if not isinstance(label, str):
            raise TypeError("Label must be a string.")
        if not isinstance(ikm, bytes):
            raise TypeError("Input key material must be bytes.")
        if not isinstance(salt, bytes):
            raise TypeError("Salt must be bytes.")
        if not isinstance(info, bytes):
            raise TypeError("Info must be bytes.")

        # Encode label as ``length(label)`` || ``label`` per TLS spec
        encoded_label = f"{len(label)}".encode("ascii") + label.encode("utf-8")

        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=length,
            salt=salt,
            info=info + encoded_label,
            backend=default_backend(),
        )
        return hkdf.derive(ikm)


# ---------------------------------------------------------------------------

# Example usage (guarded to avoid execution on import)
if __name__ == "__main__":
    # Simple demonstration of the key derivation and AEAD workflow.
    demo_salt = os.urandom(SALT_SIZE)
    kdf = KeyDerivation(salt=demo_salt)

    # Derive keys
    try:
        demo_password = "correct horse battery staple"
        keys = kdf.derive_key(demo_password)
        print("Derived encryption key (hex):", keys["encryption_key"].hex())
        print("Derived auth key (hex):     ", keys["auth_key"].hex())
    except InvalidPasswordError as e:
        print(f"Password validation error: {e}", file=sys.stderr)
        sys.exit(1)

    # Perform an AEAD encryption / decryption round-trip
    try:
        plaintext = "Hello, world! This is a test of AEAD encryption."
        assoc = b"example associated data"
        nonce, ct, tag = kdf.encrypt(plaintext, assoc)
        print("\n--- Encryption demo ---")
        print(f"Nonce (hex): {nonce.hex()}")
        print(f"Ciphertext (hex): {ct.hex()}")
        print(f"Tag (hex): {tag.hex()}")

        recovered = kdf.decrypt(nonce, ct, tag, assoc)
        print("\n--- Decryption demo ---")
        print("Recovered plaintext:", recovered)
        assert recovered == plaintext, "Decryption did not recover the original text!"
    except Exception as exc:
        print(f"AEAD demo failed: {exc}", file=sys.stderr)
        sys.exit(1)

    # Demonstrate HKDF-Expand-Label usage
    try:
        master_secret = b"sample master secret"
        expanded = kdf.hkdf_expand_label(
            label="derived key",
            ikm=master_secret,
            salt=demo_salt,
            info=b"hkdf info",
            length=KEY_SIZE,
        )
        print("\nHKDF-Expand-Label result (hex):", expanded.hex())
    except Exception as exc:
        print(f"HKDF-Expand-Label demo failed: {exc}", file=sys.stderr)
        sys.exit(1)