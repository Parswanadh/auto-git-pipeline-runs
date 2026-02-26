import json
import csv
import logging
import os
import base64
import secrets
import hashlib
import hmac
import getpass
import re
import string
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from cryptography.hazmat.primitives import hashes, hmac as crypto_hmac
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# --------------------------------------------------------------------------- #
# Logging configuration
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Simple disk-based storage adapter
# --------------------------------------------------------------------------- #
class StorageAdapter:
    """
    Minimal JSON file storage adapter used by the vault.
    It persists a dictionary containing the encrypted payload and its signature.
    """

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def load(self) -> Optional[Dict[str, Any]]:
        """Load the raw vault payload from disk; return None if file does not exist."""
        if not self.file_path.exists():
            log.debug("No vault file found at %s", self.file_path)
            return None
        try:
            with self.file_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            log.error("Failed to read vault file: %s", exc)
            raise RuntimeError(f"Unable to load vault: {exc}") from exc

    def save(self, payload: Dict[str, Any]) -> None:
        """Write the raw vault payload to disk, overwriting any existing file."""
        try:
            with self.file_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, sort_keys=True)
            log.debug("Vault payload persisted to %s", self.file_path)
        except Exception as exc:
            log.error("Failed to write vault file: %s", exc)
            raise RuntimeError(f"Unable to save vault: {exc}") from exc


# --------------------------------------------------------------------------- #
# Cryptographic engine - PBKDF2 + HKDF + AES-GCM (AEAD)
# --------------------------------------------------------------------------- #
class EncryptionEngine:
    """
    Handles all cryptographic operations for the vault:
      • Derives an encryption key from a master password using PBKDF2.
      • Derives an HMAC key for integrity checks using HKDF.
      • Encrypts/decrypts payloads with AES-GCM (provides authenticity).
    The salt used for PBKDF2 is stored alongside the ciphertext.
    """

    ITERATIONS = 200_000
    KEY_LENGTH = 32  # 256-bit key for AES-GCM
    TAG_LENGTH = 16  # 128-bit authentication tag

    def __init__(self, password: str, encryption_salt: Optional[bytes] = None):
        """
        Args:
            password:   Human-readable master password.
            encryption_salt: Optional salt; if omitted a fresh random salt is generated.
        """
        self.password = password.encode("utf-8")
        self.encryption_salt = encryption_salt or secrets.token_bytes(16)
        self._enc_key = self._derive_encryption_key()
        log.debug("Encryption key derived (len=%d)", len(self._enc_key))

    # --------------------------------------------------------------------- #
    # Key derivation
    # --------------------------------------------------------------------- #
    def _derive_encryption_key(self) -> bytes:
        """Derive a 256-bit AES key using PBKDF2-HMAC-SHA256."""
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=self.KEY_LENGTH,
            salt=self.encryption_salt,
            iterations=self.ITERATIONS,
        )
        return kdf.derive(self.password)

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def encrypt(self, plaintext: str) -> str:
        """
        Encrypt a UTF-8 string with AES-GCM.
        Returns a base64 string containing: salt || nonce || ciphertext || tag.
        """
        # Generate a fresh nonce for each encryption
        nonce = secrets.token_bytes(12)
        aesgcm = AESGCM(self._enc_key)
        ciphertext = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), associated_data=None)
        # ciphertext already includes the authentication tag (16 bytes) at the end
        payload = self.encryption_salt + nonce + ciphertext
        return base64.b64encode(payload).decode("utf-8")

    def decrypt(self, ciphertext_b64: str) -> str:
        """
        Reverse of :meth:`encrypt`.  Expects the same format produced by
        :meth:`encrypt`.  Raises ``ValueError`` if authentication fails.
        """
        try:
            payload = base64.b64decode(ciphertext_b64.encode("utf-8"))
        except Exception as exc:
            raise ValueError("Ciphertext is not valid base64") from exc

        # Extract components
        salt_len = len(self.encryption_salt)
        nonce_len = 12
        tag_len = self.TAG_LENGTH
        salt = payload[:salt_len]
        nonce = payload[salt_len:salt_len + nonce_len]
        ciphertext = payload[salt_len + nonce_len :]

        # Re-derive the key from the stored salt (must match the one used for encryption)
        if salt != self.encryption_salt:
            raise ValueError("Mismatched salt - cannot decrypt")
        derived_key = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=self.KEY_LENGTH,
            salt=salt,
            iterations=self.ITERATIONS,
        ).derive(self.password)
        if derived_key != self._enc_key:
            raise ValueError("Derived key does not match expected key")

        aesgcm = AESGCM(derived_key)
        try:
            plaintext_bytes = aesgcm.decrypt(nonce, ciphertext, associated_data=None)
        except Exception as exc:
            raise ValueError("Decryption failed - data may be corrupted or tampered") from exc
        return plaintext_bytes.decode("utf-8")


# --------------------------------------------------------------------------- #
# Integrity verifier - HKDF-based HMAC signature
# --------------------------------------------------------------------------- #
class IntegrityVerifier:
    """
    Generates and verifies HMAC signatures for the encrypted payload.
    The signing key is derived via HKDF from a separate password (or the same
    password with a different salt) to keep encryption and integrity keys
    cryptographically independent.
    """

    HKDF_ITERATIONS = 150_000
    SIGNATURE_KEY_LENGTH = 32  # 256-bit HMAC key

    def __init__(self, signature_password: str, signature_salt: Optional[bytes] = None):
        """
        Args:
            signature_password: Password used for signing.
            signature_salt: Optional salt; a fresh random salt is generated if omitted.
        """
        self.signature_password = signature_password.encode("utf-8")
        self.signature_salt = signature_salt or secrets.token_bytes(16)
        self._sign_key = self._derive_sign_key()
        log.debug("Signing key derived (len=%d)", len(self._sign_key))

    # --------------------------------------------------------------------- #
    # Key derivation
    # --------------------------------------------------------------------- #
    def _derive_sign_key(self) -> bytes:
        """Derive a 256-bit HMAC key using HKDF-SHA256."""
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=self.SIGNATURE_KEY_LENGTH,
            salt=self.signature_salt,
            info=b"vault-signature",
            iterations=self.HKDF_ITERATIONS,
        )
        return hkdf.derive(self.signature_password)

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def sign(self, data: str) -> str:
        """
        Create an HMAC-SHA256 signature of *data*.
        Returns a base64-encoded signature string.
        """
        mac = crypto_hmac.HMAC(self._sign_key, hashes.SHA256())
        mac.update(data.encode("utf-8"))
        signature = mac.finalize()
        return base64.b64encode(signature).decode("utf-8")

    def verify(self, data: str, signature: str) -> bool:
        """
        Verify an HMAC signature against *data*.
        Returns ``True`` if the signature matches, ``False`` otherwise.
        """
        try:
            expected = base64.b64decode(signature.encode("utf-8"))
        except Exception:
            return False
        mac = crypto_hmac.HMAC(self._sign_key, hashes.SHA256())
        mac.update(data.encode("utf-8"))
        try:
            expected_mac = mac.sign()
            return hmac.compare_digest(expected_mac, expected)
        except Exception:
            return False


# --------------------------------------------------------------------------- #
# Vault core - orchestrates storage, crypto, and business logic
# --------------------------------------------------------------------------- #
class Vault:
    """
    Central vault component providing:
      • Load/save with integrity verification.
      • Credential CRUD operations.
      • CSV export/import.
      • Password-strength analysis.
      • Search utilities.
    """

    # --------------------------------------------------------------------- #
    # Construction & lifecycle
    # --------------------------------------------------------------------- #
    def __init__(
        self,
        storage: StorageAdapter,
        encryption: EncryptionEngine,
        integrity: IntegrityVerifier,
    ) -> None:
        """
        Args:
            storage:     Persistence layer.
            encryption:  Handles encryption of the vault payload.
            integrity:   Handles signing of encrypted payloads.
        """
        self.storage = storage
        self.encryption = encryption
        self.integrity = integrity

        # In-memory mutable representation of the vault payload
        self.data: Dict[str, Any] = {}
        self._loaded: bool = False
        self._modified: bool = False

    # --------------------------------------------------------------------- #
    # Private helpers
    # --------------------------------------------------------------------- #
    def _ensure_loaded(self) -> None:
        """Lazy-load the vault if it has not been loaded yet."""
        if not self._loaded:
            self.load()

    def _ensure_mutable(self) -> None:
        """
        Guarantees that the ``credentials`` dictionary exists and is mutable.
        Called before any operation that may modify ``self.data``.
        """
        if "credentials" not in self.data:
            self.data["credentials"] = {}
            self._modified = True
        elif not isinstance(self.data["credentials"], dict):
            self.data["credentials"] = {}
            self._modified = True

    def _load_payload(self) -> None:
        """
        Retrieve raw payload from storage, verify integrity, decrypt, and
        populate ``self.data``.  If the payload is missing or corrupted,
        a fresh default structure is created.
        """
        try:
            raw = self.storage.load()
            if not raw:
                log.info("Vault file empty or missing - initializing new vault.")
                self._initialize_default_payload()
                return

            encrypted_blob = raw.get("encrypted_data")
            signature = raw.get("signature")
            if not encrypted_blob or not signature:
                raise ValueError("Missing encrypted_data or signature in vault payload")

            if not self.integrity.verify(encrypted_blob, signature):
                raise ValueError("Integrity verification failed - possible tampering")

            plaintext = self.encryption.decrypt(encrypted_blob)
            self.data = json.loads(plaintext)
            self._loaded = True
            log.info("Vault successfully loaded (version=%s)", self.data.get("version"))

        except Exception as exc:
            log.error("Load failure: %s", exc)
            log.info("Creating a fresh vault due to load error.")
            self._initialize_default_payload()
            raise RuntimeError(f"Vault load error: {exc}") from exc

    def _save_payload(self) -> None:
        """
        Serialize ``self.data`` to JSON, encrypt it, sign the ciphertext,
        and persist via the storage adapter.  Idempotent; no-op if not modified.
        """
        self._ensure_loaded()
        if not self._modified:
            return

        try:
            json_blob = json.dumps(self.data, indent=2, sort_keys=True)
            encrypted = self.encryption.encrypt(json_blob)
            signature = self.integrity.sign(encrypted)
            payload = {"encrypted_data": encrypted, "signature": signature}
            self.storage.save(payload)
            log.info("Vault persisted to disk")
            self._modified = False
        except Exception as exc:
            log.error("Save failure: %s", exc)
            raise RuntimeError(f"Vault save error: {exc}") from exc

    def _initialize_default_payload(self) -> None:
        """Create a minimal empty vault structure and persist it."""
        self.data = {
            "version": 1,
            "created": datetime.utcnow().isoformat() + "Z",
            "credentials": {},
        }
        self._modified = True
        self._save_payload()

    # --------------------------------------------------------------------- #
    # Public API: Loading / Saving
    # --------------------------------------------------------------------- #
    def load(self) -> None:
        """Public wrapper around ``_load_payload``."""
        self._load_payload()

    def save(self) -> None:
        """Public wrapper around ``_save_payload``."""
        self._save_payload()

    # --------------------------------------------------------------------- #
    # Public API: Credential management
    # --------------------------------------------------------------------- #
    def add_credential(self, service: str, username: str, password: str) -> None:
        """
        Insert or update a credential entry.

        Args:
            service:   Identifier for the online service.
            username:  Username or email.
            password:  Plain-text password (will be stored as-is).
        """
        self._ensure_loaded()
        self._ensure_mutable()
        self.data["credentials"][service] = {"username": username, "password": password}
        self._modified = True
        log.info("Credential added/updated for service '%s'.", service)

    def get_credential(self, service: str) -> Optional[Dict[str, str]]:
        """Retrieve a credential dict for *service* or ``None`` if absent."""
        self._ensure_loaded()
        return self.data["credentials"].get(service)

    def delete_credential(self, service: str) -> bool:
        """
        Remove a credential entry.

        Returns:
            ``True`` if the entry existed and was removed, ``False`` otherwise.
        """
        self._ensure_loaded()
        if service in self.data["credentials"]:
            del self.data["credentials"][service]
            self._modified = True
            log.info("Credential deleted for service '%s'.", service)
            return True
        log.debug("Delete attempted on non-existent service '%s'.", service)
        return False

    def search_credentials(self, query: str) -> List[str]:
        """
        Perform a case-insensitive substring search on service names.

        Returns:
            List of matching service identifiers.
        """
        self._ensure_loaded()
        matches = [
            svc for svc in self.data["credentials"] if query.lower() in svc.lower()
        ]
        log.debug("Search query '%s' yielded %d matches.", query, len(matches))
        return matches

    def list_credentials(self) -> List[str]:
        """Return a list of all stored service identifiers."""
        self._ensure_loaded()
        services = list(self.data["credentials"].keys())
        log.debug("Current credential services: %s", services)
        return services

    # --------------------------------------------------------------------- #
    # Public API: CSV export / import
    # --------------------------------------------------------------------- #
    def export_to_csv(self, destination: str) -> None:
        """
        Write all stored credentials to a CSV file.

        Args:
            destination: Path of the CSV file to create.
        """
        self._ensure_loaded()
        try:
            with open(destination, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["service", "username", "password"])
                for svc, creds in self.data["credentials"].items():
                    writer.writerow([svc, creds["username"], creds["password"]])
            log.info("Exported %d credentials to CSV at '%s'.", len(self.data["credentials"]), destination)
        except Exception as exc:
            log.error("CSV export failed: %s", exc)
            raise RuntimeError(f"Failed to export CSV: {exc}") from exc

    def import_from_csv(self, source: str) -> None:
        """
        Replace the current credential set with contents from a CSV file.
        This operation is destructive - existing data will be overwritten.

        Args:
            source: Path to the CSV file to read.
        """
        self._ensure_loaded()
        try:
            with open(source, "r", newline="", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                new_store: Dict[str, Dict[str, str]] = {}
                for row in reader:
                    new_store[row["service"]] = {
                        "username": row["username"],
                        "password": row["password"],
                    }
                self.data["credentials"] = new_store
                self._modified = True
                log.info("Imported %d credentials from CSV.", len(new_store))
        except FileNotFoundError:
            log.error("CSV file not found: %s", source)
            raise RuntimeError(f"CSV file not found: {source}")
        except Exception as exc:
            log.error("CSV import failed: %s", exc)
            raise RuntimeError(f"Failed to import CSV: {exc}") from exc

    # --------------------------------------------------------------------- #
    # Utility: Password strength analysis
    # --------------------------------------------------------------------- #
    @staticmethod
    def analyze_password_strength(pwd: str) -> str:
        """
        Very simple strength estimator based on length and character diversity.

        Returns one of: "very_weak", "weak", "moderate", "strong", "very_strong".
        """
        length = len(pwd)
        has_lower = bool(re.search(r"[a-z]", pwd))
        has_upper = bool(re.search(r"[A-Z]", pwd))
        has_digit = bool(re.search(r"\d", pwd))
        has_special = bool(re.search(r"[!@#$%^&*()_+\-=\[\]{};':\"\\|,.<>\/?]", pwd))

        score = 0
        if length >= 12:
            score += 2
        elif length >= 8:
            score += 1

        if has_lower:
            score += 1
        if has_upper:
            score += 1
        if has_digit:
            score += 1
        if has_special:
            score += 1

        if score <= 2:
            return "very_weak"
        elif score == 3:
            return "weak"
        elif score == 4:
            return "moderate"
        elif score == 5:
            return "strong"
        else:
            return "very_strong"

    # --------------------------------------------------------------------- #
    # Utility: Generate random passwords
    # --------------------------------------------------------------------- #
    @staticmethod
    def generate_password(length: int = 16) -> str:
        """
        Produce a cryptographically secure random password.

        Args:
            length: Desired password length (minimum 8).

        Returns:
            Random password string.
        """
        if length < 8:
            length = 8
        alphabet = (
            string.ascii_letters
            + string.digits
            + string.punctuation.replace("'", "").replace('"', "")
        )
        return "".join(secrets.choice(alphabet) for _ in range(length))

    # --------------------------------------------------------------------- #
    # Helper: expose version for UI / debugging
    # --------------------------------------------------------------------- #
    def current_version(self) -> int:
        """Return the vault version identifier."""
        return self.data.get("version", 0)


# --------------------------------------------------------------------------- #
# Demo / entry-point
# --------------------------------------------------------------------------- #
def _demo() -> None:
    """
    End-to-end demonstration:
      1. Create a temporary vault file.
      2. Instantiate encryption and integrity components.
      3. Build a Vault instance.
      4. Generate a few random passwords, assess their strength, and store them.
      5. Perform search, listing, and CSV export operations.
    All steps are logged for clarity.
    """
    # ------------------------------------------------------------------- #
    # 1️⃣  Setup - storage, crypto, and vault
    # ------------------------------------------------------------------- #
    vault_path = Path("demo_vault.json")
    storage = StorageAdapter(str(vault_path))
    # Use a strong master password entered at runtime (or a hard-coded one for demo)
    enc_password = getpass.getpass("Enter vault encryption password: ")
    integrity_password = getpass.getpass("Enter vault integrity password: ")
    encryption_engine = EncryptionEngine(enc_password)
    integrity_verifier = IntegrityVerifier(integrity_password)

    vault = Vault(storage, encryption_engine, integrity_verifier)

    # ------------------------------------------------------------------- #
    # 2️⃣  Populate with generated credentials
    # ------------------------------------------------------------------- #
    services = ["email", "github", "bank", "cloud"]
    for svc in services:
        pwd = Vault.generate_password(20)
        strength = Vault.analyze_password_strength(pwd)
        username = f"user.{svc}@example.com"
        vault.add_credential(svc, username, pwd)
        log.info(
            "Added credential for '%s' - username=%s, password_strength=%s",
            svc,
            username,
            strength,
        )

    # ------------------------------------------------------------------- #
    # 3️⃣  Demonstrate search & listing
    # ------------------------------------------------------------------- #
    query = "e"
    matches = vault.search_credentials(query)
    log.info("Search for '%s' returned services: %s", query, matches)

    all_services = vault.list_credentials()
    log.info("All stored services: %s", all_services)

    # ------------------------------------------------------------------- #
    # 4️⃣  Export to CSV
    # ------------------------------------------------------------------- #
    csv_path = Path("demo_export.csv")
    vault.export_to_csv(str(csv_path))
    log.info("CSV export completed at %s", csv_path)

    # ------------------------------------------------------------------- #
    # 5️⃣  (Optional) Import from CSV - demonstrates round-trip
    # ------------------------------------------------------------------- #
    # vault.import_from_csv(str(csv_path))
    # vault.save()  # persist changes

    log.info("Demo completed successfully.")


if __name__ == "__main__":
    # Run the demonstration when the module is executed directly.
    _demo()