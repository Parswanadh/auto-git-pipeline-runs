import json
import csv
import os
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path

from storage_adapter import StorageAdapter
from encryption_engine import EncryptionEngine
from integrity_verifier import IntegrityVerifier
from key_derivation import KeyDerivation


# Configure module-level logger for better diagnostics
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Vault:
    """
    Central vault component responsible for:
      • Loading encrypted vault data from storage
      • Verifying integrity of the loaded data
      • Decrypting and encrypting data as needed
      • Managing credentials (add, retrieve, delete, search)
      • Exporting/importing CSV files
    """

    # --------------------------------------------------------------------- #
    # Construction & Initialization
    # --------------------------------------------------------------------- #
    def __init__(
        self,
        storage: StorageAdapter,
        encryption: EncryptionEngine,
        integrity: IntegrityVerifier,
        key_derivation: KeyDerivation,
    ) -> None:
        """
        Args:
            storage:      Adapter handling persistence of vault metadata.
            encryption:   Handles encryption/decryption of vault payloads.
            integrity:    Provides signature verification and signing utilities.
            key_derivation: Handles key derivation from the master password.
        """
        self.storage: StorageAdapter = storage
        self.encryption: EncryptionEngine = encryption
        self.integrity: IntegrityVerifier = integrity
        self.key_derivation: KeyDerivation = key_derivation

        # In-memory representation of the vault payload
        self.data: Dict = {}
        # Flag indicating whether the vault has been successfully loaded at least once
        self._loaded: bool = False

    # --------------------------------------------------------------------- #
    # Private Helpers
    # --------------------------------------------------------------------- #
    def _ensure_loaded(self) -> None:
        """
        Guarantees that the vault data is loaded before any operation that
        depends on it.  If the vault has not been loaded yet, this method
        invokes :meth:`load` and updates the internal flag.
        """
        if not self._loaded:
            self.load()

    def _ensure_mutable(self, data: Any) -> Any:
        """
        Ensures that the input data structure is mutable. If it's an immutable
        type (like a tuple), it converts it to a mutable equivalent (like a list).
        If it's a dict with immutable keys (e.g., frozenset), it converts them.
        This is particularly useful when loading data that might have been
        serialized in a way that creates immutable objects (e.g., from certain
        JSON decoders or database query results that return tuples).

        Args:
            data: The data structure to check and convert if necessary.

        Returns:
            A mutable version of the input data.
        """
        if isinstance(data, dict):
            return {self._ensure_mutable(k): self._ensure_mutable(v) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return [self._ensure_mutable(item) for item in data]
        elif isinstance(data, (set, frozenset)):
            return {self._ensure_mutable(item) for item in data}
        # For other types, return as is.
        return data

    # --------------------------------------------------------------------- #
    # Public API: Loading & Saving
    # --------------------------------------------------------------------- #
    def load(self) -> None:
        """
        Load the vault from persistent storage, verify its integrity, and
        decrypt the payload.  If the vault does not exist or is corrupted,
        a fresh default structure is created and persisted.

        Raises:
            RuntimeError: If an unexpected error occurs during the loading
                         process that cannot be recovered from.
        """
        try:
            raw_payload = self.storage.load()
            logger.debug("Raw payload retrieved from storage: %s", raw_payload)

            # -----------------------------------------------------------------
            # 1️⃣  Handle a brand-new vault (no data on disk yet)
            # -----------------------------------------------------------------
            if not raw_payload:
                logger.info("No existing vault found - initializing a new one.")
                self._initialize_default_payload()
                return

            # -----------------------------------------------------------------
            # 2️⃣  Validate required fields
            # -----------------------------------------------------------------
            encrypted_blob: Optional[str] = raw_payload.get("encrypted_data")
            signature: Optional[str] = raw_payload.get("signature")
            salt_hex: Optional[str] = raw_payload.get("salt")  # stored as hex string

            if not encrypted_blob or not signature or not salt_hex:
                raise ValueError(
                    "Vault payload is missing 'encrypted_data', 'signature', or 'salt' fields."
                )
            
            # Convert stored hex salt back to bytes and set it on the encryption engine
            self.encryption.salt = bytes.fromhex(salt_hex)
            # The encryption engine's key should already be derived when the vault was created.
            if not self.encryption.key:
                raise RuntimeError("Encryption key not set. Master password might be missing or incorrect.")

            # -----------------------------------------------------------------
            # 3️⃣  Verify integrity signature (now with the correct API)
            # -----------------------------------------------------------------
            # Integrity verifier expects (data_bytes, signature)
            if not self.integrity.verify(encrypted_blob.encode('utf-8'), signature):
                raise ValueError("Integrity verification failed - vault may be tampered.")

            # -----------------------------------------------------------------
            # 4️⃣  Decrypt the payload
            # -----------------------------------------------------------------
            decrypted_json: str = self.encryption.decrypt(encrypted_blob)
            logger.debug("Decrypted JSON payload: %s", decrypted_json)

            # -----------------------------------------------------------------
            # 5️⃣  Parse JSON into the in-memory data structure
            # -----------------------------------------------------------------
            loaded_data = json.loads(decrypted_json)
            self.data = self._ensure_mutable(loaded_data)  # Ensure loaded data is mutable
            self._loaded = True
            logger.info("Vault successfully loaded with %d credentials.", len(self.data.get("credentials", {})))

        except Exception as exc:
            # Log the full traceback for debugging, then re-raise a high-level error.
            logger.exception("Failed to load vault: %s", exc)
            raise RuntimeError(f"Failed to load vault: {exc}") from exc

    def _initialize_default_payload(self) -> None:
        """
        Creates a minimal default vault structure, persists it, and marks the
        vault as loaded.  This method is used when no data is present on disk.
        """
        # A default payload should not be saved directly as encrypted_data and signature
        # are missing. Instead, a default self.data is created, and then `save()` is called.
        self.data = {
            "version": "1.0",
            "credentials": {},
            "created_at": datetime.now().isoformat(),
        }
        self.save()  # Call save to handle encryption and signing
        self._loaded = True
        logger.info("Default vault payload created and persisted.")

    def save(self) -> None:
        """
        Serialize the current in-memory vault data, encrypt it, sign the
        encrypted blob for integrity, and persist the result to storage.
        """
        self._ensure_loaded()
        try:
            json_payload: str = json.dumps(self.data, ensure_ascii=False, indent=2)
            logger.debug("JSON payload to be saved: %s", json_payload)

            # Ensure encryption key and salt are available
            if not self.encryption.key or not self.encryption.salt:
                raise RuntimeError("Encryption key or salt not available. Cannot save vault.")

            encrypted_blob: str = self.encryption.encrypt(json_payload)
            logger.debug("Encrypted blob generated: %s", encrypted_blob)

            # The integrity verifier expects the raw bytes of the encrypted blob
            # and the encryption key used for signing.
            signature: str = self.integrity.sign(encrypted_blob.encode('utf-8'))
            logger.debug("Signature generated: %s", signature)

            vault_data: Dict = {
                "version": "1.0",
                "encrypted_data": encrypted_blob,
                "signature": signature,
                "salt": self.encryption.salt.hex(),  # Store salt as hex string
                "last_modified": datetime.now().isoformat(),
            }
            self.storage.save(vault_data)
            logger.info("Vault data successfully saved to storage.")
        except Exception as exc:
            logger.exception("Failed to save vault: %s", exc)
            raise RuntimeError(f"Failed to save vault: {exc}") from exc

    # --------------------------------------------------------------------- #
    # Public API: Vault Lifecycle Management
    # --------------------------------------------------------------------- #
    def create(self, master_password: str) -> None:
        """
        Initialize a brand-new vault with an empty credential store.
        The master password is used by the underlying key derivation service to
        derive the encryption key and generate a new salt; this method
        does not store the password itself but ensures the key material is ready.

        Raises:
            RuntimeError: If the encryption engine fails to materialize a key.
        """
        try:
            # Derive a key (and generate a salt) using the master password
            derived_key, salt = self.key_derivation.derive_key(master_password.encode('utf-8'))
            self.encryption.key = derived_key
            self.encryption.salt = salt
            
            # At this point the encryption engine should have set ``key`` and ``salt``.
            if not self.encryption.key or not self.encryption.salt:
                raise RuntimeError("Encryption engine did not provide a valid key or salt after derivation.")

            # Create a baseline structure
            self.data = {
                "version": "1.0",
                "credentials": {},
                "created_at": datetime.now().isoformat(),
            }
            self._loaded = True  # Mark as loaded as we just created the in-memory structure
            self.save()  # Persist the new vault structure with encryption and integrity
            logger.info("New vault created with empty credential store.")
        except Exception as exc:
            logger.exception("Failed to create vault: %s", exc)
            raise RuntimeError(f"Failed to create vault: {exc}") from exc

    # --------------------------------------------------------------------- #
    # Public API: Credential Management
    # --------------------------------------------------------------------- #
    def add_credential(self, service: str, username: str, password: str) -> None:
        """
        Insert or update a credential entry for a given service.

        Args:
            service:   Name of the service (case-insensitive, trimmed).
            username:  Username associated with the service.
            password:  Password associated with the service.

        Raises:
            ValueError: If the service name is empty or consists only of whitespace.
        """
        self._ensure_loaded()
        service_key = service.lower().strip()
        if not service_key:
            raise ValueError("Service name cannot be empty or whitespace only.")

        entry = {
            "username": username,
            "password": password,
            "created_at": datetime.now().isoformat(),
        }

        # Ensure 'credentials' key exists and is mutable
        if "credentials" not in self.data or not isinstance(self.data["credentials"], dict):
            self.data["credentials"] = {}

        self.data["credentials"][service_key] = entry
        self.save()
        logger.debug("Added/updated credential for service '%s'.", service_key)

    def get_credential(self, service: str) -> Dict:
        """
        Retrieve the credential dictionary for a specific service.

        Args:
            service: The service name to look up.

        Returns:
            A dictionary containing ``username``, ``password`` and ``created_at``.

        Raises:
            KeyError: If the service does not exist in the vault.
        """
        self._ensure_loaded()
        service_key = service.lower().strip()
        try:
            return self.data.get("credentials", {})[service_key]
        except KeyError as exc:
            raise KeyError(f"Service '{service_key}' not found in vault.") from exc

    def delete_credential(self, service: str) -> None:
        """
        Remove a credential entry from the vault.

        Args:
            service: The service name to delete.

        Raises:
            KeyError: If the service does not exist.
        """
        self._ensure_loaded()
        service_key = service.lower().strip()
        if service_key not in self.data.get("credentials", {}):
            raise KeyError(f"Service '{service_key}' not found in vault.")
        del self.data["credentials"][service_key]
        self.save()
        logger.debug("Deleted credential for service '%s'.", service_key)

    def list_credentials(self) -> List[str]:
        """
        Return a sorted list of all service names currently stored in the vault.

        Returns:
            List of service identifiers in alphabetical order.
        """
        self._ensure_loaded()
        services = sorted(self.data.get("credentials", {}).keys())
        logger.debug("Listed %d credentials.", len(services))
        return services

    def search_credentials(self, query: str) -> List[str]:
        """
        Perform a case-insensitive substring search across service names.

        Args:
            query: Search term supplied by the user.

        Returns:
            Sorted list of matching service identifiers.
        """
        self._ensure_loaded()
        query_lower = query.lower()
        matches = [
            svc for svc in self.data.get("credentials", {}).keys() if query_lower in svc
        ]
        logger.debug("Search query '%s' returned %d matches.", query, len(matches))
        return sorted(matches)

    # --------------------------------------------------------------------- #
    # Public API: CSV Export / Import
    # --------------------------------------------------------------------- #
    def export_to_csv(self, filepath: str) -> None:
        """
        Export all stored credentials to a decrypted CSV file.

        Args:
            filepath: Destination file path.

        Raises:
            FileExistsError: If the target file already exists.
            RuntimeError: If an unexpected error occurs during the export.
        """
        self._ensure_loaded()
        path = Path(filepath)
        if path.exists():
            raise FileExistsError(f"File {filepath} already exists")

        try:
            fieldnames = ["service", "username", "password", "created_at"]
            with path.open("w", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for service, cred in self.data.get("credentials", {}).items():
                    writer.writerow(
                        {
                            "service": service,
                            "username": cred.get("username", ""),
                            "password": cred.get("password", ""),
                            "created_at": cred.get("created_at", ""),
                        }
                    )
            logger.info("Exported %d credentials to CSV at %s.", len(self.data.get("credentials", {})), filepath)
        except Exception as exc:
            logger.exception("Failed to export vault to CSV: %s", exc)
            raise RuntimeError(f"Failed to export vault to CSV: {exc}") from exc

    def import_from_csv(self, filepath: str) -> None:
        """
        Replace the current vault contents with credentials read from a CSV
        file.  The operation overwrites any existing data.

        Args:
            filepath: Path to the source CSV file.

        Raises:
            FileNotFoundError: If the specified file does not exist.
            RuntimeError: If an unexpected error occurs during import.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File {filepath} does not exist")

        try:
            new_data: Dict = {
                "version": "1.0",
                "credentials": {},
                "created_at": datetime.now().isoformat(),
            }
            with path.open("r", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                required_fields = ["service", "username", "password"]
                if not all(field in reader.fieldnames for field in required_fields):
                    raise ValueError(f"CSV file must contain columns: {', '.join(required_fields)}")

                for row in reader:
                    service = row["service"].lower().strip()
                    if not service:
                        logger.warning("Skipping row with empty service name.")
                        continue

                    created = row.get("created_at")
                    if created:
                        try:
                            # Validate ISO format; fallback to now if parsing fails
                            datetime.fromisoformat(created)
                        except ValueError:
                            logger.warning(f"Invalid 'created_at' format for service '{service}': '{created}'. Using current timestamp.")
                            created = datetime.now().isoformat()
                    else:
                        created = datetime.now().isoformat()

                    new_data["credentials"][service] = {
                        "username": row.get("username", ""),
                        "password": row.get("password", ""),
                        "created_at": created,
                    }

            self.data = self._ensure_mutable(new_data)  # Ensure imported data is mutable
            self.save()
            logger.info("Imported %d credentials from CSV at %s.", len(new_data["credentials"]), filepath)
        except Exception as exc:
            logger.exception("Failed to import vault from CSV: %s", exc)
            raise RuntimeError(f"Failed to import vault from CSV: {exc}") from exc