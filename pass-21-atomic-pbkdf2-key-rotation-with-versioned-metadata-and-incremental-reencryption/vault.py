import json
import logging
import os
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Union
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives import padding as crypto_padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
import base64
import hashlib
import secrets
import time
import tempfile
import datetime
import pickle

logger = logging.getLogger(__name__)

DEFAULT_VAULT_FILE = "vault.json.enc"
CREDENTIALS_KEY = "credentials"
MASTER_KEY_VERSION = "master_key_version"
MASTER_KEY_METADATA = "master_key_metadata"
TRANSACTION_LOG = "transaction_log"

class Vault:
    def __init__(self, key: bytes, vault_file: Union[str, Path] = DEFAULT_VAULT_FILE) -> None:
        self.key = key
        self.VAULT_FILE: str = str(vault_file)
        self._master_key_version = 1
        self._transaction_log: List[Dict[str, str]] = []
        self._load_master_key_metadata()
        logger.debug("Vault initialized with key=%s, file=%s", self.key, self.VAULT_FILE)

    def _load_master_key_metadata(self) -> None:
        vault_path = Path(self.VAULT_FILE)
        if vault_path.is_file():
            try:
                encrypted_blob = vault_path.read_bytes()
                decrypted_bytes = self.decrypt(encrypted_blob)
                decrypted_text = decrypted_bytes.decode("utf-8")
                payload = json.loads(decrypted_text)
                if MASTER_KEY_VERSION in payload:
                    self._master_key_version = payload[MASTER_KEY_VERSION]
                if MASTER_KEY_METADATA in payload:
                    self._master_key_metadata = payload[MASTER_KEY_METADATA]
                else:
                    self._master_key_metadata = {}
            except Exception as exc:
                logger.warning("Failed to load master key metadata (%s): %s", vault_path, exc)
                self._master_key_version = 1
                self._master_key_metadata = {}

    def _save_master_key_metadata(self) -> None:
        payload = {
            MASTER_KEY_VERSION: self._master_key_version,
            MASTER_KEY_METADATA: self._master_key_metadata
        }
        json_text = json.dumps(payload, separators=(",", ":"))
        data_to_encrypt = json_text.encode("utf-8")
        encrypted_blob = self.encrypt(data_to_encrypt)

        vault_path = Path(self.VAULT_FILE)
        temp_path = vault_path.with_name(vault_path.name + ".tmp")

        try:
            temp_path.write_bytes(encrypted_blob)
            temp_path.replace(vault_path)
            logger.debug("Atomic write completed for vault file %s.", vault_path)
        except OSError as exc:
            logger.error("Failed to persist vault file %s: %s", vault_path, exc)
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def generate_key(self, password: str, salt: bytes, iterations: int) -> bytes:
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=iterations,
            backend=default_backend()
        )
        return kdf.derive(password.encode())

    def encrypt(self, data: bytes) -> bytes:
        iv = os.urandom(12)
        cipher = AESGCM(self.key)
        ciphertext = cipher.encrypt(iv, data, None)
        return iv + ciphertext

    def decrypt(self, data: bytes) -> bytes:
        iv = data[:12]
        ciphertext = data[12:]
        cipher = AESGCM(self.key)
        return cipher.decrypt(iv, ciphertext, None)

    def update_key(self, new_password: str) -> None:
        salt = os.urandom(16)
        iterations = 100000
        new_key = self.generate_key(new_password, salt, iterations)
        self.key = new_key
        self._master_key_version += 1
        self._save_master_key_metadata()
        logger.info("Master key updated successfully")

class CredentialStore:
    def __init__(self, vault: Vault) -> None:
        self.vault: Vault = vault
        self._credentials: Dict[str, Tuple[str, str]] = {}
        self._load()
        logger.info("CredentialStore initialized with %d stored credentials.", len(self._credentials))

    def _load(self) -> None:
        vault_path = Path(self.vault.VAULT_FILE)
        if vault_path.is_file():
            try:
                encrypted_blob = vault_path.read_bytes()
                decrypted_bytes = self.vault.decrypt(encrypted_blob)
                decrypted_text = decrypted_bytes.decode("utf-8")
                payload = json.loads(decrypted_text)
                raw_creds = payload.get(CREDENTIALS_KEY, {})
                self._credentials = {svc: tuple(val) for svc, val in raw_creds.items()}
                logger.info("Successfully loaded %d credentials from vault.", len(self._credentials))
            except Exception as exc:
                logger.warning("Failed to load credentials from vault (%s): %s", vault_path, exc)
                self._credentials = {}

    def _ensure_directory_exists(self) -> None:
        dir_path = Path(self.vault.VAULT_FILE).parent
        if not dir_path.is_dir():
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.debug("Created directory %s for vault storage.", dir_path)

    def _save(self) -> None:
        self._ensure_directory_exists()
        payload: Dict[str, Dict[str, List[str]]] = {
            CREDENTIALS_KEY: {svc: [list(item)] for svc, item in self._credentials.items()}
        }
        json_text = json.dumps(payload, separators=(",", ":"))
        data_to_encrypt = json_text.encode("utf-8")
        encrypted_blob = self.vault.encrypt(data_to_encrypt)

        vault_path = Path(self.vault.VAULT_FILE)
        temp_path = vault_path.with_name(vault_path.name + ".tmp")

        try:
            temp_path.write_bytes(encrypted_blob)
            temp_path.replace(vault_path)
            logger.debug("Atomic write completed for vault file %s.", vault_path)
        except OSError as exc:
            logger.error("Failed to persist vault file %s: %s", vault_path, exc)
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def add_credential(self, service: str, username: str, password: str) -> None:
        self._credentials[service] = (username, password)
        self._save()
        logger.info("Added/updated credential for service %s.", service)

    def get_credential(self, service: str) -> Optional[Tuple[str, str]]:
        return self._credentials.get(service)

    def delete_credential(self, service: str) -> None:
        if service in self._credentials:
            del self._credentials[service]
            self._save()
            logger.info("Deleted credential for service %s.", service)
        else:
            logger.debug("Delete attempted for unknown service %s.", service)

    def list_credentials(self) -> List[str]:
        return list(self._credentials.keys())

    def search_credentials(self, query: str) -> List[str]:
        query_lower = query.lower()
        matches = [svc for svc in self._credentials if query_lower in svc.lower()]
        logger.debug("Search query %r returned %d matches.", query, len(matches))
        return matches

    def update_credential(
        self,
        service: str,
        username: Optional[str] = None,
        password: Optional[str] = None,
    ) -> None:
        if service not in self._credentials:
            logger.warning("Attempted to update unknown service %s.", service)
            return

        current_user, current_pass = self._credentials[service]
        new_user = username if username is not None else current_user
        new_pass = password if password is not None else current_pass
        self._credentials[service] = (new_user, new_pass)
        self._save()
        logger.info(
            "Updated credential for service %s (user=%s, pass=%s).",
            service,
            "changed" if username else "unchanged",
            "changed" if password else "unchanged",
        )

    def clear_all(self) -> None:
        if self._credentials:
            self._credentials.clear()
            self._save()
            logger.info("All credentials cleared.")
        else:
            logger.info("Clear requested but no credentials were stored.")

    def update_password(self, service: str, new_password: str) -> None:
        if service not in self._credentials:
            logger.warning("Attempted to update password for unknown service %s.", service)
            return

        current_user, current_pass = self._credentials[service]
        self._credentials[service] = (current_user, new_password)
        self._save()
        logger.info("Updated password for service %s.", service)

    def get(self, service: Optional[str] = None) -> Union[Dict[str, Tuple[str, str]], Tuple[str, str], None]:
        """
        Retrieve credentials.

        - If ``service`` is ``None``, return a shallow copy of the entire
          credentials mapping.
        - If ``service`` is a specific service name, return the stored tuple
          ``(username, password)`` for that service.
        - If the service does not exist, return ``None``.
        """
        if service is None:
            return self._credentials.copy()
        return self._credentials.get(service)

EOF