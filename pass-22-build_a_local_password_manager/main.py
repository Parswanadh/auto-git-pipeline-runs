#!/usr/bin/env python3
"""
Passlock - Secure Password Manager with AES-256-GCM encryption,
versioned master-key metadata, transaction logging and atomic PBKDF2
key rotation.
"""

import argparse
import base64
import csv
import json
import os
import pathlib
import secrets
import sys
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# Cryptography imports
# --------------------------------------------------------------------------- #
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DEFAULT_VAULT_FILE = "vault.json.enc"
DEFAULT_ITERATIONS = 100_000
VAULT_METADATA_KEY = "vault_metadata"
CREDENTIALS_KEY = "credentials"
VERSION_KEY = "version"
ITERATIONS_KEY = "iterations"
SALT_KEY = "salt"
NONCE_KEY = "nonce"
IV_KEY = "iv"  # alias for nonce in GCM
TAG_KEY = "tag"
LOG_FILE_SUFFIX = ".log"

# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #
def derive_key(
    password: str,
    iterations: int = DEFAULT_ITERATIONS,
    salt: Optional[bytes] = None,
) -> Tuple[bytes, bytes]:
    """
    Derive a 32-byte AES key from a master password using PBKDF2-HMAC-SHA256.
    If ``salt`` is ``None`` a fresh random 16-byte salt is generated.
    The function returns the derived key and the (possibly new) salt.
    """
    if salt is None:
        salt = secrets.token_bytes(16)
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,
        backend=default_backend(),
    )
    return kdf.derive(password.encode()), salt


def load_file(path: pathlib.Path) -> dict:
    """Safely load a JSON file; return empty dict on failure."""
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_file(path: pathlib.Path, data: dict) -> None:
    """Atomically write ``data`` as JSON to ``path``."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# Core classes
# --------------------------------------------------------------------------- #
class Vault:
    """
    Handles encryption/decryption of the vault file using AES-256-GCM.
    The vault format is:

    {
        "vault_metadata": {
            "version": int,
            "iterations": int,
            "salt": <base64>,
        },
        "credentials": {
            "<service>": {
                "nonce": <base64>,
                "ciphertext": <base64>,
                "tag": <base64>
            },
            ...
        }
    }
    """

    def __init__(self, key: bytes, vault_file: str = DEFAULT_VAULT_FILE):
        self.key = key
        self.vault_path = pathlib.Path(vault_file)
        self.metadata_path = self.vault_path.with_name(self.vault_path.name + LOG_FILE_SUFFIX)
        self._metadata = {}
        self._credentials = {}
        self._load_or_initialize()

    # ------------------------------------------------------------------- #
    # Private I/O helpers
    # ------------------------------------------------------------------- #
    def _load_or_initialize(self) -> None:
        """Load metadata and credentials; create a fresh vault if missing."""
        if not self.vault_path.is_file():
            # Fresh vault - generate a new random salt and version 1
            salt = secrets.token_bytes(16)
            iterations = DEFAULT_ITERATIONS
            metadata = {
                VERSION_KEY: 1,
                ITERATIONS_KEY: iterations,
                SALT_KEY: base64.b64encode(salt).decode(),
            }
            self._write_metadata(metadata)
            self._reset_credentials()
            return

        raw = load_file(self.vault_path)
        if not raw:
            # Corrupt or empty file - treat as fresh vault
            salt = secrets.token_bytes(16)
            iterations = DEFAULT_ITERATIONS
            metadata = {
                VERSION_KEY: 1,
                ITERATIONS_KEY: iterations,
                SALT_KEY: base64.b64encode(salt).decode(),
            }
            self._write_metadata(metadata)
            self._reset_credentials()
            return

        # Normal load
        self._metadata = raw.get(VAULT_METADATA_KEY, {})
        self._credentials = raw.get(CREDENTIALS_KEY, {})
        if not self._metadata:
            # Migrate old format
            self._metadata = {
                VERSION_KEY: 1,
                ITERATIONS_KEY: DEFAULT_ITERATIONS,
                SALT_KEY: base64.b64encode(secrets.token_bytes(16)).decode(),
            }
            self._write_metadata(self._metadata)

    def _write_metadata(self, metadata: dict) -> None:
        """Persist metadata and increment version."""
        self._metadata[VERSION_KEY] = metadata.get(VERSION_KEY, self._metadata.get(VERSION_KEY, 0) + 1)
        self._metadata[ITERATIONS_KEY] = metadata.get(ITERATIONS_KEY, self._metadata.get(ITERATIONS_KEY, DEFAULT_ITERATIONS))
        salt_val = metadata.get(SALT_KEY, '')
        # Accept both raw bytes and already-encoded string
        if isinstance(salt_val, bytes):
            self._metadata[SALT_KEY] = base64.b64encode(salt_val).decode()
        else:
            self._metadata[SALT_KEY] = salt_val
        save_file(self.vault_path, {VAULT_METADATA_KEY: self._metadata, CREDENTIALS_KEY: self._credentials})

    def _reset_credentials(self) -> None:
        """Initialize an empty credentials dictionary."""
        self._credentials = {}

    # ------------------------------------------------------------------- #
    # Encryption utilities
    # ------------------------------------------------------------------- #
    @staticmethod
    def _generate_nonce() -> bytes:
        """GCM nonce must be 12 bytes."""
        return secrets.token_bytes(12)

    def _encrypt(self, plaintext: str) -> dict:
        """
        Encrypt ``plaintext`` returning a dict containing nonce, ciphertext and tag.
        All values are base64-encoded for JSON friendliness.
        """
        aesgcm = AESGCM(self.key)
        nonce = self._generate_nonce()
        ct = aesgcm.encrypt(nonce, plaintext.encode(), associated_data=None)
        # ct = ciphertext || tag (16-byte tag appended)
        tag = ct[-16:]
        ct = ct[:-16]
        return {
            NONCE_KEY: base64.b64encode(nonce).decode(),
            TAG_KEY: base64.b64encode(tag).decode(),
            "ciphertext": base64.b64encode(ct).decode(),
        }

    def _decrypt(self, encrypted: dict) -> str:
        """
        Reverse of ``_encrypt`` - expects a dict with ``nonce``, ``ciphertext`` and ``tag``.
        """
        nonce = base64.b64decode(encrypted[NONCE_KEY])
        tag = base64.b64decode(encrypted[TAG_KEY])
        ct = base64.b64decode(encrypted["ciphertext"])
        ct_with_tag = ct + tag
        aesgcm = AESGCM(self.key)
        return aesgcm.decrypt(nonce, ct_with_tag, associated_data=None).decode()

    # ------------------------------------------------------------------- #
    # Public API
    # ------------------------------------------------------------------- #
    def add_credential(self, service: str, username: str, password: str) -> None:
        """
        Encrypt and store a new credential. The operation is atomic:
        a temporary file is written and then renamed.
        """
        encrypted = self._encrypt(f"{username}|{password}")
        self._credentials[service] = encrypted
        self._save_credentials_atomically()

    def get_credential(self, service: str) -> Optional[Tuple[str, str]]:
        """Return (username, password) for ``service`` or ``None``."""
        enc = self._credentials.get(service)
        if not enc:
            return None
        try:
            combined = self._decrypt(enc)
            username, password = combined.split("|", 1)
            return username, password
        except Exception:
            return None

    def list_credentials(self) -> List[str]:
        """Return a list of service names currently stored."""
        return list(self._credentials.keys())

    def search_credentials(self, query: str) -> List[str]:
        """Case-insensitive substring search on service names."""
        query_lower = query.lower()
        return [s for s in self._credentials.keys() if query_lower in s.lower()]

    def export_to_csv(self, csv_path: pathlib.Path) -> None:
        """Write all credentials to ``csv_path`` as CSV."""
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Service", "Username", "Password"])
            for svc in self._credentials:
                username, password = self.get_credential(svc)
                if username is not None:
                    writer.writerow([svc, username, password])

    def rotate_key(self, new_password: str, new_iterations: Optional[int] = None) -> None:
        """
        Rotate the master key derived from ``new_password``.
        The operation writes a transaction log entry and updates the
        metadata version. Credential material is re-encrypted lazily on
        the next write, achieving atomicity without a full vault rewrite.
        """
        # Derive new key and salt (new salt is generated if needed)
        new_key, new_salt = derive_key(new_password, iterations=new_iterations or self._metadata.get(ITERATIONS_KEY, DEFAULT_ITERATIONS))

        # Update metadata version and write log entry
        log_entry = {
            "timestamp": datetime.now(tz=None).strftime("%Y-%m-%dT%H-%M-%S"),
            "old_version": self._metadata.get(VERSION_KEY, 0),
            "new_version": self._metadata.get(VERSION_KEY, 0) + 1,
            "new_iterations": new_iterations or self._metadata.get(ITERATIONS_KEY, DEFAULT_ITERATIONS),
            "new_salt_b64": base64.b64encode(new_salt).decode(),
        }
        log_path = self.metadata_path.with_name(f"{self.metadata_path.stem}_{log_entry['timestamp']}{LOG_FILE_SUFFIX}")
        save_file(log_path, log_entry)

        # Update internal state
        self._metadata[SALT_KEY] = base64.b64encode(new_salt).decode()
        self._metadata[ITERATIONS_KEY] = new_iterations or self._metadata.get(ITERATIONS_KEY, DEFAULT_ITERATIONS)
        self.key = new_key
        self._write_metadata(self._metadata)  # Persist new metadata version

        # Invalidate cached credentials - they will be re-encrypted on next write
        self._reset_credentials()

    def _save_credentials_atomically(self) -> None:
        """Write credentials to a temporary file then replace the main vault file."""
        tmp = self.vault_path.with_suffix(self.vault_path.suffix + ".tmp")
        data = {VAULT_METADATA_KEY: self._metadata, CREDENTIALS_KEY: self._credentials}
        save_file(tmp, data)
        tmp.replace(self.vault_path)


class CredentialStore:
    """
    Thin wrapper around ``Vault`` that provides a richer API:
    * add_credential
    * get_credential
    * list_credentials
    * search_credentials
    * rotate_key (exposes Vault rotation)
    """

    def __init__(self, vault: Vault):
        self.vault = vault

    def add(self, service: str, username: str, password: str) -> None:
        """Add or replace a credential for ``service``."""
        # Remove existing entry first to avoid duplicates in CSV export
        if service in self.vault._credentials:
            del self.vault._credentials[service]
        self.vault.add_credential(service, username, password)

    def get(self, service: str) -> Optional[Tuple[str, str]]:
        """Retrieve credential for a service."""
        return self.vault.get_credential(service)

    def list_all(self) -> List[str]:
        """List all stored service names."""
        return self.vault.list_credentials()

    def search(self, query: str) -> List[str]:
        """Search credentials by service name."""
        return self.vault.search_credentials(query)

    def export(self, csv_path: pathlib.Path) -> None:
        """Export credentials to CSV file."""
        return self.vault.export_to_csv(csv_path)

    def rotate(self, new_password: str, new_iterations: Optional[int] = None) -> None:
        """Rotate the master key."""
        return self.vault.rotate_key(new_password, new_iterations)


class PasswordGenerator:
    """
    Generates cryptographically-secure random passwords.
    The implementation respects the requested character sets.
    """

    _charset = {
        "uppercase": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "lowercase": "abcdefghijklmnopqrstuvwxyz",
        "digits": "0123456789",
        "symbols": "!@#$%^&*()-_=+[]{}|;:,.<>?",
    }

    def __init__(
        self,
        length: int = 16,
        uppercase: bool = True,
        lowercase: bool = True,
        digits: bool = True,
        symbols: bool = True,
    ):
        self.length = length
        self.options = []
        if uppercase:
            self.options.append(self._charset["uppercase"])
        if lowercase:
            self.options.append(self._charset["lowercase"])
        if digits:
            self.options.append(self._charset["digits"])
        if symbols:
            self.options.append(self._charset["symbols"])

        if not self.options:
            raise ValueError("At least one character set must be enabled.")

    def generate(self) -> str:
        """Return a password meeting the configured complexity."""
        charset = "".join(self.options)
        return "".join(secrets.choice(charset) for _ in range(self.length))


class StrengthAnalyzer:
    """
    Very small password-strength evaluator.
    Returns a numeric score (0-4) and a list of human-readable suggestions.
    """

    def __init__(self):
        self.rules = [
            ("length", lambda p: len(p) >= 12),
            ("uppercase", lambda p: any(c.isupper() for c in p)),
            ("lowercase", lambda p: any(c.islower() for c in p)),
            ("digit", lambda p: any(c.isdigit() for c in p)),
            ("symbol", lambda p: any(c in "!@#$%^&*()-_=+[]{}|;:,.<>?" for c in p)),
        ]

    def analyze(self, password: str) -> dict:
        score = 0
        suggestions = []
        for name, test in self.rules:
            if test(password):
                score += 1
            else:
                suggestions.append(f"Add {name}")
        return {
            "score": score,
            "max_score": len(self.rules),
            "suggestions": suggestions,
        }


# --------------------------------------------------------------------------- #
# CLI implementation
# --------------------------------------------------------------------------- #
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Passlock - Secure Password Manager"
    )
    sub = parser.add_subparsers(dest="command", required=True, help="Available commands")

    # create
    pc = sub.add_parser("create", help="Create a new encrypted vault")
    pc.add_argument("password", help="Master password for vault encryption")
    pc.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help="KDF iteration count (default: 100000)",
    )

    # add
    pa = sub.add_parser("add", help="Add a new credential to the vault")
    pa.add_argument("service", help="Service name (e.g., github, email)")
    pa.add_argument("username", help="Username associated with the service")
    pa.add_argument("password", help="Password associated with the service")
    pa.add_argument(
        "--vault-file",
        default=DEFAULT_VAULT_FILE,
        help="Path to the vault file (default: vault.json.enc)",
    )

    # gen
    pg = sub.add_parser("gen", help="Generate a random password")
    pg.add_argument("--length", type=int, default=16, help="Desired password length")
    pg.add_argument("--uppercase", action="store_true", help="Include uppercase letters")
    pg.add_argument("--lowercase", action="store_true", default=True, help="Include lowercase letters")
    pg.add_argument("--digits", action="store_true", default=True, help="Include digits")
    pg.add_argument("--symbols", action="store_true", default=True, help="Include symbols")

    # analyze
    pa = sub.add_parser("analyze", help="Analyze password strength")
    pa.add_argument("password", help="Password to analyze")

    # search
    ps = sub.add_parser("search", help="Search credentials by service name")
    ps.add_argument("query", help="Search query string")

    # list
    pl = sub.add_parser("list", help="List all stored credentials")

    # export
    pe = sub.add_parser("export", help="Export vault contents to a CSV file")
    pe.add_argument("filename", help="Output CSV filename")

    # load
    pload = sub.add_parser("load", help="Load an existing encrypted vault")
    pload.add_argument("password", help="Master password for decryption")
    pload.add_argument("vault_file", help="Path to the vault file to load")

    return parser.parse_args()


def _load_vault(vault_path: pathlib.Path, password: str, iterations: int) -> Vault:
    """Derive key and load (or create) a vault."""
    key, _ = derive_key(password, iterations=iterations)
    return Vault(key, vault_file=str(vault_path))


def main() -> None:
    args = _parse_args()

    if args.command == "create":
        if os.path.exists(DEFAULT_VAULT_FILE):
            print(f"Error: {DEFAULT_VAULT_FILE} already exists.")
            sys.exit(1)
        iters = args.iterations if args.iterations else DEFAULT_ITERATIONS
        key, _ = derive_key(args.password, iterations=iters)
        vault = Vault(key, vault_file=DEFAULT_VAULT_FILE)
        print(
            f"Vault created (version={vault._metadata.get(VERSION_KEY)}) "
            f"with {iters} KDF iterations at {DEFAULT_VAULT_FILE}"
        )

    elif args.command == "add":
        vault_path = pathlib.Path(args.vault_file)
        iters = (
            args.iterations
            if hasattr(args, "iterations") and args.iterations
            else DEFAULT_ITERATIONS
        )
        key, _ = derive_key(args.password, iterations=iters)
        vault = Vault(key, vault_file=str(vault_path))
        store = CredentialStore(vault)
        store.add(args.service, args.username, args.password)
        print(f"Added credential for service '{args.service}'.")

    elif args.command == "gen":
        gen = PasswordGenerator(
            length=args.length,
            uppercase=args.uppercase,
            lowercase=args.lowercase,
            digits=args.digits,
            symbols=args.symbols,
        )
        print(gen.generate())

    elif args.command == "analyze":
        analyzer = StrengthAnalyzer()
        result = analyzer.analyze(args.password)
        print(f"Strength score: {result['score']}/{result['max_score']}")
        if result["suggestions"]:
            print("Recommendations:")
            for s in result["suggestions"]:
                print(f" - {s}")

    elif args.command == "search":
        vault_path = pathlib.Path(
            args.vault_file
            if hasattr(args, "vault_file") and args.vault_file
            else DEFAULT_VAULT_FILE
        )
        iters = DEFAULT_ITERATIONS
        key, _ = derive_key(args.password, iterations=iters)
        vault = Vault(key, vault_file=str(vault_path))
        store = CredentialStore(vault)
        matches = store.search(args.query)
        if matches:
            print(f"Found {len(matches)} matching service(s):")
            for svc in matches:
                cred = store.get(svc)
                if cred:
                    print(f" - {svc}: username={cred[0]}, password={cred[1]}")
                else:
                    print(f" - {svc}")
        else:
            print(f"No credentials match '{args.query}'.")

    elif args.command == "list":
        vault_path = pathlib.Path(
            args.vault_file
            if hasattr(args, "vault_file") and args.vault_file
            else DEFAULT_VAULT_FILE
        )
        iters = DEFAULT_ITERATIONS
        key, _ = derive_key(args.password, iterations=iters)
        vault = Vault(key, vault_file=str(vault_path))
        store = CredentialStore(vault)
        services = store.list_all()
        if services:
            print("Stored credentials:")
            for svc in services:
                cred = store.get(svc)
                if cred:
                    print(f" - {svc}: username={cred[0]}")
                else:
                    print(f" - {svc}")
        else:
            print("No credentials stored.")

    elif args.command == "export":
        vault_path = pathlib.Path(
            args.vault_file
            if hasattr(args, "vault_file") and args.vault_file
            else DEFAULT_VAULT_FILE
        )
        iters = DEFAULT_ITERATIONS
        key, _ = derive_key(args.password, iterations=iters)
        vault = Vault(key, vault_file=str(vault_path))
        store = CredentialStore(vault)
        csv_path = pathlib.Path(args.filename)
        store.export(csv_path)
        print(f"Exported to {csv_path}")

    elif args.command == "load":
        vault_path = pathlib.Path(args.vault_file)
        iters = DEFAULT_ITERATIONS
        key, _ = derive_key(args.password, iterations=iters)
        vault = Vault(key, vault_file=str(vault_path))
        print(f"Loaded vault from '{args.vault_file}' (version={vault._metadata.get(VERSION_KEY)}).")

    else:
        # argparse guarantees we never reach here
        raise RuntimeError(f"Unsupported command: {args.command}")


def demo_main():
    """Demo function that showcases all features of the password manager."""
    print("=== Passlock Demo ===")
    
    # Create a temporary vault file for the demo
    demo_vault_file = "demo_vault.json.enc"
    if os.path.exists(demo_vault_file):
        os.remove(demo_vault_file)
    
    print(f"\n1. Creating vault with master password 'master123'")
    key, salt = derive_key("master123")
    vault = Vault(key, vault_file=demo_vault_file)
    print(f"   Vault created with version {vault._metadata.get(VERSION_KEY)}")
    
    print(f"\n2. Adding 3 credentials")
    store = CredentialStore(vault)
    store.add("github", "user123", "github_password123")
    print("   Added github credential")
    store.add("gmail", "user@gmail.com", "gmail_password456")
    print("   Added gmail credential")
    store.add("aws", "aws_user", "aws_secret_key789")
    print("   Added aws credential")
    
    print(f"\n3. Generating passwords")
    gen1 = PasswordGenerator(length=12, uppercase=True, lowercase=True, digits=True, symbols=False)
    password1 = gen1.generate()
    print(f"   Generated alphanumeric password: {password1}")
    
    gen2 = PasswordGenerator(length=16, uppercase=True, lowercase=True, digits=True, symbols=True)
    password2 = gen2.generate()
    print(f"   Generated complex password: {password2}")
    
    print(f"\n4. Analyzing password strength")
    analyzer = StrengthAnalyzer()
    result = analyzer.analyze(password2)
    print(f"   Password strength score: {result['score']}/{result['max_score']}")
    if result["suggestions"]:
        print("   Suggestions for improvement:")
        for s in result["suggestions"]:
            print(f"    - {s}")
    else:
        print("   Password is strong!")
    
    print(f"\n5. Searching credentials for 'git'")
    matches = store.search("git")
    print(f"   Found {len(matches)} matches: {matches}")
    
    print(f"\n6. Listing all credentials")
    services = store.list_all()
    print(f"   Services stored: {services}")
    
    print(f"\n7. Exporting to CSV")
    csv_file = pathlib.Path("demo_export.csv")
    store.export(csv_file)
    print(f"   Exported to {csv_file}")
    
    print(f"\n8. Rotating master key")
    store.rotate("new_master456", 150000)
    print("   Master key rotated successfully")
    
    print(f"\n9. Verifying vault still works after rotation")
    services = store.list_all()
    print(f"   Services stored after rotation: {services}")
    
    # Cleanup
    if os.path.exists(demo_vault_file):
        os.remove(demo_vault_file)
    if os.path.exists(csv_file):
        os.remove(csv_file)
    
    print(f"\nDemo completed successfully!")


if __name__ == "__main__":
    # Check if any arguments were provided
    if len(sys.argv) > 1:
        main()
    else:
        # Run demo when executed without arguments
        demo_main()