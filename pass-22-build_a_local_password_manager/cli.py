#!/usr/bin/env python3
"""
SecurePass CLI - Command-line interface for the secure password manager.
"""

import argparse
import csv
import getpass
import os
import sys
from typing import Any, Dict, List, Optional

from vault import Vault
from storage_adapter import StorageAdapter
from key_derivation import KeyDerivation
from encryption_engine import EncryptionEngine
from integrity_verifier import IntegrityVerifier
from utils_password import PasswordGenerator
from utils_strength import PasswordStrengthAnalyzer


def _deep_mutable(obj: Any) -> Any:
    """
    Ensure that a given object (dict, list, set, etc.) is mutable.
    This helper prevents accidental modifications of immutable structures
    loaded from storage, which could cause runtime errors when the
    vault attempts to write changes.
    """
    if isinstance(obj, dict):
        return {k: _deep_mutable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_mutable(i) for i in obj]
    if isinstance(obj, set):
        return {_deep_mutable(i) for i in obj}
    return obj


class CLI:
    """Command-line interface for SecurePass password manager."""

    def __init__(self) -> None:
        self.parser = self._create_parser()

    # --------------------------------------------------------------------- #
    #   Argument parsing
    # --------------------------------------------------------------------- #
    def _create_parser(self) -> argparse.ArgumentParser:
        """Create and configure the argument parser."""
        parser = argparse.ArgumentParser(
            description="SecurePass - Local AES-256 Encrypted Password Manager",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  %(prog)s init --path ~/.securepass/vault.json
  %(prog)s put --service github --username user123
  %(prog)s get --service github
  %(prog)s list
  %(prog)s search github
  %(prog)s export credentials.csv
  %(prog)s import credentials.csv
            """,
        )

        # Global options
        parser.add_argument(
            "--path",
            default=os.path.join(os.path.expanduser("~"), ".securepass", "vault.json"),
            help="Path to encrypted vault file (default: ~/.securepass/vault.json)",
        )

        subparsers = parser.add_subparsers(
            dest="command", required=True, help="Available commands"
        )

        # init command
        init_parser = subparsers.add_parser("init", help="Initialize a new vault")
        init_parser.add_argument(
            "--force",
            action="store_true",
            help="Force reinitialization if vault already exists",
        )

        # put command
        put_parser = subparsers.add_parser("put", help="Store a credential")
        put_parser.add_argument("--service", required=True, help="Service name (e.g., github, gmail)")
        put_parser.add_argument("--username", required=True, help="Username/email for the service")
        put_parser.add_argument(
            "--password",
            help="Password (if not provided, a random one will be generated)",
        )
        put_parser.add_argument(
            "--generate",
            action="store_true",
            help="Force generation of a random password",
        )
        put_parser.add_argument(
            "--length",
            type=int,
            default=16,
            help="Length for generated password (default: 16)",
        )
        put_parser.add_argument(
            "--no-uppercase",
            action="store_true",
            help="Exclude uppercase letters in generated password",
        )
        put_parser.add_argument(
            "--no-lowercase",
            action="store_true",
            help="Exclude lowercase letters in generated password",
        )
        put_parser.add_argument(
            "--no-digits",
            action="store_true",
            help="Exclude digits in generated password",
        )
        put_parser.add_argument(
            "--no-symbols",
            action="store_true",
            help="Exclude symbols in generated password",
        )

        # get command
        get_parser = subparsers.add_parser("get", help="Retrieve a credential")
        get_parser.add_argument("--service", required=True, help="Service name to retrieve")
        get_parser.add_argument(
            "--show-password",
            action="store_true",
            help="Show password in output (default: masked)",
        )

        # delete command
        delete_parser = subparsers.add_parser("delete", help="Delete a credential")
        delete_parser.add_argument("--service", required=True, help="Service name to delete")
        delete_parser.add_argument(
            "--confirm",
            action="store_true",
            help="Skip confirmation prompt",
        )

        # list command
        list_parser = subparsers.add_parser("list", help="List all stored services")
        list_parser.add_argument(
            "--verbose",
            action="store_true",
            help="Show usernames along with service names",
        )

        # search command
        search_parser = subparsers.add_parser("search", help="Search services by name")
        search_parser.add_argument("query", help="Search query (partial match)")

        # export command
        export_parser = subparsers.add_parser("export", help="Export vault to CSV (decrypted)")
        export_parser.add_argument(
            "--file",
            required=True,
            help="Output CSV file path",
        )

        # import command
        import_parser = subparsers.add_parser("import", help="Import credentials from CSV")
        import_parser.add_argument(
            "--file",
            required=True,
            help="Input CSV file path (must have columns: service,username,password)",
        )
        import_parser.add_argument(
            "--skip-existing",
            action="store_true",
            help="Skip importing if service already exists",
        )

        return parser

    # --------------------------------------------------------------------- #
    #   Utility methods
    # --------------------------------------------------------------------- #
    def _get_master_password(self, prompt: str = "Enter master password: ") -> str:
        """Securely prompt for master password."""
        while True:
            password = getpass.getpass(prompt)
            if password:
                return password
            print("Error: Master password cannot be empty")

    def _ensure_vault_directory(self, path: str) -> None:
        """Ensure directory exists for vault file."""
        directory = os.path.dirname(os.path.abspath(path))
        if directory and not os.path.exists(directory):
            os.makedirs(directory, mode=0o700, exist_ok=True)

    def _ensure_mutable(self, data: Any) -> Any:
        """
        Return a deep copy of *data* that is guaranteed to be mutable.
        This protects against runtime errors when the vault attempts to
        modify structures loaded from persistent storage.
        """
        return _deep_mutable(data)

    def _get_vault(self, args: argparse.Namespace, require_exists: bool = True) -> Vault:
        """
        Initialise and return a ready-to-use Vault instance.

        This method performs:
          * directory creation,
          * loading (or creating) the vault file,
          * extracting the salt,
          * deriving encryption and integrity keys from the master password,
          * constructing the encryption and integrity components,
          * ensuring the vault data container is mutable.

        Args:
            args: Parsed command-line arguments.
            require_exists: Raise an error if the vault file does not exist.

        Returns:
            A fully configured Vault instance.

        Raises:
            FileNotFoundError: If the vault file is missing and ``require_exists`` is True.
            ValueError: If the vault file is malformed.
        """
        vault_path = args.path
        self._ensure_vault_directory(vault_path)

        storage = StorageAdapter(vault_path)
        raw_data = storage.load()
        raw_data = self._ensure_mutable(raw_data)

        if os.path.exists(vault_path):
            salt_hex = raw_data.get("salt")
            if not salt_hex:
                raise ValueError("Invalid vault format: missing 'salt' field")
            salt_bytes = bytes.fromhex(salt_hex) if isinstance(salt_hex, str) else salt_hex
        else:
            if require_exists:
                raise FileNotFoundError(
                    f"Vault file not found at '{vault_path}'. Run 'init' command first."
                )
            salt_bytes = None
            raw_data = {}

        master_password = self._get_master_password()

        # Derive encryption and integrity keys using PBKDF2 + HKDF
        key_deriver = KeyDerivation(salt_bytes)
        master_key_dict = key_deriver.derive_key(master_password)
        enc_key = master_key_dict["enc_key"]
        auth_key = master_key_dict["auth_key"]

        encryption = EncryptionEngine(enc_key)
        integrity = IntegrityVerifier(auth_key)

        vault = Vault(storage, encryption, integrity)

        # Initialise a new vault if no salt was present
        if not salt_bytes:
            vault.create(master_password)

        return vault

    # --------------------------------------------------------------------- #
    #   Command implementations
    # --------------------------------------------------------------------- #
    def cmd_init(self, args: argparse.Namespace) -> None:
        """Initialise a new vault."""
        vault_path = args.path

        if os.path.exists(vault_path) and not args.force:
            response = input(f"Vault already exists at '{vault_path}'. Overwrite? (y/N): ")
            if response.lower() != "y":
                print("Initialization cancelled.")
                return

        # Securely obtain and confirm master password
        while True:
            master_password = self._get_master_password("Enter new master password: ")
            confirm = self._get_master_password("Confirm master password: ")
            if master_password == confirm:
                break
            print("Error: Passwords do not match. Try again.")

        # Ensure directory exists and initialise vault
        self._ensure_vault_directory(vault_path)
        storage = StorageAdapter(vault_path)
        vault = Vault(storage, None, None)  # encryption/integrity set during create()
        vault.create(master_password)

        print(f"✓ Vault initialized at '{vault_path}'")
        print("  IMPORTANT: Remember your master password - it cannot be recovered!")

    def cmd_put(self, args: argparse.Namespace) -> None:
        """Add or update a credential."""
        vault = self._get_vault(args)

        # Resolve the password to store
        password: Optional[str] = args.password

        # Generate a password if requested or if none was supplied
        if args.generate or not password:
            if not (any(
                not args.no_uppercase,
                not args.no_lowercase,
                not args.no_digits,
                not args.no_symbols,
            )):
                print("Error: At least one character set must be enabled.")
                return

            generator = PasswordGenerator(
                length=args.length,
                use_uppercase=not args.no_uppercase,
                use_lowercase=not args.no_lowercase,
                use_digits=not args.no_digits,
                use_symbols=not args.no_symbols,
            )
            password = generator.generate()

            # Analyse and display strength
            analyzer = PasswordStrengthAnalyzer()
            strength = analyzer.analyze(password)
            print(f"Generated password: {password}")
            print(f"Strength: {strength['score']}/100")
            if strength["suggestions"]:
                print(f"Suggestions: {', '.join(strength['suggestions'])}")

        # Persist the credential
        vault.add_credential(
            service=args.service,
            username=args.username,
            password=password,
        )
        print(f"✓ Stored credential for '{args.service}' (username: {args.username})")

    def cmd_get(self, args: argparse.Namespace) -> None:
        """Retrieve and display a credential."""
        vault = self._get_vault(args)
        credential = vault.get_credential(args.service)

        print(f"Service: {args.service}")
        print(f"Username: {credential['username']}")
        if args.show_password:
            print(f"Password: {credential['password']}")
        else:
            masked = "*" * min(len(credential["password"]), 12)
            print(f"Password: {masked} (use --show-password to reveal)")

    def cmd_delete(self, args: argparse.Namespace) -> None:
        """Delete a credential."""
        if not args.confirm:
            response = input(f"Delete credential for '{args.service}'? (y/N): ")
            if response.lower() != "y":
                print("Deletion cancelled.")
                return

        vault = self._get_vault(args)
        vault.delete_credential(args.service)
        print(f"✓ Deleted credential for '{args.service}'")

    def cmd_list(self, args: argparse.Namespace) -> None:
        """List all stored services."""
        vault = self._get_vault(args)
        services = vault.list_credentials()

        if not services:
            print("Vault is empty.")
            return

        print(f"Stored credentials ({len(services)}):")
        for service in sorted(services):
            if args.verbose:
                cred = vault.get_credential(service)
                print(f"  {service:<20} {cred['username']}")
            else:
                print(f"  {service}")

    def cmd_search(self, args: argparse.Namespace) -> None:
        """Search services by name."""
        vault = self._get_vault(args)
        results = vault.search_credentials(args.query)

        if not results:
            print(f"No credentials found matching '{args.query}'")
            return

        print(f"Found {len(results)} credential(s) matching '{args.query}':")
        for service in sorted(results):
            print(f"  {service}")

    def cmd_export(self, args: argparse.Namespace) -> None:
        """Export vault to CSV (decrypted)."""
        vault = self._get_vault(args)

        # Overwrite protection
        if os.path.exists(args.file):
            response = input(f"File '{args.file}' already exists. Overwrite? (y/N): ")
            if response.lower() != "y":
                print("Export cancelled.")
                return

        # Export decrypted credentials
        vault.export_to_csv(args.file)
        print(f"✓ Exported {len(vault.list_credentials())} credentials to '{args.file}'")
        print("  Note: CSV is unencrypted. Store securely!")

    def cmd_import(self, args: argparse.Namespace) -> None:
        """Import credentials from CSV."""
        if not os.path.exists(args.file):
            print(f"Error: File '{args.file}' not found")
            return

        vault = self._get_vault(args)

        # Read CSV with proper validation
        try:
            with open(args.file, newline="", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                required_fields = {"service", "username", "password"}
                if not required_fields.issubset(reader.fieldnames or []):
                    raise ValueError(f"CSV must contain columns: {', '.join(required_fields)}")
                rows = list(reader)
        except Exception as exc:
            print(f"Error reading CSV file: {exc}")
            return

        if args.skip_existing:
            existing = set(vault.list_credentials())

        # Import each row
        for row in rows:
            vault.add_credential(
                service=row["service"],
                username=row["username"],
                password=row["password"],
            )

        if args.skip_existing:
            imported = vault.list_credentials()
            new_count = len([s for s in imported if s not in existing])
            print(f"✓ Imported {new_count} new credential(s) from '{args.file}'")
        else:
            print(f"✓ Imported credentials from '{args.file}'")

    # --------------------------------------------------------------------- #
    #   Entry point
    # --------------------------------------------------------------------- #
    def run(self) -> None:
        """Main entry point for CLI."""
        args = self.parser.parse_args()

        try:
            if args.command == "init":
                self.cmd_init(args)
            elif args.command == "put":
                self.cmd_put(args)
            elif args.command == "get":
                self.cmd_get(args)
            elif args.command == "delete":
                self.cmd_delete(args)
            elif args.command == "list":
                self.cmd_list(args)
            elif args.command == "search":
                self.cmd_search(args)
            elif args.command == "export":
                self.cmd_export(args)
            elif args.command == "import":
                self.cmd_import(args)
            else:
                self.parser.error(f"Unknown command: {args.command}")

        except FileNotFoundError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        except KeyboardInterrupt:
            print("\nOperation cancelled by user.")
            sys.exit(130)
        except Exception as e:
            print(f"Unexpected error: {e}", file=sys.stderr)
            sys.exit(1)


def main() -> None:
    """Entry point for the SecurePass CLI."""
    cli = CLI()
    cli.run()


if __name__ == "__main__":
    main()