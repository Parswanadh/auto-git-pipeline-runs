# vaultcli

A lightweight command-line password manager that stores credentials in an encrypted JSON vault using AES-256-GCM, providing secure master-password derived keys, random password generation, strength analysis, and CSV import/export.

---

## Features

- Derives an AES-256-GCM key from a master password via PBKDF2 with a unique salt and high iteration count.  
- Adds, retrieves, deletes, lists, and searches credentials by service name.  
- Generates random passwords with configurable length and character-set options.  
- Stores all data in an encrypted JSON vault protected by a versioned wrapper.  
- Analyzes password strength, scores it, and suggests improvements.  
- Exports the decrypted vault to CSV and imports from CSV.

---

## Architecture

The project consists of six modules that communicate through well-defined interfaces:

1. **key_derivation.py** - Generates a master secret from the user password and expands it with HKDF into separate encryption and authentication subkeys.  
2. **encryption_engine.py** - Performs AEAD encryption and decryption using the subkeys, handling nonce management and tag verification.  
3. **integrity_verifier.py** - Validates the authenticity tag produced by the encryption engine before any plaintext is returned.  
4. **vault.py** - Wraps the JSON schema, manages versioning, and orchestrates encryption/decryption calls.  
5. **storage_adapter.py** - Abstracts file I/O, providing load and save operations for the vault file.  
6. **cli.py** - Parses command-line arguments with argparse and dispatches to the appropriate functionality.  

Data flows from the CLI entry point to the vault manager, which coordinates key derivation, encryption, and storage, ensuring that each operation is both confidential and tamper-evident.

---

## Installation

```bash
git clone https://github.com/yourname/vaultcli.git
cd vaultcli
pip install -r requirements.txt
```

---

## Usage

### Python API

```python
from vaultcli.vault import Vault
vault = Vault("my_secret")
vault.add("service", {"user": "alice", "pass": "s3cr3t"})
print(vault.list_services())
```

### CLI

```bash
python vaultcli main.py add --service github --user alice --pass s3cr3t
python vaultcli main.py list
python vaultcli main.py export --output credentials.csv
```

---

## File Overview

| File | Description |
|------|-------------|
| `main.py` | Entry-point script that exposes the CLI and runs demo functionality. |
| `vault.py` | Manages the encrypted vault, versioned wrapper, and coordination of CRUD operations. |
| `key_derivation.py` | Derives encryption and authentication keys from the master password using PBKDF2 and HKDF. |
| `encryption_engine.py` | Implements AES-256-GCM AEAD encryption and decryption with nonce handling. |
| `integrity_verifier.py` | Checks authentication tags to ensure data integrity before decryption. |
| `storage_adapter.py` | Abstracts reading and writing the vault JSON file to disk. |
| `cli.py` | Parses command-line arguments and routes commands to the appropriate module. |
| `utils_password.py` | Provides a random password generator with configurable character sets. |
| `utils_strength.py` | Analyzes password strength and returns a score with improvement tips. |
| `requirements.txt` | Lists third-party dependencies (cryptography, pytest, etc.). |
| `README.md` | Documentation for users and contributors. |

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `VAULT_PASSPHRASE` | *prompted at runtime* | Master password used to derive the encryption key; if omitted, the program prompts securely. |
| `VAULT_FILE` | `vault.json` | Path to the encrypted vault file where credentials are stored. |
| `MAX_PASSWORD_LENGTH` | `24` | Upper bound for generated password length. |
| `MIN_PASSWORD_LENGTH` | `12` | Lower bound for generated password length. |

Copy `.env.example` to `.env` and edit the values as needed.

---

## Testing

```bash
pytest tests/
```

---

## Limitations

- The CLI currently supports only Unix-like environments for secure password input.  
- Exporting to CSV stores passwords in plain text; ensure the CSV file is protected.  
- Future work includes adding multi-factor authentication and a graphical interface.

## License

MIT