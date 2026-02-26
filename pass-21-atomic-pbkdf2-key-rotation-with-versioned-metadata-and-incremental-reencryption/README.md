# VaultPass

VaultPass is a local command-line password manager that encrypts a JSON vault with AES-256 using a master password derived via PBKDF2.

---

## Features

- Master password-derived encryption with versioned key metadata  
- CRUD operations for credentials keyed by service name  
- Configurable random password generator with strength analysis  
- Encrypted vault storage and CSV export/import  
- Atomic key rotation without full vault re-encryption  

## Architecture

VaultPass is organized into five modules. The `vault.py` module handles AES-256 encryption and decryption of the JSON vault, using a master key derived from the user-provided master password and storing version metadata for key rotation. The `credential.py` module provides CRUD operations that associate a service name with a username and password, persisting them within the encrypted vault. The `password.py` module generates random passwords of user-specified length and character sets, while the `strength.py` module evaluates password entropy and offers improvement suggestions. The `main.py` module ties these components together, exposing a CLI built with `argparse` and also offering a small Python API for programmatic access. Data flows from the CLI through the appropriate module, ensuring that all I/O passes through the encrypted vault and that any key rotation updates only the affected credentials.

## Installation

git clone https://github.com/yourname/vaultpass.git
cd vaultpass
pip install -r requirements.txt

## Usage

### Python API

```python
from vault import Vault
vault = Vault(master_password="secret")
vault.add_credential("github", "user1", "p@ssw0rd")
print(vault.list_credentials())
```

### CLI

```bash
python main.py --help
python main.py --add github user1 "p@ssw0rd"
python main.py --list
python main.py --export
```

## File Overview

| File | Description |
|------|-------------|
| `vault.py` | Implements AES-256 encryption/decryption of the vault file, managing versioned key metadata. |
| `credential.py` | Provides functions to add, retrieve, delete, list, and search credentials by service name. |
| `password.py` | Generates random passwords with configurable length and character sets. |
| `strength.py` | Analyzes password strength, scores it, and suggests improvements. |
| `main.py` | Orchestrates the CLI, parses arguments, and delegates to the appropriate module. |
| `requirements.txt` | Lists third-party dependencies such as `cryptography` and `argparse`. |
| `README.md` | This documentation, describing the project, installation, usage, and licensing. |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `VAULT_PASSWORD` | `None` | The master password entered by the user; if omitted, the program will prompt interactively. |

Copy `.env.example` to `.env` and fill in your values.

## Limitations

- The current implementation stores the master password only in memory; it is not persisted to disk.  
- CSV export temporarily decrypts the vault, exposing credentials in plaintext during the export process.

## License

MIT