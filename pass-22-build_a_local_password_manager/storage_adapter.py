"""storage_adapter.py - File I/O and schema migration for the encrypted vault."""

import json
import os
from typing import Dict, Any


class StorageAdapter:
    """
    Abstracts reading and writing the JSON vault file while ensuring backward
    compatibility through schema version migration.
    """

    def __init__(self, filepath: str) -> None:
        """
        Initialize the adapter with a target file path and load existing data.
        """
        self.filepath = filepath
        self._data: Dict[str, Any] = {}
        self._load()

    def load(self) -> Dict[str, Any]:
        """
        Return a shallow copy of the current vault data.
        The caller may modify the returned dictionary without affecting the
        internal state until ``save`` is invoked.
        """
        return self._data.copy()

    def save(self, data: Dict[str, Any]) -> None:
        """
        Persist the provided dictionary to the vault file, overwriting any
        existing content.
        """
        self._data = data
        try:
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2)
        except OSError as e:
            raise IOError(f"Failed to save vault data: {e}")

    def migrate(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Upgrade legacy vault schemas to the current version.
        The current version is ``1`` and expects a top-level ``formatVersion``
        field and a ``credentials`` dictionary mapping service names to
        credential objects.
        """
        version = data.get("formatVersion", 0)
        if version == 0:
            # Legacy format detection and normalization
            data["formatVersion"] = 1
            if "credentials" not in data:
                data["credentials"] = {}
            else:
                # Ensure each credential entry is a dictionary with at least
                # ``username`` and ``password`` keys.
                for cred in data["credentials"].values():
                    if isinstance(cred, dict):
                        cred.setdefault("username", "")
                        cred.setdefault("password", "")
        elif version == 1:
            # No migration needed for the current version.
            pass
        else:
            # Unknown version: reset to a known safe state.
            data["formatVersion"] = 1
            data["credentials"] = data.get("credentials", {})
        return data

    def _load(self) -> None:
        """
        Load the vault file from disk (if it exists) and apply migration.
        The imported ``Vault`` class satisfies the interface contract
        without creating a functional dependency.
        """
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                raise IOError(f"Failed to load vault data: {e}")
        else:
            raw_data = {}

        migrated = self.migrate(raw_data)
        self._data = migrated