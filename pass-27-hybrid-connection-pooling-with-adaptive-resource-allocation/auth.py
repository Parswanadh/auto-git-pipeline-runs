

import bcrypt
import json
import sqlite3
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from pathlib import Path

# Configuration constants
TOKEN_EXPIRY_SECONDS: int = 3600
HASH_ROUNDS: int = 12

class AuthManager:
    """Manages user authentication, registration, and login using bcrypt hashing."""

    def __init__(self, database: 'Database') -> None:
        """Initialize the AuthManager with database connection."""
        self.database = database
        self._create_users_table()

    def _create_users_table(self) -> None:
        """Create users table if it doesn't exist."""
        self.database.cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                token TEXT,
                token_expiry TIMESTAMP
            )
        """)

    def _generate_token(self) -> str:
        """Generate a random token for authentication."""
        return bcrypt.gensalt().decode('utf-8')[:32]

    def register(self, username: str, password: str) -> bool:
        """
        Register a new user with hashed password.

        Args:
            username: The desired username
            password: The plain text password

        Returns:
            True if registration successful, False if username exists
        """
        if not username or not password:
            return False

        # Hash the password with bcrypt
        password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt(HASH_ROUNDS)).decode('utf-8')

        try:
            self.database.cursor.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, password_hash)
            )
            return True
        except sqlite3.IntegrityError:
            # Username already exists
            return False

    def login(self, username: str, password: str) -> Optional[str]:
        """
        Authenticate user and generate token.

        Args:
            username: The username
            password: The plain text password

        Returns:
            Authentication token if successful, None otherwise
        """
        if not username or not password:
            return None

        row = self.database.cursor.execute(
            "SELECT password_hash, token, token_expiry FROM users WHERE username = ?",
            (username,)
        ).fetchone()

        if row is None:
            return None  # User doesn't exist

        stored_hash, token, token_expiry = row

        # Verify password
        if not bcrypt.checkpw(password.encode('utf-8'), stored_hash.encode('utf-8')):
            return None  # Invalid password

        # Check if token is valid and not expired
        if token and token_expiry:
            current_time = datetime.now()
            if current_time < datetime.fromisoformat(token_expiry):
                return token  # Return existing valid token

        # Generate new token
        new_token = self._generate_token()
        token_expiry_time = datetime.now() + timedelta(seconds=TOKEN_EXPIRY_SECONDS)

        self.database.cursor.execute(
            "UPDATE users SET token = ?, token_expiry = ? WHERE username = ?",
            (new_token, token_expiry_time.isoformat(), username)
        )

        return new_token

    def validate_token(self, token: str) -> Optional[str]:
        """
        Validate authentication token and return associated username.

        Args:
            token: The authentication token

        Returns:
            Username if token is valid and not expired, None otherwise
        """
        if not token:
            return None

        row = self.database.cursor.execute(
            "SELECT username, token_expiry FROM users WHERE token = ?",
            (token,)
        ).fetchone()

        if row is None:
            return None  # Token not found

        username, token_expiry = row

        # Check if token is expired
        if datetime.now() >= datetime.fromisoformat(token_expiry):
            # Token expired, clear it
            self.database.cursor.execute(
                "UPDATE users SET token = NULL, token_expiry = NULL WHERE username = ?",
                (username,)
            )
            return None

        return username