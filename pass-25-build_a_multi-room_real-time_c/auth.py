# auth.py
import bcrypt
import sqlite3
from typing import Optional
import asyncio
from datetime import datetime
import json

class AuthManager:
    """
    Manages user authentication, registration, and login.
    Handles user credentials securely using bcrypt hashing.
    """
    def __init__(self, db):
        """
        Initialize the AuthManager with a database connection.

        Args:
            db (Database): Database object for connection management.
        """
        self.db = db
        self._init_db()

    def _init_db(self):
        """
        Initialize the database and create the users table if it doesn't exist.
        """
        conn = self.db.connect()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()

    async def register(self, username: str, password: str) -> bool:
        """
        Register a new user with a username and password.

        Args:
            username (str): The desired username.
            password (str): The user's password.

        Returns:
            bool: True if registration was successful, False otherwise.
        """
        if not username or not password:
            return False

        # Hash the password using bcrypt
        salt = bcrypt.gensalt()
        password_hash = bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')

        try:
            conn = self.db.connect()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, password_hash)
            )
            conn.commit()
            conn.close()
            return True
        except sqlite3.IntegrityError:
            # Username already exists
            return False

    async def login(self, username: str, password: str) -> Optional[str]:
        """
        Authenticate a user with a username and password.

        Args:
            username (str): The username to authenticate.
            password (str): The user's password.

        Returns:
            Optional[str]: A token (username) if authentication is successful, None otherwise.
        """
        if not username or not password:
            return None

        conn = self.db.connect()
        cursor = conn.cursor()
        cursor.execute("SELECT password_hash FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        conn.close()

        if row is None:
            return None

        stored_hash = row[0]
        if bcrypt.checkpw(password.encode('utf-8'), stored_hash.encode('utf-8')):
            # Return a simple token (could be enhanced with JWT or session management)
            return username
        return None

    async def logout(self, token: str) -> bool:
        """
        Logout a user by invalidating their token.

        Args:
            token (str): The user's authentication token.

        Returns:
            bool: True if logout was successful, False otherwise.
        """
        # For this simple implementation, we don't store active sessions
        # In a real application, you would track active sessions and invalidate them here
        return True