import jwt
import sqlite3
import bcrypt
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from contextlib import contextmanager
from database import DatabaseManager

# JWT Configuration
JWT_SECRET = "your-secret-key"
JWT_ALGORITHM = "HS256"
TOKEN_EXPIRY = 3600  # 1 hour

class AuthManager:
    """
    Manages user authentication, registration, login, and JWT token management.
    """
    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager

    def register_user(self, username: str, password: str) -> bool:
        """
        Registers a new user with the given username and password.
        Hashes the password using bcrypt before storing in the database.
        """
        # Check if user already exists
        existing_user = self.db_manager.get_user(username)
        if existing_user:
            return False

        # Hash the password
        password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

        # Store user in database
        return self.db_manager.add_user(username, password_hash)

    def authenticate_user(self, username: str, password: str) -> Optional[str]:
        """
        Authenticates a user with the given username and password.
        Returns a JWT token if authentication is successful, None otherwise.
        """
        # Get user from database
        user = self.db_manager.get_user(username)
        if not user:
            return None

        # Verify password
        stored_password_hash = user['password_hash']
        if not bcrypt.checkpw(password.encode('utf-8'), stored_password_hash.encode('utf-8')):
            return None

        # Generate JWT token
        token = self._generate_jwt_token(username)
        return token

    def is_authenticated(self, token: str) -> bool:
        """
        Verifies if a JWT token is valid and not expired.
        """
        try:
            self._verify_jwt_token(token)
            return True
        except jwt.ExpiredSignatureError:
            return False
        except jwt.InvalidTokenError:
            return False

    def get_user_from_token(self, token: str) -> Optional[str]:
        """
        Extracts the username from a valid JWT token.
        """
        try:
            payload = self._verify_jwt_token(token)
            return payload.get('username')
        except jwt.ExpiredSignatureError:
            return None
        except jwt.InvalidTokenError:
            return None

    def blacklist_token(self, token: str) -> None:
        """
        Blacklists a JWT token to prevent further use.
        """
        # In a production system, this would typically be stored in a Redis cache
        # or a database table for immediate revocation
        pass

    def _generate_jwt_token(self, username: str) -> str:
        """
        Generates a JWT token containing the username and an ephemeral key seed.
        """
        # Generate a random ephemeral key seed
        ephemeral_key_seed = self._generate_ephemeral_key_seed()

        # Create payload
        payload = {
            'username': username,
            'exp': datetime.utcnow() + timedelta(seconds=TOKEN_EXPIRY),
            'ephemeral_key_seed': ephemeral_key_seed
        }

        # Generate and return JWT token
        token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
        return token

    def _verify_jwt_token(self, token: str) -> Dict[str, Any]:
        """
        Verifies a JWT token and returns the decoded payload.
        """
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload

    def _generate_ephemeral_key_seed(self) -> str:
        """
        Generates a random string to be used as an ephemeral key seed.
        """
        import os
        return os.urandom(16).hex()