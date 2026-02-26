import sqlite3
from typing import List, Dict, Optional
from datetime import datetime
import os

DB_PATH: str = "chat.db"

class DatabaseManager:
    def __init__(self, db_path: str = DB_PATH) -> None:
        """Initialize the database manager with the specified database file."""
        self.db_path = db_path
        self._initialize_database()

    def _initialize_database(self) -> None:
        """Create the necessary database tables if they don't exist."""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Create users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Create rooms table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS rooms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Create room memberships table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS room_members (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    room_name TEXT NOT NULL,
                    username TEXT NOT NULL,
                    joined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (room_name) REFERENCES rooms (name),
                    UNIQUE(room_name, username)
                )
            ''')

            # Create messages table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    room_name TEXT NOT NULL,
                    username TEXT NOT NULL,
                    message TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (room_name) REFERENCES rooms (name)
                )
            ''')

            conn.commit()
        except sqlite3.Error as e:
            print(f"Database initialization failed: {str(e)}")
            if conn:
                conn.rollback()
            raise
        finally:
            if conn:
                conn.close()

    def create_user(self, username: str, password_hash: str) -> bool:
        """Create a new user with the given username and password hash."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                    (username, password_hash)
                )
                conn.commit()
                return True
        except sqlite3.IntegrityError:
            # Username already exists
            return False

    def get_user_password_hash(self, username: str) -> Optional[str]:
        """Retrieve the password hash for the given username."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT password_hash FROM users WHERE username = ?",
                (username,)
            )
            result = cursor.fetchone()
            return result[0] if result else None

    def create_room(self, room_name: str) -> bool:
        """Create a new chat room with the given name."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO rooms (name) VALUES (?)",
                    (room_name,)
                )
                conn.commit()
                return True
        except sqlite3.IntegrityError:
            # Room already exists
            return False

    def room_exists(self, room_name: str) -> bool:
        """Check if a room with the given name exists."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT 1 FROM rooms WHERE name = ?",
                (room_name,)
            )
            return cursor.fetchone() is not None

    def add_message(self, room_name: str, username: str, message: str, timestamp: float) -> bool:
        """Add a message to the specified room."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    '''
                    INSERT INTO messages (room_name, username, message, timestamp)
                    VALUES (?, ?, ?, ?)
                    ''',
                    (room_name, username, message, datetime.fromtimestamp(timestamp))
                )
                conn.commit()
                return True
        except sqlite3.Error:
            return False

    def get_message_history(self, room_name: str, limit: int = 100) -> List[Dict[str, any]]:
        """Retrieve the message history for the specified room."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                '''
                SELECT username, message, timestamp
                FROM messages
                WHERE room_name = ?
                ORDER BY timestamp ASC
                LIMIT ?
                ''',
                (room_name, limit)
            )
            rows = cursor.fetchall()
            return [
                {
                    'username': row[0],
                    'message': row[1],
                    'timestamp': row[2].timestamp()
                }
                for row in rows
            ]

    def get_users_in_room(self, room_name: str) -> List[str]:
        """Retrieve the list of users in the specified room."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                '''
                SELECT username
                FROM room_members
                WHERE room_name = ?
                ''',
                (room_name,)
            )
            rows = cursor.fetchall()
            return [row[0] for row in rows]

    def join_room(self, room_name: str, username: str) -> bool:
        """Add a user to the specified room."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    '''
                    INSERT INTO room_members (room_name, username)
                    VALUES (?, ?)
                    ''',
                    (room_name, username)
                )
                conn.commit()
                return True
        except sqlite3.IntegrityError:
            # User is already in the room
            return False

    def leave_room(self, room_name: str, username: str) -> bool:
        """Remove a user from the specified room."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                '''
                DELETE FROM room_members
                WHERE room_name = ? AND username = ?
                ''',
                (room_name, username)
            )
            conn.commit()
            return cursor.rowcount > 0