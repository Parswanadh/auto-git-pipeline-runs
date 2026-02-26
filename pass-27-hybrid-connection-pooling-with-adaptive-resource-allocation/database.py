import sqlite3
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime

DB_PATH = 'chat.db'


class Database:
    """Handles all database operations for the chat application."""

    def __init__(self, db_path: str = DB_PATH) -> None:
        """Initialize the database connection and create tables if they don't exist."""
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self._create_tables()

    def execute(self, query: str, params: Optional[Union[Tuple[Any, ...], List[Any]]] = None) -> sqlite3.Cursor:
        """Execute a SQL query with optional parameters."""
        if params is None:
            self.cursor.execute(query)
        else:
            self.cursor.execute(query, params)
        return self.cursor

    def _create_tables(self) -> None:
        """Create all necessary tables if they don't exist."""
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                token TEXT,
                token_expiry TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS rooms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS room_users (
                room_id INTEGER,
                user_id INTEGER,
                PRIMARY KEY (room_id, user_id),
                FOREIGN KEY (room_id) REFERENCES rooms(id),
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
            """
        )
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                content TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (room_id) REFERENCES rooms(id),
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
            """
        )
        self.conn.commit()

    def store_message(self, sender: str, room: str, content: str) -> bool:
        """Store a message in the database."""
        try:
            # Get user_id and room_id
            user_id = self.get_user_id(sender)
            if not user_id:
                return False

            room_id = self.get_room_id(room)
            if not room_id:
                return False

            # Insert message
            self.execute(
                "INSERT INTO messages (room_id, user_id, content) VALUES (?, ?, ?)",
                (room_id, user_id, content)
            )
            self.conn.commit()
            return True
        except (sqlite3.Error, TypeError) as e:
            print(f"Error storing message: {e}")
            return False

    def get_message_history(self, room: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve message history for a room."""
        try:
            room_id = self.get_room_id(room)
            if not room_id:
                return []

            self.execute(
                """
                SELECT m.timestamp, u.username, m.content 
                FROM messages m
                JOIN users u ON m.user_id = u.id
                WHERE m.room_id = ?
                ORDER BY m.timestamp DESC
                LIMIT ?
                """,
                (room_id, limit)
            )

            rows = self.cursor.fetchall()
            return [
                {"timestamp": row[0], "sender": row[1], "content": row[2]}
                for row in rows
            ]
        except sqlite3.Error as e:
            print(f"Error retrieving message history: {e}")
            return []

    def get_user_messages(self, username: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve all messages sent by a specific user."""
        try:
            user_id = self.get_user_id(username)
            if not user_id:
                return []

            self.execute(
                """
                SELECT m.timestamp, r.name, m.content 
                FROM messages m
                JOIN rooms r ON m.room_id = r.id
                WHERE m.user_id = ?
                ORDER BY m.timestamp DESC
                LIMIT ?
                """,
                (user_id, limit)
            )

            rows = self.cursor.fetchall()
            return [
                {"timestamp": row[0], "room": row[1], "content": row[2]}
                for row in rows
            ]
        except sqlite3.Error as e:
            print(f"Error retrieving user messages: {e}")
            return []

    def get_user_id(self, username: str) -> Optional[int]:
        """Get the user ID for a given username."""
        try:
            self.execute("SELECT id FROM users WHERE username = ?", (username,))
            result = self.cursor.fetchone()
            return result[0] if result else None
        except sqlite3.Error as e:
            print(f"Error getting user ID: {e}")
            return None

    def get_room_id(self, room_name: str) -> Optional[int]:
        """Get the room ID for a given room name."""
        try:
            self.execute("SELECT id FROM rooms WHERE name = ?", (room_name,))
            result = self.cursor.fetchone()
            return result[0] if result else None
        except sqlite3.Error as e:
            print(f"Error getting room ID: {e}")
            return None

    def create_user(self, username: str, password_hash: str) -> bool:
        """Create a new user in the database."""
        try:
            self.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, password_hash)
            )
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False  # Username already exists
        except sqlite3.Error as e:
            print(f"Error creating user: {e}")
            return False

    def get_user_password_hash(self, username: str) -> Optional[str]:
        """Retrieve the password hash for a user."""
        try:
            self.execute(
                "SELECT password_hash FROM users WHERE username = ?",
                (username,)
            )
            result = self.cursor.fetchone()
            return result[0] if result else None
        except sqlite3.Error as e:
            print(f"Error getting password hash: {e}")
            return None

    def create_room(self, room_name: str) -> bool:
        """Create a new chat room."""
        try:
            self.execute(
                "INSERT INTO rooms (name) VALUES (?)",
                (room_name,)
            )
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False  # Room already exists
        except sqlite3.Error as e:
            print(f"Error creating room: {e}")
            return False

    def add_user_to_room(self, username: str, room_name: str) -> bool:
        """Add a user to a room."""
        try:
            user_id = self.get_user_id(username)
            if not user_id:
                return False

            room_id = self.get_room_id(room_name)
            if not room_id:
                return False

            self.execute(
                "INSERT INTO room_users (room_id, user_id) VALUES (?, ?)",
                (room_id, user_id)
            )
            self.conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"Error adding user to room: {e}")
            return False

    def remove_user_from_room(self, username: str, room_name: str) -> bool:
        """Remove a user from a room."""
        try:
            user_id = self.get_user_id(username)
            if not user_id:
                return False

            room_id = self.get_room_id(room_name)
            if not room_id:
                return False

            self.execute(
                "DELETE FROM room_users WHERE room_id = ? AND user_id = ?",
                (room_id, user_id)
            )
            self.conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"Error removing user from room: {e}")
            return False

    def get_users_in_room(self, room_name: str) -> List[str]:
        """Get all users in a specific room."""
        try:
            room_id = self.get_room_id(room_name)
            if not room_id:
                return []

            self.execute(
                """
                SELECT u.username 
                FROM users u
                JOIN room_users ru ON u.id = ru.user_id
                WHERE ru.room_id = ?
                """,
                (room_id,)
            )

            return [row[0] for row in self.cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"Error getting room users: {e}")
            return []

    def get_all_rooms(self) -> List[str]:
        """Get all available rooms."""
        try:
            self.execute("SELECT name FROM rooms")
            return [row[0] for row in self.cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"Error getting rooms: {e}")
            return []

    def close(self) -> None:
        """Close the database connection."""
        try:
            self.conn.close()
        except sqlite3.Error as e:
            print(f"Error closing database: {e}")