import sqlite3
from typing import List, Dict, Any, Optional
from datetime import datetime
import asyncio

class Database:
    def __init__(self, db_path: str = "chat.db") -> None:
        """Initialize the database connection and create tables if they don't exist."""
        self.db_path = db_path
        self.connection = None
        self.cursor = None
        self._init_database()

    def _init_database(self) -> None:
        """Initialize the database connection and create necessary tables."""
        try:
            self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
            self.connection.row_factory = sqlite3.Row
            self.cursor = self.connection.cursor()
            self.create_tables()
        except sqlite3.Error as e:
            print(f"Error initializing database: {e}")
            raise

    def create_tables(self) -> None:
        """Create the necessary tables for the chat application."""
        create_users_table = """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """

        create_rooms_table = """
        CREATE TABLE IF NOT EXISTS rooms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """

        create_messages_table = """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sender_id INTEGER NOT NULL,
            room_id INTEGER NOT NULL,
            content TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (sender_id) REFERENCES users(id),
            FOREIGN KEY (room_id) REFERENCES rooms(id)
        )
        """

        create_user_rooms_table = """
        CREATE TABLE IF NOT EXISTS user_rooms (
            user_id INTEGER NOT NULL,
            room_id INTEGER NOT NULL,
            joined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, room_id),
            FOREIGN KEY (user_id) REFERENCES users(id),
            FOREIGN KEY (room_id) REFERENCES rooms(id)
        )
        """

        try:
            self.cursor.execute(create_users_table)
            self.cursor.execute(create_rooms_table)
            self.cursor.execute(create_messages_table)
            self.cursor.execute(create_user_rooms_table)
            self.connection.commit()
        except sqlite3.Error as e:
            print(f"Error creating tables: {e}")
            self.connection.rollback()
            raise

    async def store_message(self, sender: str, room: str, content: str) -> None:
        """Store a message in the database."""
        try:
            # Get sender_id and room_id
            self.cursor.execute("SELECT id FROM users WHERE username = ?", (sender,))
            sender_row = self.cursor.fetchone()
            if not sender_row:
                raise ValueError(f"User {sender} not found")

            self.cursor.execute("SELECT id FROM rooms WHERE name = ?", (room,))
            room_row = self.cursor.fetchone()
            if not room_row:
                raise ValueError(f"Room {room} not found")

            sender_id = sender_row['id']
            room_id = room_row['id']

            # Insert message
            self.cursor.execute(
                "INSERT INTO messages (sender_id, room_id, content) VALUES (?, ?, ?)",
                (sender_id, room_id, content)
            )
            self.connection.commit()
        except sqlite3.Error as e:
            print(f"Error storing message: {e}")
            self.connection.rollback()
            raise

    async def get_history(self, room: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve message history for a room."""
        try:
            self.cursor.execute("""
                SELECT messages.id, users.username as sender, messages.content,
                       datetime(messages.timestamp) as timestamp
                FROM messages
                JOIN users ON messages.sender_id = users.id
                JOIN rooms ON messages.room_id = rooms.id
                WHERE rooms.name = ?
                ORDER BY messages.timestamp DESC
                LIMIT ?
            """, (room, limit))

            rows = self.cursor.fetchall()
            history = [dict(row) for row in rows]
            return history
        except sqlite3.Error as e:
            print(f"Error retrieving history: {e}")
            raise

    async def get_user_messages(self, username: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve messages sent by a specific user."""
        try:
            self.cursor.execute("""
                SELECT messages.id, rooms.name as room, messages.content,
                       datetime(messages.timestamp) as timestamp
                FROM messages
                JOIN users ON messages.sender_id = users.id
                JOIN rooms ON messages.room_id = rooms.id
                WHERE users.username = ?
                ORDER BY messages.timestamp DESC
                LIMIT ?
            """, (username, limit))

            rows = self.cursor.fetchall()
            messages = [dict(row) for row in rows]
            return messages
        except sqlite3.Error as e:
            print(f"Error retrieving user messages: {e}")
            raise

    def close(self) -> None:
        """Close the database connection."""
        if self.connection:
            self.connection.close()