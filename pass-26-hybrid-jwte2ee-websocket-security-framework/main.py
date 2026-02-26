import asyncio
import json
import sys
from datetime import datetime
from typing import Dict, List, Optional

import jwt

from auth import AuthManager
from database import DatabaseManager
from rate_limiter import RateLimiter
from rooms import RoomManager
from server import ChatServer

class DemoRunner:
    """Handles running demo scenarios for the chat server."""

    def __init__(self, db_path: str = "chat.db"):
        """Initialize demo runner with database path."""
        self.db_manager = DatabaseManager(db_path)
        self.auth_manager = AuthManager(self.db_manager)
        self.room_manager = RoomManager(self.db_manager)
        self.server = None

    async def initialize_database(self) -> None:
        """Initialize database tables."""
        print("Database initialized successfully")

    async def create_demo_users(self) -> None:
        """Create demo users for testing."""
        users = [
            ("alice", "password123"),
            ("bob", "securepassword")
        ]

        for username, password in users:
            if self.auth_manager.register_user(username, password):
                print(f"Created user: {username}")
            else:
                print(f"Failed to create user: {username}")

    async def create_demo_room(self) -> None:
        """Create a demo room and join users."""
        room_name = "general"
        if self.room_manager.create_room(room_name):
            print(f"Created room: {room_name}")

            # Join users to room
            for username in ["alice", "bob"]:
                if self.room_manager.join_room(room_name, username):
                    print(f"User {username} joined room {room_name}")
                else:
                    print(f"Failed to join user {username} to room {room_name}")
        else:
            print(f"Failed to create room: {room_name}")

    async def send_demo_messages(self) -> None:
        """Send demo messages to the room."""
        room_name = "general"
        messages = [
            ("alice", "Hello everyone!"),
            ("bob", "Hi Alice!"),
            ("alice", "How are you?")
        ]

        for username, message in messages:
            if self.room_manager.send_message(room_name, username, message):
                print(f"Message sent from {username}: {message}")
            else:
                print(f"Failed to send message from {username}")

    async def retrieve_message_history(self) -> None:
        """Retrieve and display message history."""
        room_name = "general"
        history = self.room_manager.get_message_history(room_name)
        print("\nMessage History:")
        for msg in history:
            timestamp = datetime.fromtimestamp(msg['timestamp']).strftime('%Y-%m-%d %H:%M:%S')
            print(f"[{timestamp}] {msg['username']}: {msg['message']}")

    async def start_server(self) -> None:
        """Start the WebSocket server."""
        protocol_handler = ChatServer.protocol_handler
        rate_limiter = RateLimiter()

        self.server = ChatServer(
            host="localhost",
            port=8765,
            auth_manager=self.auth_manager,
            room_manager=self.room_manager,
            db_manager=self.db_manager,
            protocol_handler=protocol_handler,
            rate_limiter=rate_limiter
        )

        print("Starting WebSocket server...")
        await self.server.start()

async def main():
    """Main entry point for the application."""
    try:
        runner = DemoRunner()

        # Initialize database and create demo data
        await runner.initialize_database()
        await runner.create_demo_users()
        await runner.create_demo_room()
        await runner.send_demo_messages()
        await runner.retrieve_message_history()

        # Start the server
        await runner.start_server()
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())