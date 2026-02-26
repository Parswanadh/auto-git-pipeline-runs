import asyncio
import json
import sys
from typing import Dict, Any, Optional, List
from datetime import datetime

# Import required modules from the project
# REMOVED ('ChatServer' not in any project file): from server import ChatServer
from auth import AuthManager
from rooms import RoomManager
from database import Database
# REMOVED ('COMMAND_LIST_USERS' not in any project file): from protocol import COMMAND_REGISTER, COMMAND_LOGIN, COMMAND_CREATE_ROOM, COMMAND_JOIN_ROOM, COMMAND_LEAVE_ROOM, COMMAND_SEND_MESSAGE, COMMAND_GET_HISTORY, COMMAND_LIST_ROOMS, COMMAND_LIST_USERS, parse_message, validate_command, create_response
from rate_limiter import RateLimiter

async def main() -> None:
    """
    Main entry point for the chat application.
    Initializes the database, creates demo users, creates a demo room,
    sends test messages, and retrieves message history.
    """
    # Initialize database
    db = Database(db_path="chat.db")
    db._init_database()

    # Initialize core components
    auth_manager = AuthManager(db=db)
    room_manager = RoomManager(db=db)
    rate_limiter = RateLimiter(max_messages=5, time_window=1.0)

    # Create demo users
    user1 = "user1"
    password1 = "password"
    user2 = "user2"
    password2 = "password"

    await auth_manager.register(user1, password1)
    await auth_manager.register(user2, password2)

    print(f"Demo users created: {user1}, {user2}")

    # Create demo room
    room_name = "General"
    await room_manager.create_room(room_name)

    print(f"Demo room created: {room_name}")

    # Send test messages
    token1 = await auth_manager.login(user1, password1)
    if token1:
        await db.store_message(
            sender=user1,
            room=room_name,
            content="Hello everyone! This is a test message.",
            timestamp=datetime.now()
        )
        await db.store_message(
            sender=user1,
            room=room_name,
            content="This is the second test message.",
            timestamp=datetime.now()
        )
        await db.store_message(
            sender=user1,
            room=room_name,
            content="And this is the third test message.",
            timestamp=datetime.now()
        )
        print("Test messages sent from user1 to the General room")

    # Retrieve and print message history
    history = await db.get_history(room_name, limit=100)
    print("\nMessage History for room 'General':")
    for message in history:
        print(f"{message['timestamp']} - {message['sender']}: {message['content']}")

    # Start the chat server
    server = ChatServer(
        host="localhost",
        port=8765,
        auth_manager=auth_manager,
        room_manager=room_manager,
        rate_limiter=rate_limiter
    )

    print("\nStarting chat server...")
    try:
        await server.start()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        await server.stop()
    finally:
        print("Server stopped. Exiting.")

if __name__ == "__main__":
    asyncio.run(main())