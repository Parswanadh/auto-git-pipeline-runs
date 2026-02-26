import sqlite3
from typing import List, Dict, Any, Optional
from datetime import datetime
import json

class RoomManager:
    def __init__(self, db_manager: 'DatabaseManager') -> None:
        """
        Initialize the RoomManager with a DatabaseManager instance.

        Args:
            db_manager: The DatabaseManager instance to use for database operations.
        """
        self.db = db_manager

    def create_room(self, room_name: str, creator_username: str) -> bool:
        """
        Create a new chat room.

        Args:
            room_name: The name of the room to create.
            creator_username: The username of the room creator.

        Returns:
            bool: True if the room was created successfully, False otherwise.
        """
        if not room_name or not creator_username:
            return False

        if self.db.room_exists(room_name):
            return False

        return self.db.create_room(room_name, creator_username)

    def join_room(self, room_name: str, username: str) -> bool:
        """
        Add a user to a chat room.

        Args:
            room_name: The name of the room to join.
            username: The username of the user joining.

        Returns:
            bool: True if the user joined successfully, False otherwise.
        """
        if not room_name or not username:
            return False

        if not self.db.room_exists(room_name):
            return False

        return self.db.add_user_to_room(room_name, username)

    def leave_room(self, room_name: str, username: str) -> bool:
        """
        Remove a user from a chat room.

        Args:
            room_name: The name of the room to leave.
            username: The username of the user leaving.

        Returns:
            bool: True if the user left successfully, False otherwise.
        """
        if not room_name or not username:
            return False

        if not self.db.room_exists(room_name):
            return False

        return self.db.remove_user_from_room(room_name, username)

    def get_users_in_room(self, room_name: str) -> List[str]:
        """
        Get a list of users currently in a chat room.

        Args:
            room_name: The name of the room to query.

        Returns:
            List[str]: A list of usernames in the room, or an empty list if the room doesn't exist.
        """
        if not room_name:
            return []

        return self.db.get_users_in_room(room_name)

    def get_all_rooms(self) -> List[str]:
        """
        Get a list of all existing chat rooms.

        Returns:
            List[str]: A list of room names.
        """
        return self.db.list_rooms()

    def send_message(self, room_name: str, sender_username: str, message: str) -> bool:
        """
        Send a message to a chat room.

        Args:
            room_name: The name of the room to send the message to.
            sender_username: The username of the message sender.
            message: The message content.

        Returns:
            bool: True if the message was sent successfully, False otherwise.
        """
        if not room_name or not sender_username or not message:
            return False

        if not self.db.room_exists(room_name):
            return False

        if sender_username not in self.db.get_users_in_room(room_name):
            return False

        timestamp = datetime.now().timestamp()
        return self.db.store_message(room_name, sender_username, message, timestamp)

    def get_message_history(self, room_name: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get the message history for a chat room.

        Args:
            room_name: The name of the room to retrieve history for.
            limit: The maximum number of messages to retrieve.

        Returns:
            List[Dict[str, Any]]: A list of message dictionaries, or an empty list if the room doesn't exist.
        """
        if not room_name:
            return []

        if not self.db.room_exists(room_name):
            return []

        return self.db.get_room_history(room_name, limit)