# rooms.py
import asyncio
from typing import List, Dict, Optional
from collections import defaultdict

class RoomManager:
    def __init__(self) -> None:
        """
        Initializes the RoomManager with empty data structures for rooms and user memberships.
        """
        self._rooms: Dict[str, List[str]] = defaultdict(list)  # Maps room names to lists of usernames
        self._user_rooms: Dict[str, List[str]] = defaultdict(list)  # Maps usernames to lists of room names

    def create_room(self, room_name: str) -> bool:
        """
        Creates a new chat room with the given name.

        Args:
            room_name (str): The name of the room to create.

        Returns:
            bool: True if the room was created successfully, False if it already exists.
        """
        if room_name in self._rooms:
            return False
        self._rooms[room_name] = []
        return True

    def join_room(self, username: str, room_name: str) -> bool:
        """
        Adds a user to a chat room.

        Args:
            username (str): The name of the user joining.
            room_name (str): The name of the room to join.

        Returns:
            bool: True if the user successfully joined the room, False if the room doesn't exist or user is already in the room.
        """
        if room_name not in self._rooms:
            return False
        if username in self._rooms[room_name]:
            return False
        self._rooms[room_name].append(username)
        self._user_rooms[username].append(room_name)
        return True

    def leave_room(self, username: str, room_name: str) -> bool:
        """
        Removes a user from a chat room.

        Args:
            username (str): The name of the user leaving.
            room_name (str): The name of the room to leave.

        Returns:
            bool: True if the user successfully left the room, False if the room doesn't exist or user wasn't in the room.
        """
        if room_name not in self._rooms:
            return False
        if username not in self._rooms[room_name]:
            return False
        self._rooms[room_name].remove(username)
        self._user_rooms[username].remove(room_name)
        return True

    def list_rooms(self) -> List[str]:
        """
        Lists all available chat rooms.

        Returns:
            List[str]: A list of all room names.
        """
        return list(self._rooms.keys())

    def list_users_in_room(self, room_name: str) -> List[str]:
        """
        Lists all users currently in a specific chat room.

        Args:
            room_name (str): The name of the room to query.

        Returns:
            List[str]: A list of usernames in the specified room.
        """
        return self._rooms.get(room_name, [])