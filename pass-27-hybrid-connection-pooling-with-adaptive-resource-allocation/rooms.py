"""rooms.py - Chat room management module."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from typing import Dict, List, Set

from database import Database

# ----------------------------------------------------------------------
# Configuration constants
# ----------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
MAX_ROOM_NAME_LENGTH = 50
MAX_USERS_PER_ROOM = 100
DEFAULT_HISTORY_LIMIT = 100
LOGGER_NAME = "room_manager"


# ----------------------------------------------------------------------
# Logging setup
# ----------------------------------------------------------------------
logger = logging.getLogger(LOGGER_NAME)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ----------------------------------------------------------------------
# Core class
# ----------------------------------------------------------------------
class RoomManager:
    """
    Manages chat rooms, including creation, joining, leaving, messaging,
    and history retrieval. Persistent storage is handled via a ``Database``
    instance supplied at construction time.
    """

    # ------------------------------------------------------------------
    # Construction / initialization
    # ------------------------------------------------------------------
    def __init__(self, database: Database) -> None:
        """
        Initialize a new ``RoomManager``.

        Args:
            database: An instantiated ``Database`` object that provides the
                      required SQL operations.
        """
        # Defensive initialization order - both attributes must exist
        # before any method that accesses them is invoked.
        self.db: Database = database
        self.rooms: Dict[str, Set[str]] = {}  # room_name -> set(users)
        self._user_room_map: Dict[str, Set[str]] = {}  # user -> set(room_names)
        self._load_rooms()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _load_rooms(self) -> None:
        """
        Populate the in-memory ``rooms`` mapping from the database.

        This method reads all room names from the ``rooms`` table and
        initializes an empty user set for each. It also reconstructs the
        many-to-many relationship between users and rooms by reading the
        ``room_participants`` join table.
        """
        try:
            # Use the cursor supplied by the Database wrapper.
            cursor = self.db.cursor
            cursor.execute("SELECT name FROM rooms")
            for (name,) in cursor.fetchall():
                self.rooms[name] = set()

            # Re-populate participant mapping.
            cursor.execute(
                """
                SELECT user_username, room_name
                FROM room_participants
                """
            )
            for (username, room_name) in cursor.fetchall():
                if room_name in self.rooms:
                    self.rooms[room_name].add(username)
                    self._user_room_map.setdefault(username, set()).add(room_name)

        except sqlite3.Error as exc:
            logger.error("Failed to load rooms from database: %s", exc)
            raise RuntimeError("Database error while loading rooms.") from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def create_room(self, room_name: str, creator_username: str) -> bool:
        """
        Create a new chat room.

        The operation is atomic: the room name is persisted first, then the
        creator is recorded as a participant. If any step fails, the function
        returns ``False`` and the database remains unchanged.

        Args:
            room_name: Name of the room to create. Must be non-empty and
                       respect the length limit.
            creator_username: Username of the creator. Must not already own
                              another room.

        Returns:
            ``True`` if the room was created successfully, ``False`` otherwise.
        """
        # ---- Input validation -------------------------------------------------
        if not room_name:
            logger.warning("create_room called with empty room name.")
            return False
        if len(room_name) > MAX_ROOM_NAME_LENGTH:
            logger.warning(
                "create_room rejected room name '%s' - exceeds length limit.",
                room_name,
            )
            return False
        if creator_username not in self._user_room_map:
            # Creator does not own any room yet - proceed.
            pass
        else:
            # Creator already owns a room - reject.
            logger.warning(
                "create_room rejected creator '%s' - already owns a room.",
                creator_username,
            )
            return False

        # ---- Persist the room -------------------------------------------------
        try:
            self.db.create_room(room_name, creator_username)
        except sqlite3.IntegrityError as exc:
            logger.warning("create_room failed - integrity error: %s", exc)
            return False
        except Exception as exc:  # pragma: no cover - unexpected errors
            logger.exception("create_room failed with unexpected error.")
            raise RuntimeError(f"Failed to create room '{room_name}'.") from exc

        # ---- Update in-memory structures ---------------------------------------
        self.rooms[room_name] = {creator_username}
        self._user_room_map.setdefault(creator_username, set()).add(room_name)

        # ---- Associate creator with the room in the DB ------------------------
        try:
            self.db.add_user_to_room(creator_username, room_name)
        except sqlite3.IntegrityError as exc:
            logger.warning("Failed to add creator to room participants: %s", exc)
            return False
        except Exception as exc:  # pragma: no cover - unexpected errors
            logger.exception("Failed to associate creator with room.")
            raise RuntimeError("Database error while linking creator to room.") from exc

        logger.info("Room '%s' created by '%s'.", room_name, creator_username)
        return True

    def join_room(self, room_name: str, username: str) -> bool:
        """
        Add a user to an existing room.

        The function checks that the room exists, is not full, and that the
        user is not already a member. If all checks pass, the user is added
        both in memory and in the database.

        Args:
            room_name: Target room name.
            username:    Username to add.

        Returns:
            ``True`` on success, ``False`` if the room does not exist,
            is at capacity, or the user is already a member.
        """
        # ---- Validate room existence -----------------------------------------
        if room_name not in self.rooms:
            logger.warning("join_room called for non-existent room '%s'.", room_name)
            return False

        # ---- Validate capacity -------------------------------------------------
        if len(self.rooms[room_name]) >= MAX_USERS_PER_ROOM:
            logger.warning(
                "join_room rejected user '%s' - room '%s' is at capacity.",
                username,
                room_name,
            )
            return False

        # ---- Validate user status -----------------------------------------------
        if username in self.rooms[room_name]:
            logger.warning("join_room rejected user '%s' - already in room.", username)
            return False

        # ---- Persist the addition ---------------------------------------------
        try:
            self.db.add_user_to_room(username, room_name)
        except sqlite3.IntegrityError as exc:
            logger.warning("join_room failed - integrity error: %s", exc)
            return False
        except Exception as exc:  # pragma: no cover - unexpected errors
            logger.exception("join_room failed with unexpected error.")
            raise RuntimeError("Database error while adding user to room.") from exc

        # ---- Update in-memory structures ----------------------------------------
        self.rooms[room_name].add(username)
        self._user_room_map.setdefault(username, set()).add(room_name)

        logger.info("User '%s' joined room '%s'.", username, room_name)
        return True

    def leave_room(self, room_name: str, username: str) -> bool:
        """
        Remove a user from a room.

        The operation updates both the per-room user set and the global
        participant mapping. If the room becomes empty, it is removed from
        the in-memory cache.

        Args:
            room_name: The room to modify.
            username:  The user to remove.

        Returns:
            ``True`` if removal succeeded, ``False`` if the user was not a
            member of the room.
        """
        # ---- Validate membership -------------------------------------------------
        if room_name not in self.rooms or username not in self.rooms[room_name]:
            logger.warning(
                "leave_room called with user '%s' not in room '%s'.",
                username,
                room_name,
            )
            return False

        # ---- Persist removal ------------------------------------------------------
        try:
            self.db.remove_user_from_room(username, room_name)
        except sqlite3.IntegrityError as exc:
            logger.warning("leave_room failed - integrity error: %s", exc)
            return False
        except Exception as exc:  # pragma: no cover - unexpected errors
            logger.exception("leave_room failed with unexpected error.")
            raise RuntimeError("Database error while removing user from room.") from exc

        # ---- Update in-memory structures -----------------------------------------
        self.rooms[room_name].remove(username)
        self._user_room_map[username].remove(room_name)
        if not self.rooms[room_name]:
            del self.rooms[room_name]

        logger.info("User '%s' left room '%s'.", username, room_name)
        return True

    def get_users_in_room(self, room_name: str) -> List[str]:
        """
        Retrieve a list of usernames currently in the specified room.

        Args:
            room_name: The room to query.

        Returns:
            A list of usernames; an empty list if the room does not exist.
        """
        return list(self.rooms.get(room_name, set()))

    def list_rooms(self) -> List[str]:
        """
        Return a list of all room names currently known to the manager.

        Returns:
            A list containing the names of all existing rooms.
        """
        return list(self.rooms.keys())

    def send_message(self, room_name: str, username: str, message: str) -> bool:
        """
        Store a message in the database for a given room and user.

        The function validates that both the room and the sender are known
        before attempting persistence.

        Args:
            room_name: Target room.
            username:  Sender.
            message:   Text content.

        Returns:
            ``True`` on success, ``False`` otherwise.
        """
        if room_name not in self.rooms or username not in self.rooms[room_name]:
            logger.warning(
                "send_message rejected - user '%s' not in room '%s'.",
                username,
                room_name,
            )
            return False

        try:
            timestamp = datetime.utcnow().isoformat()
            self.db.store_message(username, room_name, message, timestamp)
            logger.debug(
                "Message stored - user='%s' room='%s' timestamp='%s'",
                username,
                room_name,
                timestamp,
            )
            return True
        except sqlite3.IntegrityError as exc:
            logger.warning("send_message failed - integrity error: %s", exc)
            return False
        except Exception as exc:  # pragma: no cover - unexpected errors
            logger.exception("send_message failed with unexpected error.")
            raise RuntimeError("Failed to store message.") from exc

    def get_room_history(self, room_name: str, limit: int = DEFAULT_HISTORY_LIMIT) -> List[dict]:
        """
        Retrieve recent message history for a room.

        Args:
            room_name: The room to query.
            limit:     Maximum number of messages to return (default 100).

        Returns:
            A list of dictionaries, each containing ``username``, ``timestamp``,
            and ``message`` fields. Returns an empty list if the room does not
            exist or no history is available.
        """
        if room_name not in self.rooms:
            logger.warning("get_room_history called for non-existent room '%s'.", room_name)
            return []

        try:
            rows = self.db.get_message_history(room_name, limit)
            history = [
                {
                    "username": row[0],
                    "timestamp": row[1],
                    "message": row[2],
                }
                for row in rows
            ]
            logger.debug("Room history retrieved - room='%s' count='%d'.", room_name, len(history))
            return history
        except Exception as exc:  # pragma: no cover - unexpected errors
            logger.exception("Failed to retrieve room history.")
            raise RuntimeError("Database error while fetching room history.") from exc

    # ------------------------------------------------------------------
    # Additional helper methods
    # ------------------------------------------------------------------
    def get_room_participant_count(self, room_name: str) -> int:
        """
        Return the number of users currently in a room.

        Args:
            room_name: The room to query.

        Returns:
            An integer count; zero if the room does not exist.
        """
        return len(self.rooms.get(room_name, set()))

    def room_exists(self, room_name: str) -> bool:
        """
        Check whether a room with the given name exists.

        Args:
            room_name: Name to check.

        Returns:
            ``True`` if the room exists, ``False`` otherwise.
        """
        return room_name in self.rooms

    def user_is_in_room(self, room_name: str, username: str) -> bool:
        """
        Check if a specific user is a member of a room.

        Args:
            room_name: The room to query.
            username:  The user to check.

        Returns:
            ``True`` if the user is a member, ``False`` otherwise.
        """
        return username in self.rooms.get(room_name, set())