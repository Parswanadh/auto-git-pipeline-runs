import json
from typing import Any, Dict, Optional

# Define command constants for clarity and easy validation
COMMAND_REGISTER = "register"
COMMAND_LOGIN = "login"
COMMAND_CREATE_ROOM = "create_room"
COMMAND_JOIN_ROOM = "join_room"
COMMAND_LEAVE_ROOM = "leave_room"
COMMAND_SEND_MESSAGE = "send_message"
COMMAND_GET_HISTORY = "get_history"
COMMAND_LIST_ROOMS = "list_rooms"
COMMAND_LIST_USERS = "list_users"

class ProtocolHandler:
    """
    Handles message parsing, validation, and command execution for the chat protocol.

    This class defines the structure for messages exchanged between the client
    and the server, ensuring all commands are well-formed and can be processed.
    It also provides utilities for creating standardized responses.
    """

    def parse_message(self, message: str) -> Dict[str, Any]:
        """
        Parses a JSON string message into a dictionary.

        Args:
            message: The JSON string received from a client.

        Returns:
            A dictionary representing the parsed message.

        Raises:
            json.JSONDecodeError: If the message is not a valid JSON string.
            ValueError: If the parsed JSON is not a dictionary.
        """
        try:
            parsed_data = json.loads(message)
            if not isinstance(parsed_data, dict):
                raise ValueError("Message must be a JSON object.")
            return parsed_data
        except json.JSONDecodeError as e:
            print(f"JSON Decode Error: {e} for message: {message}")
            raise
        except ValueError as e:
            print(f"Protocol Error: {e} for message: {message}")
            raise


    def validate_command(self, command_data: Dict[str, Any]) -> bool:
        """
        Validates if the given command dictionary contains a valid 'command' key
        and the necessary arguments for that command.

        Args:
            command_data: A dictionary representing the parsed command.

        Returns:
            True if the command is valid, False otherwise.
        """
        command = command_data.get("command")
        if not command or not isinstance(command, str):
            return False

        if command == COMMAND_REGISTER:
            return all(k in command_data for k in ["username", "password"])
        elif command == COMMAND_LOGIN:
            return all(k in command_data for k in ["username", "password"])
        elif command == COMMAND_CREATE_ROOM:
            return "room_name" in command_data
        elif command == COMMAND_JOIN_ROOM:
            return "room_name" in command_data
        elif command == COMMAND_LEAVE_ROOM:
            return "room_name" in command_data
        elif command == COMMAND_SEND_MESSAGE:
            return all(k in command_data for k in ["room_name", "message"])
        elif command == COMMAND_GET_HISTORY:
            return "room_name" in command_data
        elif command == COMMAND_LIST_ROOMS:
            return True # No specific arguments needed
        elif command == COMMAND_LIST_USERS:
            return "room_name" in command_data
        else:
            return False

    def create_response(self, success: bool, data: Optional[Dict[str, Any]] = None, error: Optional[str] = None) -> str:
        """
        Creates a standardized JSON response string for client communication.

        Args:
            success: A boolean indicating if the operation was successful.
            data: Optional dictionary containing response data.
            error: Optional string containing an error message if success is False.

        Returns:
            A JSON string representing the response.
        """
        response_payload: Dict[str, Any] = {"success": success}
        if data is not None:
            response_payload["data"] = data
        if error is not None:
            response_payload["error"] = error
        return json.dumps(response_payload)