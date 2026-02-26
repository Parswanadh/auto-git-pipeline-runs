import json
from typing import Dict, Any, Optional

# Command constants for the message protocol
COMMAND_REGISTER: str = "register"
COMMAND_LOGIN: str = "login"
COMMAND_CREATE_ROOM: str = "create_room"
COMMAND_JOIN_ROOM: str = "join_room"
COMMAND_LEAVE_ROOM: str = "leave_room"
COMMAND_SEND_MESSAGE: str = "send_message"
COMMAND_GET_HISTORY: str = "get_history"
COMMAND_LIST_ROOMS: str = "list_rooms"
COMMAND_LIST_USERS: str = "list_users"

# Message types
MESSAGE_TYPE_TEXT: str = "text"
MESSAGE_TYPE_SYSTEM: str = "system"

def parse_message(data: str) -> Dict[str, Any]:
    """
    Parse a JSON message string into a dictionary.

    Args:
        data: JSON string containing the message

    Returns:
        Dictionary representation of the message
    """
    try:
        message = json.loads(data)
        return message
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format: {e}")

def validate_command(command: str) -> bool:
    """
    Validate if a command is supported by the protocol.

    Args:
        command: Command string to validate

    Returns:
        True if command is valid, False otherwise
    """
    valid_commands = {
        COMMAND_REGISTER,
        COMMAND_LOGIN,
        COMMAND_CREATE_ROOM,
        COMMAND_JOIN_ROOM,
        COMMAND_LEAVE_ROOM,
        COMMAND_SEND_MESSAGE,
        COMMAND_GET_HISTORY,
        COMMAND_LIST_ROOMS,
        COMMAND_LIST_USERS
    }
    return command in valid_commands

def create_response(success: bool, data: Optional[Dict[str, Any]] = None, error: Optional[str] = None) -> str:
    """
    Create a standardized JSON response message.

    Args:
        success: Whether the operation was successful
        data: Optional data to include in the response
        error: Optional error message if operation failed

    Returns:
        JSON string representing the response
    """
    response = {
        "success": success,
        "data": data if data is not None else {},
        "error": error
    }
    return json.dumps(response)

def create_message(command: str, data: Dict[str, Any]) -> str:
    """
    Create a message following the protocol format.

    Args:
        command: Command to execute
        data: Data payload for the command

    Returns:
        JSON string representing the message
    """
    if not validate_command(command):
        raise ValueError(f"Invalid command: {command}")

    message = {
        "command": command,
        "data": data
    }
    return json.dumps(message)

def extract_message_type(message: Dict[str, Any]) -> str:
    """
    Extract the message type from a parsed message.

    Args:
        message: Parsed message dictionary

    Returns:
        Message type (text or system)
    """
    message_type = message.get("type", MESSAGE_TYPE_TEXT)
    if message_type not in {MESSAGE_TYPE_TEXT, MESSAGE_TYPE_SYSTEM}:
        return MESSAGE_TYPE_TEXT
    return message_type

def validate_message_structure(message: Dict[str, Any]) -> bool:
    """
    Validate the structure of a parsed message.

    Args:
        message: Parsed message dictionary

    Returns:
        True if message structure is valid, False otherwise
    """
    required_fields = ["command", "data"]
    for field in required_fields:
        if field not in message:
            return False
    if not isinstance(message["data"], dict):
        return False
    return True