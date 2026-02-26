import json
from typing import Dict, Any, Optional, List

SUPPORTED_COMMANDS: List[str] = [
    'register', 'login', 'create_room', 'join_room', 'leave_room',
    'send_message', 'get_history', 'list_rooms', 'list_users'
]
MAX_MESSAGE_LENGTH: int = 1000

class MessageProtocol:
    def __init__(self) -> None:
        """Initialize the message protocol handler."""
        pass

    def parse_message(self, raw_data: str) -> Dict[str, Any]:
        """
        Parse raw JSON data into a dictionary.

        Args:
            raw_data: JSON string received from client

        Returns:
            Dictionary containing parsed message data

        Raises:
            ValueError: If JSON parsing fails or required fields are missing
        """
        try:
            message = json.loads(raw_data)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format: {e}")

        if not isinstance(message, dict):
            raise ValueError("Message must be a JSON object")

        if 'command' not in message or 'data' not in message:
            raise ValueError("Message must contain 'command' and 'data' fields")

        if not isinstance(message['command'], str):
            raise ValueError("'command' must be a string")

        if not isinstance(message['data'], dict):
            raise ValueError("'data' must be a JSON object")

        return message

    def validate_command(self, command: str) -> bool:
        """
        Validate if a command is supported.

        Args:
            command: Command string to validate

        Returns:
            True if command is supported, False otherwise
        """
        return command in SUPPORTED_COMMANDS

    def create_response(self, success: bool, data: Optional[Dict[str, Any]] = None,
                       error: Optional[str] = None, command: Optional[str] = None) -> str:
        """
        Create a JSON response message.

        Args:
            success: Whether the operation was successful
            data: Optional data to include in response
            error: Optional error message if operation failed
            command: Optional command to include in response

        Returns:
            JSON string response
        """
        response = {
            'success': success,
            'data': data if data is not None else {},
            'command': command if command is not None else None
        }

        if error is not None:
            response['error'] = error

        return json.dumps(response)

    def validate_message_content(self, content: str) -> bool:
        """
        Validate message content length and format.

        Args:
            content: Message content string

        Returns:
            True if message is valid, False otherwise
        """
        if not isinstance(content, str):
            return False

        if len(content) == 0 or len(content) > MAX_MESSAGE_LENGTH:
            return False

        return True