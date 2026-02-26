import asyncio
import json
import sys
import websockets
from typing import Optional, List, Dict, Any


HOST = "localhost"
PORT = 8765


class ChatClient:
    """A WebSocket client for the chat server with CLI interface."""

    def __init__(self, host: str = "localhost", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self.websocket = None
        self.token = None
        self.username = None
        self.current_room = None

    async def connect(self) -> None:
        """Establish connection to the WebSocket server."""
        try:
            self.websocket = await websockets.connect(f"ws://{self.host}:{self.port}")
            print(f"Connected to server at {self.host}:{self.port}")
        except Exception as e:
            print(f"Connection error: {e}")
            sys.exit(1)

    async def _send_command(self, command: str, **kwargs) -> Dict[str, Any]:
        """Send a command to the server and return the response."""
        if not self.websocket:
            await self.connect()
        
        payload = {"command": command, **kwargs}
        if self.token:
            payload["token"] = self.token

        try:
            await self.websocket.send(json.dumps(payload))
            response = await self.websocket.recv()
            return json.loads(response)
        except Exception as e:
            print(f"Communication error: {e}")
            return {"success": False, "error": str(e)}

    async def register(self, username: str, password: str) -> bool:
        """Register a new user account."""
        response = await self._send_command(
            "register", username=username, password=password
        )
        if response.get("success"):
            print("Registration successful")
            return True
        else:
            print(f"Registration failed: {response.get('error', 'Unknown error')}")
            return False

    async def login(self, username: str, password: str) -> Optional[str]:
        """Login with existing credentials and store the auth token."""
        response = await self._send_command("login", username=username, password=password)
        if response.get("success"):
            self.token = response["data"]["token"]
            self.username = username
            print("Login successful")
            return self.token
        else:
            print(f"Login failed: {response.get('error', 'Unknown error')}")
            return None

    async def create_room(self, room_name: str) -> bool:
        """Create a new chat room."""
        response = await self._send_command("create_room", room_name=room_name)
        if response.get("success"):
            print(f"Room '{room_name}' created successfully")
            return True
        else:
            print(f"Failed to create room: {response.get('error', 'Unknown error')}")
            return False

    async def join_room(self, room_name: str) -> bool:
        """Join an existing chat room."""
        response = await self._send_command("join_room", room_name=room_name)
        if response.get("success"):
            self.current_room = room_name
            print(f"Joined room '{room_name}'")
            return True
        else:
            print(f"Failed to join room: {response.get('error', 'Unknown error')}")
            return False

    async def leave_room(self, room_name: str) -> bool:
        """Leave the current chat room."""
        response = await self._send_command("leave_room", room_name=room_name)
        if response.get("success"):
            if self.current_room == room_name:
                self.current_room = None
            print(f"Left room '{room_name}'")
            return True
        else:
            print(f"Failed to leave room: {response.get('error', 'Unknown error')}")
            return False

    async def send_message(self, room_name: str, message: str) -> bool:
        """Send a message to the specified room."""
        response = await self._send_command(
            "send_message", room_name=room_name, message=message
        )
        if response.get("success"):
            print(f"Message sent to '{room_name}'")
            return True
        else:
            print(f"Failed to send message: {response.get('error', 'Unknown error')}")
            return False

    async def get_history(self, room_name: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve message history for a room."""
        response = await self._send_command(
            "get_history", room_name=room_name, limit=limit
        )
        if response.get("success"):
            history = response["data"]["history"]
            print(f"\nMessage history for '{room_name}':")
            for msg in history:
                print(f"[{msg['timestamp']}] {msg['username']}: {msg['message']}")
            return history
        else:
            print(f"Failed to get history: {response.get('error', 'Unknown error')}")
            return []

    async def list_rooms(self) -> List[str]:
        """List all available chat rooms."""
        response = await self._send_command("list_rooms")
        if response.get("success"):
            rooms = response["data"]["rooms"]
            print("\nAvailable rooms:")
            for room in rooms:
                print(f"- {room}")
            return rooms
        else:
            print(f"Failed to list rooms: {response.get('error', 'Unknown error')}")
            return []

    async def list_users(self, room_name: str) -> List[str]:
        """List users in a specific room."""
        response = await self._send_command("list_users", room_name=room_name)
        if response.get("success"):
            users = response["data"]["users"]
            print(f"\nUsers in '{room_name}':")
            for user in users:
                print(f"- {user}")
            return users
        else:
            print(f"Failed to list users: {response.get('error', 'Unknown error')}")
            return []

    def start_cli(self) -> None:
        """Start the interactive command-line interface."""
        print("\nChat Client CLI - Type 'help' for commands\n")
        asyncio.get_event_loop().run_until_complete(self._cli_loop())

    async def _cli_loop(self) -> None:
        """Main CLI input loop."""
        await self.connect()

        while True:
            try:
                cmd = input("> ").strip().lower()
                if cmd == "help":
                    self._print_help()
                elif cmd == "register":
                    await self._handle_register()
                elif cmd == "login":
                    await self._handle_login()
                elif cmd == "create_room":
                    await self._handle_create_room()
                elif cmd == "join":
                    await self._handle_join_room()
                elif cmd == "leave":
                    await self._handle_leave_room()
                elif cmd == "send":
                    await self._handle_send_message()
                elif cmd == "history":
                    await self._handle_get_history()
                elif cmd == "rooms":
                    await self.list_rooms()
                elif cmd == "users":
                    await self._handle_list_users()
                elif cmd in ["exit", "quit"]:
                    print("Goodbye!")
                    if self.websocket:
                        await self.websocket.close()
                    break
                else:
                    print("Unknown command. Type 'help' for available commands.")
            except KeyboardInterrupt:
                print("\nUse 'exit' or 'quit' to disconnect properly")
            except Exception as e:
                print(f"Error: {e}")

    def _print_help(self) -> None:
        """Print available CLI commands."""
        print("\nAvailable commands:")
        print("  help          - Show this help message")
        print("  register      - Register a new user")
        print("  login         - Login with existing user")
        print("  create_room   - Create a new chat room")
        print("  join          - Join a chat room")
        print("  leave         - Leave current room")
        print("  send          - Send a message to current room")
        print("  history       - View message history for current room")
        print("  rooms         - List all available rooms")
        print("  users         - List users in current room")
        print("  exit/quit     - Disconnect and exit\n")

    async def _handle_register(self) -> None:
        """Handle user registration input."""
        username = input("Username: ").strip()
        password = input("Password: ").strip()
        await self.register(username, password)

    async def _handle_login(self) -> None:
        """Handle user login input."""
        username = input("Username: ").strip()
        password = input("Password: ").strip()
        await self.login(username, password)

    async def _handle_create_room(self) -> None:
        """Handle room creation input."""
        if not self.token:
            print("Please login first")
            return
        room_name = input("Room name: ").strip()
        await self.create_room(room_name)

    async def _handle_join_room(self) -> None:
        """Handle room joining input."""
        if not self.token:
            print("Please login first")
            return
        room_name = input("Room name: ").strip()
        await self.join_room(room_name)

    async def _handle_leave_room(self) -> None:
        """Handle room leaving."""
        if not self.current_room:
            print("Not currently in any room")
            return
        await self.leave_room(self.current_room)

    async def _handle_send_message(self) -> None:
        """Handle message sending."""
        if not self.token:
            print("Please login first")
            return
        if not self.current_room:
            print("Please join a room first")
            return
        message = input("Message: ").strip()
        await self.send_message(self.current_room, message)

    async def _handle_get_history(self) -> None:
        """Handle history retrieval."""
        if not self.token:
            print("Please login first")
            return
        if not self.current_room:
            print("Please join a room first")
            return
        limit = input("Limit [100]: ").strip() or "100"
        try:
            await self.get_history(self.current_room, int(limit))
        except ValueError:
            print("Invalid limit value")

    async def _handle_list_users(self) -> None:
        """Handle user listing."""
        if not self.token:
            print("Please login first")
            return
        if not self.current_room:
            print("Please join a room first")
            return
        await self.list_users(self.current_room)


if __name__ == "__main__":
    client = ChatClient()
    client.start_cli()