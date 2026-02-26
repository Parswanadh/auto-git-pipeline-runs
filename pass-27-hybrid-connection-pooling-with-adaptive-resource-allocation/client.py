import asyncio
import websockets
import json
import sys
import threading
from typing import Optional, Dict, Any, List

# Importing from other project files
from protocol import MessageProtocol

DEFAULT_HOST: str = 'localhost'
DEFAULT_PORT: int = 8765

class ChatClient:
    """
    A CLI client that connects to the chat server and provides an interactive chat interface.
    """

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        """
        Initializes the ChatClient with the server host and port.

        Args:
            host (str): The hostname or IP address of the WebSocket server.
            port (int): The port number of the WebSocket server.
        """
        self.host = host
        self.port = port
        self.uri = f"ws://{host}:{port}"
        self.websocket: Optional[websockets.WebSocketClientProtocol] = None
        self.protocol = MessageProtocol()
        self.username: Optional[str] = None
        self.current_room: Optional[str] = None
        self.running_receiver = False

    async def _connect_websocket(self) -> None:
        """
        Establishes a WebSocket connection to the server.
        """
        try:
            self.websocket = await websockets.connect(self.uri)
            print(f"Connected to WebSocket server at {self.uri}")
            self.running_receiver = True
            asyncio.create_task(self._receive_messages())
        except ConnectionRefusedError:
            print(f"Error: Connection refused. Is the server running at {self.uri}?")
            sys.exit(1)
        except Exception as e:
            print(f"Error connecting to server: {e}")
            sys.exit(1)

    async def connect(self) -> None:
        """
        Connects the client to the WebSocket server.
        """
        await self._connect_websocket()

    async def disconnect(self) -> None:
        """
        Disconnects the client from the WebSocket server.
        """
        if self.websocket:
            self.running_receiver = False
            await self.websocket.close()
            print("Disconnected from server.")
        self.websocket = None

    async def _send_command(self, command: str, data: Dict[str, Any]) -> None:
        """
        Sends a command to the server following the defined protocol.

        Args:
            command (str): The command to send (e.g., 'login', 'send_message').
            data (Dict[str, Any]): A dictionary containing the command-specific data.
        """
        if not self.websocket:
            print("Not connected to the server.")
            return

        message = self.protocol.create_response(True, data, error=None, command=command)
        try:
            await self.websocket.send(message)
        except websockets.exceptions.ConnectionClosedOK:
            print("Connection closed by server. Please reconnect.")
            self.websocket = None
        except Exception as e:
            print(f"Error sending message: {e}")

    async def _receive_messages(self) -> None:
        """
        Continuously receives and prints messages from the server.
        """
        while self.running_receiver and self.websocket:
            try:
                response_str = await self.websocket.recv()
                response = json.loads(response_str)

                if response.get('success'):
                    if response.get('command') == 'message':
                        sender = response.get('data', {}).get('sender', 'Unknown')
                        room = response.get('data', {}).get('room', 'Unknown')
                        content = response.get('data', {}).get('content', '')
                        timestamp = response.get('data', {}).get('timestamp', '')
                        if self.current_room and room == self.current_room:
                            print(f"\n[{timestamp}] {sender} in {room}: {content}")
                        else:
                            print(f"\n[{timestamp}] {sender} in {room}: {content} (New message in another room)")
                    elif response.get('command') == 'history':
                        print("\n--- Chat History ---")
                        for msg in response.get('data', {}).get('messages', []):
                            print(f"[{msg['timestamp']}] {msg['sender']}: {msg['content']}")
                        print("--------------------")
                    elif response.get('command') == 'list_rooms':
                        print("\n--- Available Rooms ---")
                        for room_name in response.get('data', {}).get('rooms', []):
                            print(f"- {room_name}")
                        print("-----------------------")
                    elif response.get('command') == 'list_users':
                        room_name = response.get('data', {}).get('room_name', 'Unknown')
                        users = response.get('data', {}).get('users', [])
                        print(f"\n--- Users in Room '{room_name}' ---")
                        for user in users:
                            print(f"- {user}")
                        print("------------------------------")
                    else:
                        print(f"\nServer: {response.get('message', json.dumps(response))}")
                else:
                    print(f"\nError from server: {response.get('error', json.dumps(response))}")
            except websockets.exceptions.ConnectionClosedOK:
                print("Server closed the connection gracefully.")
                self.running_receiver = False
                break
            except websockets.exceptions.ConnectionClosedError as e:
                print(f"Server closed the connection unexpectedly: {e}")
                self.running_receiver = False
                break
            except json.JSONDecodeError:
                print(f"Received malformed JSON: {response_str}")
            except TypeError:
                print(f"Received unexpected type: {response_str}")
            except Exception as e:
                print(f"An unexpected error occurred while receiving messages: {e}")
                self.running_receiver = False
                break

    async def register(self, username: str, password: str) -> None:
        """
        Sends a registration request to the server.

        Args:
            username (str): The username to register.
            password (str): The password for the new user.
        """
        await self._send_command('register', {'username': username, 'password': password})

    async def login(self, username: str, password: str) -> None:
        """
        Sends a login request to the server. If successful, sets the client's username.

        Args:
            username (str): The username to log in with.
            password (str): The password for the user.
        """
        await self._send_command('login', {'username': username, 'password': password})
        # The server response will indicate success/failure and set the username if successful
        # For this client, we assume success if no error is received.
        # A more robust client would wait for a specific success response for login.
        self.username = username

    async def create_room(self, room_name: str) -> None:
        """
        Sends a request to create a new chat room.

        Args:
            room_name (str): The name of the room to create.
        """
        if not self.username:
            print("Please login first to create a room.")
            return
        await self._send_command('create_room', {'room_name': room_name})

    async def join_room(self, room_name: str) -> None:
        """
        Sends a request to join a specific chat room.

        Args:
            room_name (str): The name of the room to join.
        """
        if not self.username:
            print("Please login first to join a room.")
            return
        await self._send_command('join_room', {'room_name': room_name})
        self.current_room = room_name

    async def leave_room(self, room_name: str) -> None:
        """
        Sends a request to leave a specific chat room.

        Args:
            room_name (str): The name of the room to leave.
        """
        if not self.username:
            print("Please login first to leave a room.")
            return
        await self._send_command('leave_room', {'room_name': room_name})
        if self.current_room == room_name:
            self.current_room = None

    async def send_message(self, content: str) -> None:
        """
        Sends a chat message to the currently joined room.

        Args:
            content (str): The message content to send.
        """
        if not self.username:
            print("Please login first to send messages.")
            return
        if not self.current_room:
            print("Please join a room first to send messages.")
            return
        await self._send_command('send_message', {'room_name': self.current_room, 'content': content})

    async def get_history(self, room_name: str) -> None:
        """
        Requests chat history for a specific room.

        Args:
            room_name (str): The name of the room to get history for.
        """
        if not self.username:
            print("Please login first to get chat history.")
            return
        await self._send_command('get_history', {'room_name': room_name})

    async def list_rooms(self) -> None:
        """
        Requests a list of all available chat rooms.
        """
        if not self.username:
            print("Please login first to list rooms.")
            return
        await self._send_command('list_rooms', {})

    async def list_users(self) -> None:
        """
        Requests a list of users in the current room.
        """
        if not self.username:
            print("Please login first to list users.")
            return
        if not self.current_room:
            print("Please join a room first to list users in it.")
            return
        await self._send_command('list_users', {'room_name': self.current_room})

    async def _handle_input(self) -> None:
        """
        Handles user input from the command line and dispatches commands.
        """
        print("Available commands:")
        print("  /register <username> <password>")
        print("  /login <username> <password>")
        print("  /create_room <room_name>")
        print("  /join_room <room_name>")
        print("  /leave_room <room_name>")
        print("  /history <room_name>")
        print("  /list_rooms")
        print("  /list_users")
        print("  /quit")
        print("  <message> (to send message to current room)")

        while True:
            try:
                if self.username and self.current_room:
                    prompt = f"[{self.username}/{self.current_room}] > "
                elif self.username:
                    prompt = f"[{self.username}] > "
                else:
                    prompt = "> "
                
                # Use asyncio.to_thread for blocking input operations
                line = await asyncio.to_thread(input, prompt)
                
                if not line.strip():
                    continue

                parts = line.split(' ', 2)
                command = parts[0].strip()

                if command == '/quit':
                    break
                elif command == '/register':
                    if len(parts) == 3:
                        await self.register(parts[1], parts[2])
                    else:
                        print("Usage: /register <username> <password>")
                elif command == '/login':
                    if len(parts) == 3:
                        await self.login(parts[1], parts[2])
                    else:
                        print("Usage: /login <username> <password>")
                elif command == '/create_room':
                    if len(parts) == 2:
                        await self.create_room(parts[1])
                    else:
                        print("Usage: /create_room <room_name>")
                elif command == '/join_room':
                    if len(parts) == 2:
                        await self.join_room(parts[1])
                    else:
                        print("Usage: /join_room <room_name>")
                elif command == '/leave_room':
                    if len(parts) == 2:
                        await self.leave_room(parts[1])
                    else:
                        print("Usage: /leave_room <room_name>")
                elif command == '/history':
                    if len(parts) == 2:
                        await self.get_history(parts[1])
                    else:
                        print("Usage: /history <room_name>")
                elif command == '/list_rooms':
                    await self.list_rooms()
                elif command == '/list_users':
                    await self.list_users()
                elif command.startswith('/'):
                    print(f"Unknown command: {command}")
                else:
                    # Assume it's a chat message
                    await self.send_message(line)
            except EOFError:  # Handle Ctrl+D
                print("\nExiting chat client.")
                break
            except Exception as e:
                print(f"An error occurred during input handling: {e}")

    async def start_interactive_session(self) -> None:
        """
        Starts the interactive CLI session for the client.
        """
        await self.connect()
        if self.websocket:
            await self._handle_input()
        await self.disconnect()


async def run_client(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """
    Entry point for running the chat client.

    Args:
        host (str): The hostname or IP address of the WebSocket server.
        port (int): The port number of the WebSocket server.
    """
    client = ChatClient(host, port)
    await client.start_interactive_session()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Multi-room chat client.")
    parser.add_argument('--host', type=str, default=DEFAULT_HOST,
                        help=f"Server host (default: {DEFAULT_HOST})")
    parser.add_argument('--port', type=int, default=DEFAULT_PORT,
                        help=f"Server port (default: {DEFAULT_PORT})")
    args = parser.parse_args()

    try:
        asyncio.run(run_client(args.host, args.port))
    except KeyboardInterrupt:
        print("\nClient interrupted. Shutting down.")
    except Exception as e:
        print(f"An unhandled error occurred: {e}")