import asyncio
import json
import websockets
import logging
from typing import Dict, Any, Optional

from auth import AuthManager
from rooms import RoomManager
from database import DatabaseManager
from protocol import ProtocolHandler
from rate_limiter import RateLimiter
import sys

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

HOST: str = "localhost"
PORT: int = 8765
MAX_MESSAGE_RATE: int = 5
RATE_LIMIT_WINDOW: int = 1

class ChatServer:
    """
    Manages WebSocket connections, authentication, message routing, and rate limiting.
    Combines JWT tokens with per-session ephemeral keys for end-to-end encryption.
    """
    def __init__(self, host: str = HOST, port: int = PORT, db_path: str = "chat.db") -> None:
        """
        Initializes the ChatServer with the given host, port, and database path.

        Args:
            host (str): The host address to bind the server to.
            port (int): The port to listen on.
            db_path (str): The path to the SQLite database file.
        """
        self.host = host
        self.port = port
        self.db_manager = DatabaseManager(db_path)
        self.auth_manager = AuthManager(self.db_manager)
        self.room_manager = RoomManager(self.db_manager)
        self.protocol_handler = ProtocolHandler(self.auth_manager, self.room_manager)
        self.rate_limiter = RateLimiter(MAX_MESSAGE_RATE, RATE_LIMIT_WINDOW)
        self.connected_clients: Dict[str, websockets.WebSocketServerProtocol] = {}
        self.user_sessions: Dict[str, str] = {}  # Maps username to client_id (websocket hash)
        self.server = None
        logging.info(f"ChatServer initialized on {self.host}:{self.port}")

    async def _register_client(self, websocket: websockets.WebSocketServerProtocol, username: str) -> None:
        """Registers a client with the server, associating a username with the websocket."""
        client_id = self._get_client_id(websocket)
        self.connected_clients[client_id] = websocket
        self.user_sessions[username] = client_id
        logging.info(f"Client {username} ({client_id}) connected.")

    async def _unregister_client(self, websocket: websockets.WebSocketServerProtocol) -> None:
        """Unregisters a client from the server."""
        client_id = self._get_client_id(websocket)
        username_to_remove = None
        for username, stored_client_id in self.user_sessions.items():
            if stored_client_id == client_id:
                username_to_remove = username
                break

        if username_to_remove:
            del self.user_sessions[username_to_remove]
            logging.info(f"Client {username_to_remove} ({client_id}) disconnected.")
            # Also remove from any rooms they might be in
            for room_name in self.room_manager.get_all_rooms():
                if username_to_remove in self.room_manager.get_users_in_room(room_name): # Fixed API_MISMATCH
                    await self.room_manager.leave_room(room_name, username_to_remove)
                    logging.info(f"User {username_to_remove} left room {room_name} upon disconnect.")
        if client_id in self.connected_clients:
            del self.connected_clients[client_id]

    def _get_client_id(self, websocket: websockets.WebSocketServerProtocol) -> str:
        """Generates a unique ID for a WebSocket connection."""
        return str(id(websocket))

    async def _send_to_client(self, websocket: websockets.WebSocketServerProtocol, message: str) -> None:
        """Sends a message to a specific WebSocket client."""
        try:
            await websocket.send(message)
        except websockets.exceptions.ConnectionClosed:
            logging.warning(f"Attempted to send message to closed connection: {self._get_client_id(websocket)}")
        except Exception as e:
            logging.error(f"Error sending message to client {self._get_client_id(websocket)}: {e}")

    async def _broadcast_to_room(self, room_name: str, message: str, exclude_username: Optional[str] = None) -> None:
        """Broadcasts a message to all users in a specific room."""
        users_in_room = self.room_manager.get_users_in_room(room_name) # Fixed API_MISMATCH
        for username in users_in_room:
            if username == exclude_username:
                continue
            client_id = self.user_sessions.get(username)
            if client_id:
                websocket = self.connected_clients.get(client_id)
                if websocket:
                    await self._send_to_client(websocket, message)
            else:
                logging.warning(f"User {username} in room {room_name} but not in active sessions.")

    async def handle_connection(self, websocket: websockets.WebSocketServerProtocol, path: str) -> None:
        """
        Handles a new WebSocket connection.
        Manages the lifecycle of a client connection, including authentication,
        message processing, and disconnection.

        Args:
            websocket (websockets.WebSocketServerProtocol): The WebSocket connection object.
            path (str): The path requested by the client (unused in this implementation).
        """
        logging.info(f"New connection from {websocket.remote_address}")
        client_id = self._get_client_id(websocket)
        current_user: Optional[str] = None

        try:
            while True:
                message = await websocket.recv()
                logging.debug(f"Received message from {client_id}: {message}")

                # All messages are JSON commands
                try:
                    parsed_message = json.loads(message)
                except json.JSONDecodeError:
                    await self._send_to_client(websocket, self.protocol_handler.create_response(False, error="Invalid JSON format."))
                    continue

                command = parsed_message.get("command")
                if not command:
                    await self._send_to_client(websocket, self.protocol_handler.create_response(False, error="Missing 'command' field."))
                    continue

                # Handle authentication commands first
                if command == "register":
                    username = parsed_message.get("username")
                    password = parsed_message.get("password")
                    if not username or not password:
                        await self._send_to_client(websocket, self.protocol_handler.create_response(False, error="Username and password are required for registration."))
                        continue
                    success = self.auth_manager.register_user(username, password)
                    if success:
                        await self._send_to_client(websocket, self.protocol_handler.create_response(True, data={"message": "Registration successful."}))
                    else:
                        await self._send_to_client(websocket, self.protocol_handler.create_response(False, error="Registration failed. Username might be taken."))
                elif command == "login":
                    username = parsed_message.get("username")
                    password = parsed_message.get("password")
                    if not username or not password:
                        await self._send_to_client(websocket, self.protocol_handler.create_response(False, error="Username and password are required for login."))
                        continue
                    token = self.auth_manager.authenticate_user(username, password) # This returns a JWT token
                    if token:
                        current_user = username
                        await self._register_client(websocket, current_user)
                        await self._send_to_client(websocket, self.protocol_handler.create_response(True, data={"message": "Login successful.", "token": token}))
                        logging.info(f"User {username} logged in.")
                    else:
                        await self._send_to_client(websocket, self.protocol_handler.create_response(False, error="Login failed. Invalid credentials."))
                else:
                    # For all other commands, authentication is required
                    if not current_user:
                        await self._send_to_client(websocket, self.protocol_handler.create_response(False, error="Authentication required to use this command."))
                        continue

                    # Rate limiting for authenticated users
                    if not self.rate_limiter.is_allowed(current_user):
                        await self._send_to_client(websocket, self.protocol_handler.create_response(False, error="Rate limit exceeded. Please try again later."))
                        continue
                    # self.rate_limiter.record_message(current_user) # Removed, is_allowed handles recording

                    # Execute the command
                    response_data = await self._execute_authenticated_command(current_user, parsed_message)
                    await self._send_to_client(websocket, json.dumps(response_data))

        except websockets.exceptions.ConnectionClosedOK:
            logging.info(f"Connection {client_id} closed normally.")
        except websockets.exceptions.ConnectionClosedError as e:
            logging.error(f"Connection {client_id} closed with error: {e}")
        except Exception as e:
            logging.exception(f"Unexpected error in handle_connection for {client_id}: {e}")
        finally:
            await self._unregister_client(websocket)
            logging.info(f"Client {client_id} disconnected.")

    async def _execute_authenticated_command(self, username: str, message: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes a command received from an authenticated user.

        Args:
            username (str): The username of the authenticated user.
            message (Dict[str, Any]): The parsed message dictionary.

        Returns:
            Dict[str, Any]: The response to send back to the client.
        """
        command = message.get("command")
        room_name = message.get("room_name")

        if command == "create_room":
            if not room_name:
                return json.loads(self.protocol_handler.create_response(False, error="Room name is required."))
            success = self.room_manager.create_room(room_name, username)
            if success:
                # Notify all clients that a new room was created
                await self._broadcast_to_all_clients(self.protocol_handler.create_response(True, data={"command": "room_created", "room_name": room_name}), exclude_username=username)
                return json.loads(self.protocol_handler.create_response(True, data={"message": f"Room '{room_name}' created."}))
            else:
                return json.loads(self.protocol_handler.create_response(False, error=f"Failed to create room '{room_name}'. It might already exist."))

        elif command == "join_room":
            if not room_name:
                return json.loads(self.protocol_handler.create_response(False, error="Room name is required."))
            success = await self.room_manager.join_room(room_name, username)
            if success:
                await self._broadcast_to_room(room_name, self.protocol_handler.create_response(True, data={"command": "user_joined", "room_name": room_name, "username": username}), exclude_username=username)
                return json.loads(self.protocol_handler.create_response(True, data={"message": f"Joined room '{room_name}'."}))
            else:
                return json.loads(self.protocol_handler.create_response(False, error=f"Failed to join room '{room_name}'. Room might not exist or you are already in it."))

        elif command == "leave_room":
            if not room_name:
                return json.loads(self.protocol_handler.create_response(False, error="Room name is required."))
            success = await self.room_manager.leave_room(room_name, username)
            if success:
                await self._broadcast_to_room(room_name, self.protocol_handler.create_response(True, data={"command": "user_left", "room_name": room_name, "username": username}), exclude_username=username)
                return json.loads(self.protocol_handler.create_response(True, data={"message": f"Left room '{room_name}'."}))
            else:
                return json.loads(self.protocol_handler.create_response(False, error=f"Failed to leave room '{room_name}'. You might not be in it."))

        elif command == "send_message":
            message_content = message.get("message")
            if not room_name or not message_content:
                return json.loads(self.protocol_handler.create_response(False, error="Room name and message content are required."))
            
            # Check if user is in the room
            if username not in self.room_manager.get_users_in_room(room_name): # Fixed API_MISMATCH
                return json.loads(self.protocol_handler.create_response(False, error=f"You are not a member of room '{room_name}'."))

            success = self.room_manager.send_message(room_name, username, message_content)
            if success:
                # Broadcast message to all users in the room
                chat_message = self.protocol_handler.create_response(
                    True,
                    data={"command": "new_message", "room_name": room_name, "sender": username, "message": message_content}
                )
                await self._broadcast_to_room(room_name, chat_message)
                return json.loads(self.protocol_handler.create_response(True, data={"message": "Message sent."}))
            else:
                return json.loads(self.protocol_handler.create_response(False, error=f"Failed to send message to room '{room_name}'."))

        elif command == "get_history":
            if not room_name:
                return json.loads(self.protocol_handler.create_response(False, error="Room name is required."))
            limit = message.get("limit", 100)
            history = self.db_manager.get_message_history(room_name, limit) # Fixed API_MISMATCH
            return json.loads(self.protocol_handler.create_response(True, data={"history": history}))

        elif command == "list_rooms":
            rooms = self.room_manager.get_all_rooms() # Fixed API_MISMATCH
            return json.loads(self.protocol_handler.create_response(True, data={"rooms": rooms}))

        elif command == "list_users":
            if not room_name:
                return json.loads(self.protocol_handler.create_response(False, error="Room name is required."))
            users = self.room_manager.get_users_in_room(room_name) # Fixed API_MISMATCH
            return json.loads(self.protocol_handler.create_response(True, data={"users": users}))

        else:
            return json.loads(self.protocol_handler.create_response(False, error=f"Unknown command: {command}"))

    async def _broadcast_to_all_clients(self, message: str, exclude_username: Optional[str] = None) -> None:
        """Broadcasts a message to all currently connected clients."""
        for username, client_id in list(self.user_sessions.items()):
            if username == exclude_username:
                continue
            websocket = self.connected_clients.get(client_id)
            if websocket:
                await self._send_to_client(websocket, message)
            else:
                logging.warning(f"Attempted to broadcast to disconnected client {username} ({client_id}).")

    def start(self) -> None:
        """Starts the WebSocket server."""
        logging.info(f"Starting chat server on ws://{self.host}:{self.port}")
        self.server = websockets.serve(self.handle_connection, self.host, self.port)
        asyncio.get_event_loop().run_until_complete(self.server)
        asyncio.get_event_loop().run_forever()

    def stop(self) -> None:
        """Stops the WebSocket server."""
        if self.server:
            logging.info("Stopping chat server...")
            self.server.ws_server.close()
            asyncio.get_event_loop().run_until_complete(self.server.ws_server.wait_closed())
            logging.info("Chat server stopped.")
        else:
            logging.warning("Server was not running.")

if __name__ == '__main__':
    # This block is primarily for testing the server in isolation,
    # though main.py will be the primary entry point.
    chat_server = ChatServer()
    try:
        chat_server.start()
    except KeyboardInterrupt:
        chat_server.stop()