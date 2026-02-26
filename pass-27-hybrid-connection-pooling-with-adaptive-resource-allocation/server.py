import asyncio
import json
import logging
import time
from datetime import datetime
from typing import Dict, Set, List, Optional, Any

import websockets

from auth import AuthManager
from rooms import RoomManager
from database import Database
from protocol import MessageProtocol
from rate_limiter import RateLimiter

HOST: str = "localhost"
PORT: int = 8765
MAX_CONNECTIONS: int = 1000


class ChatServer:
    """
    A WebSocket-based chat server that supports user authentication,
    room management, message broadcasting, and rate limiting.
    """

    def __init__(
        self,
        host: str = HOST,
        port: int = PORT,
        auth_manager: AuthManager = None,
        room_manager: RoomManager = None,
        database: Database = None,
        rate_limiter: RateLimiter = None,
        protocol: MessageProtocol = None,
    ) -> None:
        self.host = host
        self.port = port
        self.clients: Dict[Any, str] = {}  # Map WebSocket -> username
        self.rooms: Dict[str, Set[Any]] = {}  # Map room name -> set of sockets
        self.auth_manager = auth_manager or AuthManager()
        self.room_manager = room_manager or RoomManager()
        self.database = database or Database()
        self.protocol = protocol or MessageProtocol()
        self.rate_limiter = rate_limiter or RateLimiter(max_messages=5, time_window=1)
        self.running = False
        self.server: Optional[websockets.WebSocketServerProtocol] = None

    async def start(self) -> None:
        """Start the WebSocket server and begin accepting connections."""
        self.running = True
        self.server = await websockets.serve(
            self.handle_client, self.host, self.port, max_size=2**20
        )
        logging.info(f"Chat server started on ws://{self.host}:{self.port}")
        await self.server.wait_closed()

    async def stop(self) -> None:
        """Stop the WebSocket server and clean up resources."""
        self.running = False
        if self.server:
            await self.server.close()
        logging.info("Chat server stopped")

    async def handle_client(
        self, websocket: websockets.WebSocketClientProtocol, path: str
    ) -> None:
        """Handle incoming client connections and messages."""
        try:
            async for message in websocket:
                await self.process_message(websocket, message)
        except websockets.ConnectionClosed as exc:
            logging.info(f"Client disconnected: {websocket.remote_address} ({exc})")
        finally:
            if websocket in self.clients:
                username = self.clients[websocket]
                logging.info(f"Removing client {username}")
                await self.room_manager.leave_all_rooms(username)
                del self.clients[websocket]
                # Remove socket from any room it might still be referenced in
                for room_users in self.rooms.values():
                    room_users.discard(websocket)

    async def process_message(
        self, websocket: websockets.WebSocketClientProtocol, raw_message: str
    ) -> None:
        """Process incoming messages from clients."""
        try:
            message = self.protocol.parse_message(raw_message)
            if not message or "command" not in message:
                response = self.protocol.create_response(
                    False, error="Invalid message format"
                )
                await websocket.send(response)
                return

            command = message["command"]
            data = message.get("data", {})

            if command == "register":
                username = data.get("username")
                password = data.get("password")
                if username and password:
                    success = self.auth_manager.register(username, password)
                    response = self.protocol.create_response(
                        success,
                        None,
                        "Registration failed" if not success else None,
                    )
                else:
                    response = self.protocol.create_response(
                        False, error="Missing username or password"
                    )
                await websocket.send(response)

            elif command == "login":
                username = data.get("username")
                password = data.get("password")
                if username and password:
                    token = self.auth_manager.login(username, password)
                    if token:
                        self.clients[websocket] = username
                        response = self.protocol.create_response(True, {"token": token})
                    else:
                        response = self.protocol.create_response(
                            False, error="Invalid credentials"
                        )
                else:
                    response = self.protocol.create_response(
                        False, error="Missing username or password"
                    )
                await websocket.send(response)

            elif command == "create_room":
                if websocket not in self.clients:
                    response = self.protocol.create_response(
                        False, error="Not authenticated"
                    )
                    await websocket.send(response)
                    return

                username = self.clients[websocket]
                room_name = data.get("room_name")
                if room_name:
                    success = self.room_manager.create_room(room_name, username)
                    response = self.protocol.create_response(
                        success,
                        None,
                        "Room creation failed" if not success else None,
                    )
                else:
                    response = self.protocol.create_response(
                        False, error="Missing room name"
                    )
                await websocket.send(response)

            elif command == "join_room":
                if websocket not in self.clients:
                    response = self.protocol.create_response(
                        False, error="Not authenticated"
                    )
                    await websocket.send(response)
                    return

                username = self.clients[websocket]
                room_name = data.get("room_name")
                if room_name:
                    success = self.room_manager.join_room(room_name, username)
                    response = self.protocol.create_response(
                        success,
                        None,
                        "Failed to join room" if not success else None,
                    )
                else:
                    response = self.protocol.create_response(
                        False, error="Missing room name"
                    )
                await websocket.send(response)

            elif command == "leave_room":
                if websocket not in self.clients:
                    response = self.protocol.create_response(
                        False, error="Not authenticated"
                    )
                    await websocket.send(response)
                    return

                username = self.clients[websocket]
                room_name = data.get("room_name")
                if room_name:
                    success = self.room_manager.leave_room(room_name, username)
                    response = self.protocol.create_response(
                        success,
                        None,
                        "Failed to leave room" if not success else None,
                    )
                else:
                    response = self.protocol.create_response(
                        False, error="Missing room name"
                    )
                await websocket.send(response)

            elif command == "send_message":
                if websocket not in self.clients:
                    response = self.protocol.create_response(
                        False, error="Not authenticated"
                    )
                    await websocket.send(response)
                    return

                username = self.clients[websocket]
                if not self.rate_limiter.allow_message(username):
                    response = self.protocol.create_response(
                        False, error="Rate limit exceeded"
                    )
                    await websocket.send(response)
                    return

                room_name = data.get("room_name")
                content = data.get("content")
                if room_name and content:
                    success = self.room_manager.send_message(
                        room_name, username, content
                    )
                    response = self.protocol.create_response(
                        success,
                        None,
                        "Failed to send message" if not success else None,
                    )
                    if success:
                        message_data = {
                            "command": "message",
                            "data": {
                                "room_name": room_name,
                                "username": username,
                                "content": content,
                                "timestamp": datetime.now().isoformat(),
                            },
                        }
                        # Broadcast to all other participants in the room
                        for client in self.rooms.get(room_name, set()):
                            if client != websocket:
                                await client.send(json.dumps(message_data))
                    await websocket.send(response)
                else:
                    response = self.protocol.create_response(
                        False, error="Missing room name or content"
                    )
                    await websocket.send(response)

            elif command == "get_history":
                room_name = data.get("room_name")
                if room_name:
                    history = self.database.get_message_history(room_name)
                    response = self.protocol.create_response(True, {"history": history})
                else:
                    response = self.protocol.create_response(
                        False, error="Missing room name"
                    )
                await websocket.send(response)

            elif command == "list_rooms":
                rooms = self.room_manager.list_rooms()
                response = self.protocol.create_response(True, {"rooms": rooms})
                await websocket.send(response)

            elif command == "list_users":
                room_name = data.get("room_name")
                if room_name:
                    users = self.room_manager.get_users_in_room(room_name)
                    response = self.protocol.create_response(True, {"users": users})
                else:
                    response = self.protocol.create_response(
                        False, error="Missing room name"
                    )
                await websocket.send(response)

            else:
                response = self.protocol.create_response(
                    False, error="Unknown command"
                )
                await websocket.send(response)

        except json.JSONDecodeError:
            response = self.protocol.create_response(
                False, error="Invalid JSON payload"
            )
            await websocket.send(response)
        except Exception as exc:
            logging.error(f"Unexpected error processing message: {exc}", exc_info=True)
            response = self.protocol.create_response(
                False, error="Internal server error"
            )
            await websocket.send(response)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    server = ChatServer()
    try:
        asyncio.run(server.start())
    except KeyboardInterrupt:
        server.stop()