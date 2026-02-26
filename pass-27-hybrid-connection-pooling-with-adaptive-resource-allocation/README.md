# Multi-Room Real-Time Chat Application with WebSocket Support

A robust, scalable multi-room chat application built with WebSocket technology that enables real-time communication between users across multiple chat rooms. This application features secure authentication, message persistence, and rate limiting to provide a complete chat experience.

---

## Features

- WebSocket server handling multiple concurrent clients with real-time bidirectional communication
- Secure user authentication with username/password registration and bcrypt password hashing
- Dynamic chat room management allowing users to create, join, and leave rooms
- SQLite-based message persistence with complete message history and timestamps
- JSON-based message protocol supporting commands: register, login, create_room, join_room, leave_room, send_message, get_history, list_rooms, list_users
- Rate limiting implementation preventing spam (max 5 messages per second per user)
- Interactive CLI client for connecting to the server and engaging in chat conversations
- Hybrid connection pooling with adaptive resource allocation for optimal performance

## Architecture

The application follows a modular architecture with separate components for different concerns. The WebSocket server acts as the central hub, managing client connections and routing messages. The authentication module handles user registration and login, while the room management module maintains chat room state and user membership. The database module provides persistent storage for users, rooms, and messages using SQLite. The protocol module parses and validates incoming JSON commands, and the rate limiter prevents message flooding. The CLI client provides a user interface for interacting with the chat system.

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   WebSocket     │    │   Authentication │    │   Room         │
│   Server        │◄──►│   Module         │◄──►│   Management   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Protocol      │    │   Rate          │    │   Database      │
│   Handler       │    │   Limiter       │    │   (SQLite)      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────────────────────────────────┘
```

## Installation

```bash
git clone https://github.com/yourusername/multiroom-chat-websocket.git
cd multiroom-chat-websocket
pip install -r requirements.txt
```

## Usage

### Python API

```python
from main import start_server

# Start the WebSocket chat server
start_server()
```

### CLI

```bash
python main.py
```

### API

```bash
# Start the server
python main.py

# Example client connection
python client.py --username demo --password test
```

## File Overview

| File | Description |
|------|-------------|
| `server.py` | WebSocket server implementation handling client connections, message routing, and room management using the websockets library |
| `auth.py` | User authentication module managing user registration, login, and password hashing with bcrypt |
| `rooms.py` | Room management module handling room creation, user membership, and message broadcasting to specific rooms |
| `database.py` | SQLite database module providing persistent storage for users, rooms, and messages with connection pooling |
| `protocol.py` | Message protocol handler parsing JSON commands and validating message structure before processing |
| `rate_limiter.py` | Rate limiting module preventing spam by enforcing maximum message rates per user |
| `client.py` | CLI client implementation providing interactive chat interface for connecting to the server |
| `main.py` | Application entry point that starts the server and includes demo functionality for testing |
| `requirements.txt` | Python dependencies including websockets, bcrypt, and sqlite3 |
| `README.md` | This documentation file explaining the project structure and usage |

## Models

| Model / Component | Purpose |
|-------------------|---------|
| User | Represents authenticated users with username, hashed password, and session management |
| Room | Represents chat rooms with name, creator, and list of connected users |
| Message | Represents chat messages with content, timestamp, sender, and room association |

## Data Storage

The application uses SQLite for persistent storage with the following schema:

- **users** table: id (INTEGER PRIMARY KEY), username (TEXT UNIQUE), password_hash (TEXT)
- **rooms** table: id (INTEGER PRIMARY KEY), name (TEXT UNIQUE), creator_id (INTEGER)
- **messages** table: id (INTEGER PRIMARY KEY), content (TEXT), timestamp (DATETIME), sender_id (INTEGER), room_id (INTEGER)

The database is initialized automatically when the server starts if it doesn't exist. The `database.py` module provides functions for creating tables, inserting records, and querying data.

## Configuration

No external configuration required. The application uses default settings for port (8000), database location (local SQLite file), and rate limiting parameters.

## Testing

```bash
pytest tests/
```

## Limitations

- Currently limited to single-server deployment without horizontal scaling
- SQLite database may become a bottleneck with very high message volumes
- No support for file attachments or rich media messages
- Basic rate limiting without advanced spam detection algorithms

## License

MIT