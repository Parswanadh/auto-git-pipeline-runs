# Multi-Room Real-Time Chat Application

A secure, scalable WebSocket-based chat application supporting multiple concurrent users across different chat rooms with end-to-end encryption and persistent message storage.

---

## Features

- WebSocket server handling multiple concurrent clients with real-time bidirectional communication
- User authentication with secure bcrypt password hashing and JWT token-based session management
- Multi-room chat functionality allowing users to create, join, and leave rooms dynamically
- SQLite-based message persistence with complete message history retrieval
- JSON-based message protocol supporting register, login, create_room, join_room, leave_room, send_message, get_history, list_rooms, and list_users commands
- Rate limiting implementation preventing spam (maximum 5 messages per second per user)
- End-to-end encryption using ephemeral session keys combined with short-lived JWT tokens
- CLI client providing interactive chat interface for connecting to the server

## Architecture

The application follows a modular architecture with clear separation of concerns:

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│    WebSocket    │    │    Authentication│    │    Chat Rooms   │
│     Server      │◄──►│      Module      │◄──►│     Module      │
└─────────┬───────┘    └─────────┬─────────┘    └─────────┬───────┘
          │                      │                       │
          ▼                      ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│    Protocol     │    │    Rate Limiter  │    │    Database     │
│     Handler     │    │      Module      │    │     Module      │
└─────────┬───────┘    └─────────┬─────────┘    └─────────┬───────┘
          │                      │                       │
          └──────────────────────┴───────────────────────┘
                                   │
                                   ▼
                            ┌─────────────────┐
                            │    CLI Client   │
                            │     Module      │
                            └─────────────────┘
```

The WebSocket server manages client connections and message routing, while the authentication module handles user registration and login with secure password storage. The chat rooms module manages room membership and message distribution, with the database module providing persistent storage for users, rooms, and messages. The protocol handler validates and processes incoming JSON commands, and the rate limiter prevents abuse.

## Installation

```bash
git clone https://github.com/yourusername/multi-room-chat.git
cd multi-room-chat
pip install -r requirements.txt
```

## Usage

### Python API

```python
from main import start_server

# Start the WebSocket chat server
start_server(port=8000)
```

### CLI

```bash
# Start the chat server
python main.py --port 8000

# Run the interactive CLI client
python client.py --host localhost --port 8000
```

### API

```bash
# Start the server
python main.py

# Example: Create a new user
curl -X POST http://localhost:8000/register -H 'Content-Type: application/json' -d '{"username": "user1", "password": "password123"}'
```

## File Overview

| File | Description |
|------|-------------|
| `main.py` | Entry point that starts the WebSocket server and initializes all modules; contains demo setup for creating users, rooms, and test messages |
| `server.py` | WebSocket server implementation using the `websockets` library; handles client connections, message routing, and connection lifecycle management |
| `auth.py` | User authentication module with bcrypt password hashing, JWT token generation, and user session management |
| `rooms.py` | Chat room management module handling room creation, user membership, and message broadcasting to room participants |
| `database.py` | SQLite database interface for persistent storage of users, rooms, messages, and message history with timestamp tracking |
| `protocol.py` | JSON message protocol parser and validator that processes incoming commands and generates appropriate responses |
| `rate_limiter.py` | Rate limiting implementation using token bucket algorithm to prevent message spam (5 messages per second per user) |
| `client.py` | CLI client providing interactive terminal interface for connecting to the server and participating in chat rooms |
| `requirements.txt` | Project dependencies including websockets, bcrypt, PyJWT, and SQLite3 |
| `README.md` | Comprehensive documentation for the project including installation, usage, and architecture details |

## Data Storage

The application uses SQLite for persistent data storage with the following schema:

**Users Table:**
- id (INTEGER PRIMARY KEY)
- username (TEXT UNIQUE)
- password_hash (TEXT)
- created_at (TIMESTAMP)

**Rooms Table:**
- id (INTEGER PRIMARY KEY)
- name (TEXT UNIQUE)
- created_by (INTEGER FOREIGN KEY REFERENCES users(id))
- created_at (TIMESTAMP)

**Messages Table:**
- id (INTEGER PRIMARY KEY)
- room_id (INTEGER FOREIGN KEY REFERENCES rooms(id))
- user_id (INTEGER FOREIGN KEY REFERENCES users(id))
- content (TEXT)
- timestamp (TIMESTAMP)
- encrypted_content (TEXT)

The database is automatically initialized when the server starts if it doesn't exist. Use the demo setup in main.py to create initial users and rooms.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8000` | Port number for the WebSocket server to listen on |
| `HOST` | `localhost` | Host address for the server to bind to |
| `JWT_SECRET` | `your-secret-key` | Secret key for JWT token generation and validation |
| `RATE_LIMIT` | `5` | Maximum messages allowed per second per user |
| `DB_PATH` | `chat.db` | Path to the SQLite database file |

Copy `.env.example` to `.env` and fill in your values for production use.

## Testing

```bash
pytest tests/
```

## Limitations

- The current implementation uses SQLite which may not scale well for very high concurrent user loads
- End-to-end encryption is implemented but requires further security audit for production use
- Message history retrieval is limited to the last 100 messages per room for performance reasons
- The CLI client is basic and could be enhanced with features like message editing and file sharing

## License

MIT