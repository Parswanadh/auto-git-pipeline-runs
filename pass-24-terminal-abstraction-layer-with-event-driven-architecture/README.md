# Multi-Room Real-Time Chat Application

A WebSocket-based multi-room chat application with user authentication, room management, and message persistence. This project demonstrates real-time communication patterns using Python's websockets library with a clean separation of concerns across modular components.

---

## Features

- WebSocket server handling multiple concurrent clients with real-time messaging
- User authentication with secure bcrypt password hashing and registration/login system
- Multi-room chat functionality where users can create, join, leave, and send messages to specific rooms
- SQLite message persistence with timestamps, sender information, and room association
- JSON-based message protocol supporting register, login, create_room, join_room, leave_room, send_message, get_history, list_rooms, and list_users commands
- Rate limiting to prevent spam (maximum 5 messages per second per user)
- Interactive CLI client for connecting to the server and engaging in chat conversations
- Terminal abstraction layer with event-driven architecture for unified event handling
- Adaptive connection state management for robust client-server interactions

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   WebSocket     │    │   Authentication│    │   Room Manager  │
│   Server        │◄──►│   Module        │◄──►│   Module        │
└────────┬────────┘    └────────┬────────┘    └────────┬────────┘
         │                       │                       │
┌────────▼────────┐    ┌────────▼────────┐    ┌────────▼────────┐
│   Rate Limiter  │    │   Database      │    │   Protocol      │
│   Module        │◄──►│   Module        │◄──►│   Parser        │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │
┌────────▼────────┐
│   CLI Client    │
│   Interface     │
└─────────────────┘
```

The application follows an event-driven architecture where the WebSocket server acts as the central hub, coordinating between authentication, room management, and database persistence. The protocol parser validates incoming JSON commands, while the rate limiter prevents abuse. The CLI client provides an interactive interface for users to engage with the chat system.

## Installation

```bash
git clone https://github.com/your-username/multi-room-chat.git
cd multi-room-chat
pip install -r requirements.txt
```

## Usage

### Python API

```python
from main import start_server

# Start the WebSocket chat server
start_server(host='localhost', port=8000)
```

### CLI

```bash
python main.py --help
python main.py start-server --host localhost --port 8000

# Run the interactive client
python client.py --username demo --server localhost:8000
```

### API

```bash
# Start server
python main.py

# Example WebSocket connection using wscat
wscat -c ws://localhost:8000

# Send JSON command
{"type": "register", "username": "user1", "password": "pass123"}
```

## File Overview

| File | Description |
|------|-------------|
| `server.py` | WebSocket server implementation handling client connections, message routing, and connection lifecycle management |
| `auth.py` | User authentication module with bcrypt password hashing, registration, and login validation |
| `rooms.py` | Room management system for creating rooms, managing user memberships, and broadcasting messages to room participants |
| `database.py` | SQLite database interface for persisting messages, users, and rooms with proper schema management |
| `protocol.py` | JSON message protocol parser and validator for all client-server communication commands |
| `rate_limiter.py` | Rate limiting implementation to prevent spam by tracking message frequency per user |
| `client.py` | Interactive CLI client providing terminal interface for connecting to server and sending/receiving messages |
| `main.py` | Application entry point that initializes the server, creates demo data, and starts the WebSocket server |
| `requirements.txt` | Python package dependencies including websockets, bcrypt, and sqlite3 |
| `README.md` | Project documentation with installation, usage instructions, and architectural overview |

## Data Storage

The application uses SQLite for persistent storage with the following schema:

- **users** table: id (INTEGER PRIMARY KEY), username (TEXT UNIQUE), password_hash (TEXT)
- **rooms** table: id (INTEGER PRIMARY KEY), name (TEXT UNIQUE), created_at (DATETIME)
- **messages** table: id (INTEGER PRIMARY KEY), room_id (INTEGER), sender_id (INTEGER), content (TEXT), timestamp (DATETIME)

On first run, the database is automatically initialized with the required tables. Demo data includes two users (demo1, demo2) and one room (general) with three test messages.

## Configuration

No external configuration required. All settings are hardcoded in the application files. The server runs on localhost:8000 by default.

## Testing

```bash
pytest tests/
```

Run the test suite to verify all components including authentication, room management, message persistence, and rate limiting functionality.

## Limitations

- No support for file attachments or rich media messages
- No message editing or deletion functionality
- No persistent user sessions across server restarts
- Limited to single-server deployment (no clustering or load balancing)
- Basic CLI client without advanced features like message search or filtering

## License

MIT