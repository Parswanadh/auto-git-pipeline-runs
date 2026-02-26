import asyncio
import json
import sys
import logging
from typing import List, Dict, Any, Optional, Set
from datetime import datetime

# Import all required modules - using absolute imports
# REMOVED ('PORT' not in any project file): from server import ChatServer, HOST, PORT
from auth import AuthManager
from rooms import RoomManager
from database import Database
from rate_limiter import RateLimiter
from protocol import MessageProtocol

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Application:
    def __init__(self):
        """Initialize all core components with proper dependency injection"""
        # Initialize database first as other components depend on it
        self.db = Database()
        
        # Initialize authentication manager with database
        self.auth_manager = AuthManager(self.db)
        
        # Initialize room manager with database
        self.room_manager = RoomManager(self.db)
        
        # Initialize rate limiter for API protection
        self.rate_limiter = RateLimiter()
        
        # Initialize message protocol for serialization/deserialization
        self.protocol = MessageProtocol()
        
        # Initialize chat server with all dependencies
        self.server = ChatServer(
            host=HOST,
            port=PORT,
            auth_manager=self.auth_manager,
            room_manager=self.room_manager,
            database=self.db,
            rate_limiter=self.rate_limiter,
            protocol=self.protocol
        )
        
        # Track application state
        self.is_running = False
        self.start_time = None
        
        logger.info("Application initialized with all components")

    async def start_server(self):
        """Start the WebSocket server with proper error handling"""
        try:
            logger.info(f"Starting WebSocket chat server on ws://{HOST}:{PORT}")
            
            # Start the server
            await self.server.start()
            self.is_running = True
            self.start_time = datetime.now()
            
            logger.info(f"Server successfully started on ws://{HOST}:{PORT}")
            logger.info(f"Server start time: {self.start_time}")
            
            # Keep the server running
            while self.is_running:
                await asyncio.sleep(1)
                
        except KeyboardInterrupt:
            logger.info("Received shutdown signal (KeyboardInterrupt)")
            await self.shutdown()
        except Exception as e:
            logger.error(f"Failed to start server: {e}", exc_info=True)
            await self.shutdown()
            raise

    def create_demo_data(self):
        """Create comprehensive demo users, rooms, and messages for testing"""
        logger.info("Starting demo data creation...")
        
        # Define demo users with different roles/permissions
        demo_users = [
            ("demo_user1", "password123", "Admin"),
            ("demo_user2", "password123", "User"),
            ("demo_user3", "password123", "User"),
            ("demo_moderator", "moderator123", "Moderator")
        ]
        
        # Create demo users
        created_users = []
        for username, password, role in demo_users:
            try:
                success = self.auth_manager.register(username, password)
                if success:
                    created_users.append(username)
                    logger.info(f"Created demo user: {username} (role: {role})")
                else:
                    logger.warning(f"User {username} already exists or registration failed")
            except Exception as e:
                logger.error(f"Failed to create user {username}: {e}")
        
        # Define demo rooms
        demo_rooms = [
            ("general", "General discussion for everyone", True),  # public
            ("random", "Random chat and off-topic discussions", True),
            ("private_group", "Private group for registered users", False),  # private
            ("support", "Technical support channel", True)
        ]
        
        # Create demo rooms
        created_rooms = []
        admin_user = demo_users[0][0] if demo_users else "demo_user1"
        
        for room_name, description, is_public in demo_rooms:
            try:
                room = self.room_manager.create_room(
                    name=room_name,
                    creator=admin_user,
                    description=description,
                    is_public=is_public
                )
                if room:
                    created_rooms.append(room_name)
                    logger.info(f"Created demo room: {room_name} (public: {is_public})")
                    
                    # Add creator to the room automatically
                    self.room_manager.join_room(room_name, admin_user)
            except Exception as e:
                logger.error(f"Failed to create room {room_name}: {e}")
        
        # Add users to rooms with different membership patterns
        room_assignments = [
            ("general", [demo_users[0][0], demo_users[1][0], demo_users[2][0]]),
            ("random", [demo_users[0][0], demo_users[1][0], demo_users[3][0]]),
            ("private_group", [demo_users[0][0], demo_users[3][0]]),
            ("support", [demo_users[0][0], demo_users[1][0]])
        ]
        
        for room_name, users in room_assignments:
            for username, _ in demo_users:
                if username in users:
                    try:
                        success = self.room_manager.join_room(room_name, username)
                        if success:
                            logger.debug(f"Added user {username} to room {room_name}")
                    except Exception as e:
                        logger.warning(f"Failed to add user {username} to room {room_name}: {e}")
        
        # Create diverse message history with different timestamps
        base_time = datetime.now()
        demo_messages = [
            # General room messages
            ("general", demo_users[0][0], "Welcome to the general chat room!", 0),
            ("general", demo_users[1][0], "Hello everyone! Glad to be here.", 2),
            ("general", demo_users[0][0], "Feel free to discuss any topics here.", 5),
            ("general", demo_users[2][0], "What's the weather like today?", 10),
            ("general", demo_users[1][0], "It's sunny here!", 12),
            
            # Random room messages
            ("random", demo_users[0][0], "Random thoughts thread...", 1),
            ("random", demo_users[3][0], "Anyone up for gaming tonight?", 8),
            ("random", demo_users[1][0], "I'm in! What game?", 9),
            
            # Support room messages
            ("support", demo_users[1][0], "Having trouble with login", 3),
            ("support", demo_users[3][0], "I can help with that. Have you tried resetting password?", 6),
            ("support", demo_users[1][0], "Yes, but didn't receive email", 7),
            ("support", demo_users[0][0], "Support team will look into this shortly.", 15)
        ]
        
        # Store messages with proper timestamps
        stored_messages = 0
        for room, sender, content, minutes_offset in demo_messages:
            try:
                # Create timestamp with offset from base time
                msg_time = base_time.replace(minute=base_time.minute + minutes_offset)
                if msg_time.minute >= 60:
                    msg_time = msg_time.replace(hour=msg_time.hour + 1, minute=msg_time.minute % 60)
                
                success = self.db.store_message(
                    sender=sender,
                    room=room,
                    content=content,
                    timestamp=msg_time
                )
                if success:
                    stored_messages += 1
                    logger.debug(f"Stored message in {room} from {sender}: {content[:30]}...")
            except Exception as e:
                logger.error(f"Failed to store message from {sender} in {room}: {e}")
        
        # Display summary of created data
        logger.info("=" * 50)
        logger.info("DEMO DATA CREATION SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Created {len(created_users)} users: {', '.join(created_users)}")
        logger.info(f"Created {len(created_rooms)} rooms: {', '.join(created_rooms)}")
        logger.info(f"Stored {stored_messages} messages across rooms")
        
        # Display message history for each room
        for room_name in created_rooms:
            try:
                history = self.db.get_message_history(room_name, limit=10)
                logger.info(f"\nMessage History for '{room_name}' ({len(history)} messages):")
                for msg in history:
                    timestamp = msg.get('timestamp', 'N/A')
                    sender = msg.get('sender', 'Unknown')
                    content = msg.get('content', '')
                    logger.info(f"  {timestamp} - {sender}: {content[:50]}{'...' if len(content) > 50 else ''}")
            except Exception as e:
                logger.error(f"Failed to retrieve history for room {room_name}: {e}")
        
        logger.info("=" * 50)
        logger.info("Demo data creation complete!")
        logger.info("You can now connect to the server with these credentials:")
        logger.info("  Users: " + ", ".join([u[0] for u in demo_users]))
        logger.info("  Default password: password123 (except moderator: moderator123)")
        logger.info("=" * 50)
        
        return {
            "users": created_users,
            "rooms": created_rooms,
            "messages": stored_messages
        }

    async def shutdown(self):
        """Gracefully shutdown the application and all components"""
        logger.info("Initiating application shutdown...")
        
        try:
            # Stop the server if it's running
            if hasattr(self, 'server') and self.server:
                await self.server.stop()
                logger.info("Server stopped")
            
            # Close database connections
            if hasattr(self, 'db') and self.db:
                self.db.close()
                logger.info("Database connections closed")
            
            self.is_running = False
            
            # Calculate uptime
            if self.start_time:
                uptime = datetime.now() - self.start_time
                logger.info(f"Server uptime: {uptime}")
            
            logger.info("Application shutdown complete")
            
        except Exception as e:
            logger.error(f"Error during shutdown: {e}", exc_info=True)

    def run(self):
        """Main application entry point with comprehensive error handling"""
        logger.info("Starting Chat Application...")
        
        try:
            # Create demo data first
            demo_stats = self.create_demo_data()
            
            # Validate that demo data was created successfully
            if not demo_stats["users"] or not demo_stats["rooms"]:
                logger.warning("Demo data creation incomplete - some users or rooms may be missing")
            
            # Start the server (this will block until shutdown)
            logger.info("Starting server...")
            asyncio.run(self.start_server())
            
        except KeyboardInterrupt:
            logger.info("Application interrupted by user")
        except ImportError as e:
            logger.error(f"Import error - missing dependency: {e}")
            logger.error("Please ensure all required modules are installed and in the Python path")
            sys.exit(1)
        except Exception as e:
            logger.error(f"Unexpected error in application: {e}", exc_info=True)
            sys.exit(1)
        finally:
            logger.info("Application terminated")


if __name__ == "__main__":
    # Validate Python version
    if sys.version_info < (3, 7):
        logger.error("Python 3.7 or higher is required")
        sys.exit(1)
    
    # Create and run application
    try:
        app = Application()
        app.run()
    except Exception as e:
        logger.error(f"Failed to start application: {e}", exc_info=True)
        sys.exit(1)