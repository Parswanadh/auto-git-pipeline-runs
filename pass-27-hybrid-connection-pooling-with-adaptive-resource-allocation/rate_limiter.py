# rate_limiter.py
import time
from collections import defaultdict, deque
from typing import Dict, Deque

DEFAULT_MAX_MESSAGES: int = 5
DEFAULT_TIME_WINDOW: int = 1  # in seconds

class RateLimiter:
    """
    Rate limiter to prevent spamming by limiting messages per user per time window.
    Uses a sliding window algorithm with deque for efficient tracking.
    """
    def __init__(self, max_messages: int = DEFAULT_MAX_MESSAGES, time_window: int = DEFAULT_TIME_WINDOW) -> None:
        """
        Initialize the rate limiter with configurable limits.

        Args:
            max_messages: Maximum messages allowed per user in the time window
            time_window: Time window in seconds for the rate limit
        """
        self.max_messages = max_messages
        self.time_window = time_window
        self.user_timestamps: Dict[str, Deque[float]] = defaultdict(deque)

    def allow_message(self, username: str) -> bool:
        """
        Check if a user is allowed to send a message based on rate limits.

        Args:
            username: The username of the user attempting to send a message

        Returns:
            bool: True if message is allowed, False if rate limit exceeded
        """
        current_time = time.time()
        timestamps = self.user_timestamps[username]

        # Remove timestamps outside the current time window
        while timestamps and timestamps[0] < current_time - self.time_window:
            timestamps.popleft()

        # Check if user has reached message limit
        if len(timestamps) >= self.max_messages:
            return False

        # Add current timestamp and allow message
        timestamps.append(current_time)
        return True

    def reset_user(self, username: str) -> None:
        """
        Reset the rate limit counter for a specific user.

        Args:
            username: The username to reset
        """
        if username in self.user_timestamps:
            del self.user_timestamps[username]

    def get_user_count(self, username: str) -> int:
        """
        Get the current message count for a user within the time window.

        Args:
            username: The username to check

        Returns:
            int: Number of messages sent in the current time window
        """
        current_time = time.time()
        timestamps = self.user_timestamps[username]

        # Remove timestamps outside the current time window
        while timestamps and timestamps[0] < current_time - self.time_window:
            timestamps.popleft()

        return len(timestamps)

    def get_all_users(self) -> Dict[str, int]:
        """
        Get message counts for all users.

        Returns:
            Dict[str, int]: Dictionary mapping usernames to their current message counts
        """
        current_time = time.time()
        user_counts = {}

        for username, timestamps in self.user_timestamps.items():
            # Clean up old timestamps
            while timestamps and timestamps[0] < current_time - self.time_window:
                timestamps.popleft()
            user_counts[username] = len(timestamps)

        return user_counts

    def cleanup(self) -> None:
        """
        Cleanup expired timestamps for all users to prevent memory leaks.
        """
        current_time = time.time()
        for username in list(self.user_timestamps.keys()):
            timestamps = self.user_timestamps[username]
            while timestamps and timestamps[0] < current_time - self.time_window:
                timestamps.popleft()
            if not timestamps:
                del self.user_timestamps[username]