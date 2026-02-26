# rate_limiter.py
import time
from collections import defaultdict, deque
from typing import Dict, Deque

class RateLimiter:
    """
    A rate limiter that restricts the number of messages a user can send per second.
    Uses a sliding window algorithm to track message timestamps for each user.
    """

    def __init__(self, max_messages: int = 5, time_window: float = 1.0) -> None:
        """
        Initialize the rate limiter with maximum messages and time window.

        Args:
            max_messages: Maximum number of messages allowed per time window.
            time_window: Time window in seconds.
        """
        self.max_messages = max_messages
        self.time_window = time_window
        self.user_timestamps: Dict[str, Deque[float]] = defaultdict(deque)

    def is_allowed(self, username: str) -> bool:
        """
        Check if a user is allowed to send a message based on rate limiting rules.

        Args:
            username: The username of the user attempting to send a message.

        Returns:
            bool: True if the user is allowed to send a message, False otherwise.
        """
        current_time = time.time()
        timestamps = self.user_timestamps[username]

        # Remove timestamps that are outside the time window
        while timestamps and timestamps[0] < current_time - self.time_window:
            timestamps.popleft()

        # Check if the user has exceeded the message limit
        if len(timestamps) >= self.max_messages:
            return False

        # Add the current timestamp and allow the message
        timestamps.append(current_time)
        return True

    def reset_user(self, username: str) -> None:
        """
        Reset the rate limit for a specific user.

        Args:
            username: The username of the user to reset.
        """
        if username in self.user_timestamps:
            del self.user_timestamps[username]

    def reset_all(self) -> None:
        """
        Reset the rate limit for all users.
        """
        self.user_timestamps.clear()