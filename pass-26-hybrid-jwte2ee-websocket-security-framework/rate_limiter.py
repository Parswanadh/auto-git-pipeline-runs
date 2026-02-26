# rate_limiter.py
import time
from collections import defaultdict, deque
from typing import Optional

class RateLimiter:
    """
    A sliding window rate limiter that tracks user message rates.
    Allows up to max_requests within a sliding time window.
    """
    def __init__(self, max_requests: int = 5, window_seconds: int = 1) -> None:
        """
        Initialize the rate limiter with maximum requests and time window.

        Args:
            max_requests: Maximum number of requests allowed in the time window
            window_seconds: Time window in seconds
        """
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.user_timestamps = defaultdict(deque)

    def is_allowed(self, user_id: str) -> bool:
        """
        Check if a user is allowed to send a message based on rate limits.

        Args:
            user_id: Unique identifier for the user

        Returns:
            bool: True if the request is allowed, False if rate limited
        """
        current_time = time.time()
        timestamps = self.user_timestamps[user_id]

        # Remove timestamps outside the sliding window
        while timestamps and timestamps[0] < current_time - self.window_seconds:
            timestamps.popleft()

        # Check if we've exceeded the rate limit
        if len(timestamps) >= self.max_requests:
            return False

        # Record this request
        timestamps.append(current_time)
        return True

    def reset(self) -> None:
        """
        Reset all rate limiting counters for all users.
        """
        self.user_timestamps.clear()

    def get_user_count(self, user_id: str) -> int:
        """
        Get the current number of requests for a user within the time window.

        Args:
            user_id: Unique identifier for the user

        Returns:
            int: Number of requests in the current window
        """
        current_time = time.time()
        timestamps = self.user_timestamps[user_id]

        # Remove expired timestamps
        while timestamps and timestamps[0] < current_time - self.window_seconds:
            timestamps.popleft()

        return len(timestamps)

    def record_message(self, user_id: str) -> bool:
        """
        Record a message from a user and check if they are allowed to send it.

        Args:
            user_id: Unique identifier for the user

        Returns:
            bool: True if the message was recorded and allowed, False if rate limited
        """
        if self.is_allowed(user_id):
            # If allowed, record the message (already done in is_allowed)
            return True
        return False