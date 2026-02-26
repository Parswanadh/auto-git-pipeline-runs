import jwt
import datetime
from typing import Dict, Optional
from jwt import PyJWTError

def generate_token(payload: Dict, secret: str, algorithm: str, expiry: int) -> str:
    """
    Generate a JWT token with the given payload, secret, algorithm, and expiry time.

    Args:
        payload: Dictionary containing the token claims
        secret: Secret key for signing the token
        algorithm: Algorithm to use for signing (e.g., 'HS256')
        expiry: Token expiry time in seconds

    Returns:
        A signed JWT token as a string
    """
    # Create a copy of the payload to avoid modifying the original
    token_payload = payload.copy()

    # Add expiry claim (exp) to the payload
    token_payload['exp'] = datetime.datetime.utcnow() + datetime.timedelta(seconds=expiry)

    try:
        # Encode the token with the secret and algorithm
        token = jwt.encode(token_payload, secret, algorithm=algorithm)
        return token
    except PyJWTError as e:
        raise ValueError(f"Failed to generate token: {str(e)}")

def validate_token(token: str, secret: str, algorithm: str) -> Optional[Dict]:
    """
    Validate a JWT token and return its payload if valid.

    Args:
        token: The JWT token to validate
        secret: Secret key for verifying the token signature
        algorithm: Algorithm used for signing (e.g., 'HS256')

    Returns:
        The decoded payload as a dictionary if the token is valid, None otherwise
    """
    try:
        # Decode and verify the token
        payload = jwt.decode(token, secret, algorithms=[algorithm])
        return payload
    except jwt.ExpiredSignatureError:
        # Token has expired
        return None
    except jwt.InvalidTokenError:
        # Token is invalid (wrong signature, malformed, etc.)
        return None
    except PyJWTError as e:
        # Other JWT-related errors
        return None