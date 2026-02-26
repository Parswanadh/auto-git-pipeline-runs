import secrets
import string
from typing import Final

class PasswordGenerator:
    """
    Generate random passwords based on configurable character sets.

    Attributes:
        length: Desired length of the generated password.
        use_uppercase: Include uppercase letters if True.
        use_lowercase: Include lowercase letters if True.
        use_digits: Include decimal digits if True.
        use_symbols: Include punctuation symbols if True.
    """

    _ALL_CHARACTER_SET: Final = string.ascii_letters + string.digits + string.punctuation

    def __init__(
        self,
        length: int = 16,
        use_uppercase: bool = True,
        use_lowercase: bool = True,
        use_digits: bool = True,
        use_symbols: bool = True,
    ) -> None:
        self.length = length
        self.use_uppercase = use_uppercase
        self.use_lowercase = use_lowercase
        self.use_digits = use_digits
        self.use_symbols = use_symbols
        # Build the pool of characters to choose from
        self._character_pool: str = ''
        if self.use_uppercase:
            self._character_pool += string.ascii_uppercase
        if self.use_lowercase:
            self._character_pool += string.ascii_lowercase
        if self.use_digits:
            self._character_pool += string.digits
        if self.use_symbols:
            self._character_pool += string.punctuation

    def generate(self) -> str:
        """
        Generate a password according to the configured character set.

        Returns:
            A string containing the generated password.
        """
        if not self._character_pool:
            raise ValueError('At least one character set must be enabled.')
        password_chars = [
            secrets.choice(self._character_pool) for _ in range(self.length)
        ]
        return ''.join(password_chars)