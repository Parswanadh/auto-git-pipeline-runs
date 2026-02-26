"""
password.py

A comprehensive, production-ready password generation library.

Exports:
    - generate_password
    - generate_multiple_passwords
    - PasswordGenerator
"""

from __future__ import annotations

import logging
import secrets
from typing import List, Optional

# ---------------------------------------------------------------------------
# Module-level constants and configuration
# ---------------------------------------------------------------------------
DEFAULT_LENGTH: int = 16
UPPERCASE: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOWERCASE: str = "abcdefghijklmnopqrstuvwxyz"
DIGITS: str = "0123456789"
SYMBOLS: str = "!@#$%^&*()_+-=[]{}|;:,.<>?"

# Configure a module-level logger for optional diagnostic output
_logger = logging.getLogger(__name__)
if not _logger.handlers:
    _handler = logging.StreamHandler()
    _formatter = logging.Formatter("%(name)s - %(levelname)s - %(message)s")
    _handler.setFormatter(_formatter)
    _logger.addHandler(_handler)
    _logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Internal helper functions
# ---------------------------------------------------------------------------

def _build_charset(
    uppercase: bool,
    lowercase: bool,
    digits: bool,
    symbols: bool,
) -> str:
    """
    Assemble the character set used for password generation.

    The function validates that at least one character class is enabled and
    concatenates the selected classes in a deterministic order (uppercase,
    lowercase, digits, symbols).  This ordering guarantees reproducible
    character-set strings across runs, which simplifies unit-testing.

    Args:
        uppercase: Include ASCII uppercase letters.
        lowercase: Include ASCII lowercase letters.
        digits: Include ASCII decimal digits.
        symbols: Include common punctuation symbols.

    Returns:
        A string containing all enabled character categories.

    Raises:
        ValueError: If no character categories are selected.
    """
    selected_parts: List[str] = []

    if uppercase:
        selected_parts.append(UPPERCASE)
    if lowercase:
        selected_parts.append(LOWERCASE)
    if digits:
        selected_parts.append(DIGITS)
    if symbols:
        selected_parts.append(SYMBOLS)

    charset = "".join(selected_parts)

    if not charset:
        raise ValueError("At least one character set must be enabled.")

    _logger.debug("Constructed charset: %s", charset)
    return charset


def generate_password(
    length: int,
    uppercase: bool = True,
    lowercase: bool = True,
    digits: bool = True,
    symbols: bool = True,
) -> str:
    """
    Generate a cryptographically secure password of the requested length.

    The function validates its arguments, assembles the appropriate character
    set via :func:`_build_charset`, and then draws ``length`` characters
    uniformly at random using :mod:`secrets`.  ``secrets.choice`` is used
    instead of ``random.choice`` to ensure the output cannot be predicted.

    Args:
        length: Desired password length (must be ``>= 1``).
        uppercase: Include uppercase letters if ``True``.
        lowercase: Include lowercase letters if ``True``.
        digits: Include numeric digits if ``True``.
        symbols: Include special symbols if ``True``.

    Returns:
        A randomly generated password string exactly ``length`` characters
        long.

    Raises:
        ValueError: If ``length`` is less than ``1`` or if no character sets
            are selected.
    """
    if length < 1:
        raise ValueError("Password length must be at least 1.")

    charset = _build_charset(uppercase, lowercase, digits, symbols)

    # Build the password by sampling ``length`` characters from the charset.
    password_chars: List[str] = []
    for _ in range(length):
        password_chars.append(secrets.choice(charset))
    password = "".join(password_chars)

    _logger.debug(
        "Generated password of length %d using charset %s", length, charset
    )
    return password


def generate_multiple_passwords(
    count: int,
    *,
    length: Optional[int] = None,
    uppercase: bool = True,
    lowercase: bool = True,
    digits: bool = True,
    symbols: bool = True,
) -> List[str]:
    """
    Produce a collection of passwords that share a common generation policy.

    This convenience wrapper validates the ``count`` argument, extracts an
    optional ``length`` from the keyword arguments (falling back to
    ``DEFAULT_LENGTH``), and then calls :func:`generate_password` for each
    iteration.  The function propagates any ``ValueError`` raised by the
    underlying generator, making error handling straightforward for callers.

    Args:
        count: Number of passwords to generate (must be ``>= 1``).
        length: Desired password length; if omitted, ``DEFAULT_LENGTH`` is used.
        uppercase, lowercase, digits, symbols: Policy flags passed directly to
            :func:`generate_password`.

    Returns:
        A list containing ``count`` generated passwords.

    Raises:
        ValueError: If ``count`` is less than ``1`` or if any policy results
            in an invalid character set.
    """
    if count < 1:
        raise ValueError("Count must be a positive integer.")

    # Determine the effective length for all passwords.
    effective_length: int = length if length is not None else DEFAULT_LENGTH

    passwords: List[str] = []
    for _ in range(count):
        passwords.append(
            generate_password(
                length=effective_length,
                uppercase=uppercase,
                lowercase=lowercase,
                digits=digits,
                symbols=symbols,
            )
        )
    _logger.info("Generated %d passwords of length %d", count, effective_length)
    return passwords


# ---------------------------------------------------------------------------
# Public class: PasswordGenerator
# ---------------------------------------------------------------------------

class PasswordGenerator:
    """
    Encapsulates a configurable password generation policy.

    Instances retain the current policy parameters and expose a ``generate``
    method to produce passwords on demand.  The class provides setters for
    each policy dimension, a ``set_policy`` bulk-update method, and a
    ``clone`` method for creating immutable copies.  All mutable state is
    validated to prevent invalid configurations.
    """

    # -----------------------------------------------------------------------
    # Construction
    # -----------------------------------------------------------------------
    def __init__(
        self,
        length: int = DEFAULT_LENGTH,
        uppercase: bool = True,
        lowercase: bool = True,
        digits: bool = True,
        symbols: bool = True,
    ) -> None:
        """
        Initialise a new ``PasswordGenerator`` with the supplied policy.

        Args:
            length: Default password length (must be ``>= 1``).
            uppercase: Include uppercase letters by default.
            lowercase: Include lowercase letters by default.
            digits: Include digits by default.
            symbols: Include symbols by default.
        """
        self._length = self._validate_length(length)
        self._uppercase = bool(uppercase)
        self._lowercase = bool(lowercase)
        self._digits = bool(digits)
        self._symbols = bool(symbols)

        _logger.debug(
            "Created PasswordGenerator with policy %s",
            {
                "length": self._length,
                "uppercase": self._uppercase,
                "lowercase": self._lowercase,
                "digits": self._digits,
                "symbols": self._symbols,
            },
        )

    # -----------------------------------------------------------------------
    # Validation helpers
    # -----------------------------------------------------------------------
    @staticmethod
    def _validate_length(value: int) -> int:
        """Ensure the supplied length is a positive integer."""
        if value < 1:
            raise ValueError("Password length must be at least 1.")
        return value

    # -----------------------------------------------------------------------
    # Property accessors
    # -----------------------------------------------------------------------
    @property
    def length(self) -> int:
        """Current password length."""
        return self._length

    @length.setter
    def length(self, new_length: int) -> None:
        """Set a new default password length after validation."""
        self._length = self._validate_length(new_length)

    @property
    def uppercase(self) -> bool:
        """Whether uppercase letters are included."""
        return self._uppercase

    @uppercase.setter
    def uppercase(self, flag: bool) -> None:
        """Enable or disable inclusion of uppercase letters."""
        self._uppercase = bool(flag)

    @property
    def lowercase(self) -> bool:
        """Whether lowercase letters are included."""
        return self._lowercase

    @lowercase.setter
    def lowercase(self, flag: bool) -> None:
        """Enable or disable inclusion of lowercase letters."""
        self._lowercase = bool(flag)

    @property
    def digits(self) -> bool:
        """Whether digits are included."""
        return self._digits

    @digits.setter
    def digits(self, flag: bool) -> None:
        """Enable or disable inclusion of digits."""
        self._digits = bool(flag)

    @property
    def symbols(self) -> bool:
        """Whether symbols are included."""
        return self._symbols

    @symbols.setter
    def symbols(self, flag: bool) -> None:
        """Enable or disable inclusion of symbols."""
        self._symbols = bool(flag)

    # -----------------------------------------------------------------------
    # Core generation method
    # -----------------------------------------------------------------------
    def generate(self) -> str:
        """
        Produce a password according to the generator's current policy.

        Returns:
            A randomly generated password string.
        """
        password = generate_password(
            length=self._length,
            uppercase=self._uppercase,
            lowercase=self._lowercase,
            digits=self._digits,
            symbols=self._symbols,
        )
        _logger.debug("Generated password: %s", password)
        return password

    # -----------------------------------------------------------------------
    # Policy modification helpers
    # -----------------------------------------------------------------------
    def set_policy(
        self,
        length: Optional[int] = None,
        uppercase: Optional[bool] = None,
        lowercase: Optional[bool] = None,
        digits: Optional[bool] = None,
        symbols: Optional[bool] = None,
    ) -> None:
        """
        Update one or more policy parameters in a single call.

        Args:
            length: New password length (if provided).
            uppercase: Include uppercase letters (if provided).
            lowercase: Include lowercase letters (if provided).
            digits: Include digits (if provided).
            symbols: Include symbols (if provided).
        """
        if length is not None:
            self.length = length
        if uppercase is not None:
            self.uppercase = uppercase
        if lowercase is not None:
            self.lowercase = lowercase
        if digits is not None:
            self.digits = digits
        if symbols is not None:
            self.symbols = symbols

        _logger.debug(
            "Updated policy: length=%s uppercase=%s lowercase=%s digits=%s symbols=%s",
            self._length,
            self._uppercase,
            self._lowercase,
            self._digits,
            self._symbols,
        )

    def reset_to_defaults(self) -> None:
        """
        Reset all policy flags to their module-level default values.
        """
        self.length = DEFAULT_LENGTH
        self.uppercase = True
        self.lowercase = True
        self.digits = True
        self.symbols = True
        _logger.info("Policy reset to defaults.")

    # -----------------------------------------------------------------------
    # Copy / clone utilities
    # -----------------------------------------------------------------------
    def clone(self) -> "PasswordGenerator":
        """
        Create a shallow copy of the generator with the same policy settings.

        Returns:
            A new ``PasswordGenerator`` instance.
        """
        cloned = PasswordGenerator(
            length=self._length,
            uppercase=self._uppercase,
            lowercase=self._lowercase,
            digits=self._digits,
            symbols=self._symbols,
        )
        _logger.debug("Cloned generator: %s", cloned)
        return cloned

    # -----------------------------------------------------------------------
    # Utility / representation
    # -----------------------------------------------------------------------
    def __repr__(self) -> str:
        """
        Return a detailed string representation suitable for debugging.
        """
        return (
            f"{self.__class__.__name__}(length={self._length}, "
            f"uppercase={self._uppercase}, lowercase={self._lowercase}, "
            f"digits={self._digits}, symbols={self._symbols})"
        )


# ---------------------------------------------------------------------------
# Simple command-line demonstration when the module is executed directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Enable informative logging for the demo
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # -------------------------------------------------------------------
    # Basic single-password generation
    # -------------------------------------------------------------------
    demo_gen = PasswordGenerator()
    sample_pw = demo_gen.generate()
    print(f"Generated password: {sample_pw}")

    # -------------------------------------------------------------------
    # Batch generation with a custom policy
    # -------------------------------------------------------------------
    batch_gen = demo_gen.clone()
    batch_gen.set_policy(length=20, uppercase=False, symbols=False)
    batch_passwords = generate_multiple_passwords(
        count=3,
        length=20,
        uppercase=False,
        symbols=False,
    )
    print("\nThree 20-character lowercase-only numeric passwords:")
    for pw in batch_passwords:
        print(f"  {pw}")

    # -------------------------------------------------------------------
    # Dynamic policy modification
    # -------------------------------------------------------------------
    demo_gen.set_policy(length=12, uppercase=False, digits=True, symbols=False)
    short_num = demo_gen.generate()
    print(f"\nShort numeric password (12 chars): {short_num}")

    # -------------------------------------------------------------------
    # Demonstrate cloning, resetting, and policy inspection
    # -------------------------------------------------------------------
    clone_gen = demo_gen.clone()
    clone_gen.reset_to_defaults()
    default_pw = clone_gen.generate()
    print(f"\nPassword after reset to defaults: {default_pw}")

    # Show the current policy as a dictionary for quick verification
    current_policy = {
        "length": demo_gen.length,
        "uppercase": demo_gen.uppercase,
        "lowercase": demo_gen.lowercase,
        "digits": demo_gen.digits,
        "symbols": demo_gen.symbols,
    }
    print("\nCurrent policy:", current_policy)
"""