"""Passwordstrength analysis module.

This module provides a comprehensive evaluation of password strength,
including numeric scoring, textual labeling, entropy estimation, and
actionable improvement suggestions.  It implements the public API
required by the project:

- ``evaluate_strength`` - maps a numeric score to a human-readable strength label.
- ``StrengthAnalyzer`` - analyzes a password and returns a detailed
  report (score, label, suggestions, and optional entropy value).
- ``analyze_password`` - convenience wrapper around
  :class:`StrengthAnalyzer` for simple usage.

The implementation relies only on the Python standard library and is
compatible with Python 3.9+.
"""

from __future__ import annotations

import re
import string
from typing import Dict, List, Set

# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
__all__: List[str] = ["evaluate_strength", "StrengthAnalyzer", "analyze_password"]


# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #
def evaluate_strength(score: int) -> str:
    """Map a numeric strength score to a human-readable strength label.

    The function expects an integer in the inclusive range ``0``-``100``.
    Values outside this range are clamped to the nearest boundary label.

    Args:
        score: Strength score to evaluate.

    Returns:
        One of ``"Very Weak"``, ``"Weak"``, ``"Moderate"``, ``"Strong"``,
        or ``"Very Strong"``.
    """
    if score < 20:
        return "Very Weak"
    if score < 40:
        return "Weak"
    if score < 60:
        return "Moderate"
    if score < 80:
        return "Strong"
    return "Very Strong"


def _calculate_entropy(length: int, charset_size: int) -> float:
    """Estimate password entropy in bits.

    Entropy is approximated as ``log2(charset_size ** length)`` which
    simplifies to ``length * log2(charset_size)``.  The result is
    rounded to the nearest whole number.

    Args:
        length: Length of the password.
        charset_size: Number of distinct character classes present
                      (e.g., 4 for upper-case, lower-case, digits, symbols).

    Returns:
        Estimated entropy in bits (integer).
    """
    if charset_size <= 1:
        return 0
    try:
        import math

        entropy = length * math.log2(charset_size)
        return round(entropy)
    except Exception:  # pragma: no cover - extremely unlikely
        return 0


# --------------------------------------------------------------------------- #
# Core analyzer class
# --------------------------------------------------------------------------- #
class StrengthAnalyzer:
    """Analyze a password and produce a detailed strength report.

    The analyzer evaluates multiple dimensions:

    * Length
    * Character-set diversity
    * Entropy estimate
    * Presence of common weak patterns
    * Sequential or repetitive character patterns

    The resulting report includes:

    * ``score`` - integer 0-100
    * ``strength`` - textual label from :func:`evaluate_strength`
    * ``entropy`` - estimated bits of entropy (optional but useful)
    * ``suggestions`` - ordered list of improvement actions

    No persistent state is maintained beyond compiled regular expressions.
    """

    def __init__(self) -> None:
        """Initialize compiled regular expressions and pattern lists."""
        # Common weak substrings (case-insensitive)
        self._common_patterns: List[str] = [
            "123",
            "000",
            "password",
            "qwerty",
            "abc123",
            "admin",
            "letmein",
            "welcome",
            "1111",
            "0000",
            "master",
            "root",
            "admin123",
        ]

        # Sequential patterns (keyboard rows)
        self._seq_upper = re.compile(r"(ABCDEFGHIJKLMNOPQRSTUVWXYZ){2,}")
        self._seq_lower = re.compile(r"(abcdefghijklmnopqrstuvwxyz){2,}")
        self._seq_digits = re.compile(r"(0123456789){2,}")

        # Simple repeated character pattern (e.g., "aaa", "1111")
        self._repeat = re.compile(r"(.)\1\1+")

        # Adjacent keyboard neighbours (QWERTY) - simple heuristic
        self._adjacent_pairs = re.compile(
            r"(?:q|w|e|r|t|y|u|i|o|p|a|s|d|f|g|h|j|k|l|z|x|c|v|b|n|m)"
            r"{2,}"
        )
        self._adjacent_pairs = re.compile(
            r"(?:qwertyuiopasdfghjklzxcvbnm){2,}",
            re.IGNORECASE,
        )

    # ------------------------------------------------------------------- #
    # Private detection helpers
    # ------------------------------------------------------------------- #
    def _contains_common_pattern(self, pwd: str) -> bool:
        """Return ``True`` if any known weak substring appears in the password."""
        lowered = pwd.lower()
        return any(pat in lowered for pat in self._common_patterns)

    def _has_sequential_chars(self, pwd: str) -> bool:
        """Detect simple sequential keyboard patterns."""
        return bool(
            self._seq_upper.search(pwd)
            or self._seq_lower.search(pwd)
            or self._seq_digits.search(pwd)
        )

    def _has_adjacent_keyboard_keys(self, pwd: str) -> bool:
        """Detect passwords consisting of adjacent keyboard keys."""
        return bool(self._adjacent_pairs.search(pwd))

    def _has_repeated_characters(self, pwd: str) -> bool:
        """Detect runs of three or more identical characters."""
        return bool(self._repeat.search(pwd))

    # ------------------------------------------------------------------- #
    # Public analysis method
    # ------------------------------------------------------------------- #
    def analyze(self, password: str) -> Dict[str, object]:
        """Score the password and return a comprehensive analysis report.

        The method follows these steps:

        1. **Length** - award points for minimum length thresholds.
        2. **Character-set diversity** - award points for each of the four
           character classes (upper, lower, digit, symbol) present.
        3. **Entropy estimation** - compute bits of entropy based on length
           and charset diversity.
        4. **Penalty phases** - subtract points for weak patterns,
           missing character classes, and insufficient entropy.
        5. **Clamp** the final score to the 0-100 range.
        6. **Generate suggestions** - produce actionable advice based on
           identified weaknesses.

        Args:
            password: The password string to evaluate.

        Returns:
            A dictionary with the following keys:
                - ``score`` (int): Numeric strength score (0-100).
                - ``strength`` (str): Textual label from :func:`evaluate_strength`.
                - ``entropy`` (int): Estimated entropy in bits.
                - ``suggestions`` (list[str]): Ordered list of improvement
                  recommendations.
        """
        # Normalise input
        pwd = password.strip()
        if not pwd:
            return {
                "score": 0,
                "strength": "Very Weak",
                "entropy": 0,
                "suggestions": ["Use a non-empty password"],
            }

        # -----------------------------------------------------------------
        # 1. Length contribution
        # -----------------------------------------------------------------
        length = len(pwd)
        score: int = 0
        if length >= 16:
            score += 25
        elif length >= 12:
            score += 20
        elif length >= 8:
            score += 12
        else:
            score += 5  # very short passwords still get minimal points

        # -----------------------------------------------------------------
        # 2. Character-set contributions
        # -----------------------------------------------------------------
        has_upper = any(c.isupper() for c in pwd)
        has_lower = any(c.islower() for c in pwd)
        has_digit = any(c.isdigit() for c in pwd)
        has_symbol = any(c in string.punctuation for c in pwd)

        charset_present = sum(
            [has_upper, has_lower, has_digit, has_symbol]
        )  # 0-4
        score += charset_present * 10  # each class adds up to 10 points

        # -----------------------------------------------------------------
        # 3. Entropy estimation
        # -----------------------------------------------------------------
        entropy = _calculate_entropy(length, charset_present)

        # -----------------------------------------------------------------
        # 4. Penalties
        # -----------------------------------------------------------------
        # Missing character classes
        missing_sets = 4 - charset_present
        score -= missing_sets * 5

        # Common pattern penalty
        if self._contains_common_pattern(pwd):
            score -= 15

        # Sequential pattern penalty
        if self._has_sequential_chars(pwd):
            score -= 5

        # Adjacent-keyboard pattern penalty
        if self._has_adjacent_keyboard_keys(pwd):
            score -= 7

        # Repeated-character penalty
        if self._has_repeated_characters(pwd):
            score -= 3

        # Entropy-based penalty (if entropy is unusually low)
        if entropy < 20:
            score -= 10
        elif entropy < 30:
            score -= 5

        # Ensure score stays within valid bounds
        score = max(0, min(100, score))

        # -----------------------------------------------------------------
        # 5. Build suggestions list (preserve order, deduplicate)
        # -----------------------------------------------------------------
        raw_suggestions: List[str] = []

        # Length advice
        if length < 12:
            raw_suggestions.append("Increase length to at least 12 characters")
        elif length < 8:
            raw_suggestions.append("Password is too short; consider at least 8 characters")

        # Character-set advice
        if not has_upper:
            raw_suggestions.append("Add uppercase letters")
        if not has_lower:
            raw_suggestions.append("Add lowercase letters")
        if not has_digit:
            raw_suggestions.append("Add digits")
        if not has_symbol:
            raw_suggestions.append("Add symbols or special characters")

        # Pattern-related advice
        if self._contains_common_pattern(pwd):
            raw_suggestions.append("Avoid common words or dictionary strings")
        if self._has_sequential_chars(pwd):
            raw_suggestions.append("Avoid simple sequential patterns (e.g., 1234, abcd)")
        if self._has_adjacent_keyboard_keys(pwd):
            raw_suggestions.append("Avoid adjacent keyboard sequences (e.g., qwerty)")
        if self._has_repeated_characters(pwd):
            raw_suggestions.append("Avoid repeated character sequences (e.g., aaaaa)")

        # Entropy advice
        if entropy < 20:
            raw_suggestions.append("Entropy is low; consider a longer password or larger character set")
        elif entropy < 30:
            raw_suggestions.append("Entropy is moderate; aim for at least 30 bits of entropy")

        # Deduplicate while preserving order
        seen: Set[str] = set()
        suggestions: List[str] = []
        for s in raw_suggestions:
            if s not in seen:
                seen.add(s)
                suggestions.append(s)

        # -----------------------------------------------------------------
        # 6. Return report
        # -----------------------------------------------------------------
        return {
            "score": score,
            "strength": evaluate_strength(score),
            "entropy": entropy,
            "suggestions": suggestions,
        }


# --------------------------------------------------------------------------- #
# Convenience wrapper
# --------------------------------------------------------------------------- #
def analyze_password(password: str) -> Dict[str, object]:
    """Analyze a password using :class:`StrengthAnalyzer`.

    This function provides a minimal entry point for scenarios where the
    caller does not wish to instantiate :class:`StrengthAnalyzer` directly.

    Args:
        password: The password string to evaluate.

    Returns:
        A dictionary with the same structure as :meth:`StrengthAnalyzer.analyze`.
    """
    analyzer = StrengthAnalyzer()
    return analyzer.analyze(password)