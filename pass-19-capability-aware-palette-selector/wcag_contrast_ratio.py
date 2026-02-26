"""wcag_contrast_ratio.py

Utility module for calculating WCAG contrast ratios between two hexadecimal
colors. Provides a ContrastChecker class and helper functions used by the
terminal styling engine to ensure selected foreground/background pairs meet
WCAG AA and AAA contrast requirements (minimum 4.5:1 for AA, 7.0:1 for AAA).

The module only uses the Python standard library, making it portable across
all supported platforms without external dependencies.
"""

from __future__ import annotations

import re
import itertools
from typing import Final, Tuple, List, Iterable, Optional

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

CONTRAST_PASSES_AA: Final[float] = 4.5  # Minimum contrast ratio for WCAG AA compliance
CONTRAST_PASSES_AAA: Final[float] = 7.0  # Minimum contrast ratio for WCAG AAA compliance


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """
    Convert a hexadecimal colour string to an (R, G, B) tuple.

    The function accepts both 3-digit (e.g. "#abc") and 6-digit (e.g. "#aabbcc")
    representations, optionally including a leading "#". Whitespace is ignored.

    Parameters
        hex_color: Hex colour string, case-insensitive.

    Returns
        A tuple of three integers in the range 0-255 representing the red,
        green, and blue components.

    Raises
        ValueError: If the string cannot be parsed as a valid hex colour.
    """
    # Strip whitespace and optional leading "#"
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 3:
        # Expand short form "#abc" to "#aabbcc"
        cleaned = "".join([c * 2 for c in cleaned])
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex colour format: {hex_color!r}")

    # Validate that the string contains only hexadecimal digits
    if not re.fullmatch(r"[0-9a-fA-F]{6}", cleaned):
        raise ValueError(f"Invalid hex colour format: {hex_color!r}")

    # Convert each pair of hex digits to an integer
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return r, g, b


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """
    Convert an (R, G, B) tuple to a 6-digit hexadecimal colour string.

    Parameters
        rgb: Tuple of three integers in the range 0-255.

    Returns
        A string of the form "#rrggbb" in lower-case.
    """
    r, g, b = rgb
    return f"#{r:02x}{g:02x}{b:02x}"


def _linearise(channel: int) -> float:
    """
    Convert a channel value (0-255) to its linearised form using the sRGB
    gamma correction curve.

    Parameters
        channel: Integer in the range 0-255.

    Returns
        A floating-point value in the range 0.0-1.0 representing the linearised
        channel intensity.
    """
    channel_norm = channel / 255.0
    if channel_norm <= 0.03928:
        return channel_norm / 12.92
    else:
        return ((channel_norm + 0.055) / 1.055) ** 2.4


def luminance(hex_color: str) -> float:
    """
    Compute the relative luminance of a colour using the WCAG formula.

    The luminance is calculated from the linearised RGB values. Each channel
    is first converted from the 0-255 range to a linearised value in the
    range 0-1, applying the sRGB gamma correction curve. The final luminance
    is a weighted sum: 0.2126 * R + 0.7152 * G + 0.0722 * B.

    Parameters
        hex_color: Hex colour string (e.g. "#ff8800").

    Returns
        A floating-point number in the range 0.0 (black) to 1.0 (white)
        representing the perceived brightness of the colour.
    """
    r, g, b = _hex_to_rgb(hex_color)

    # Linearise each channel
    r_linear = _linearise(r)
    g_linear = _linearise(g)
    b_linear = _linearise(b)

    # Weighted sum per the WCAG 2.1 specification
    return 0.2126 * r_linear + 0.7152 * g_linear + 0.0722 * b_linear


def contrast_ratio(fg: str, bg: str) -> float:
    """
    Calculate the WCAG contrast ratio between two colours.

    The contrast ratio is defined as (L1 + 0.05) / (L2 + 0.05), where L1 is
    the luminance of the lighter colour and L2 is the luminance of the darker
    colour. The result is a floating-point number >= 1.0.

    Parameters
        fg: Foreground colour as a hex string.
        bg: Background colour as a hex string.

    Returns
        The contrast ratio as a float. Values will always be >= 1.0.

    Raises
        ValueError: If either colour string cannot be parsed.
    """
    lum_fg = luminance(fg)
    lum_bg = luminance(bg)

    # Determine which luminance is lighter
    lighter = max(lum_fg, lum_bg)
    darker = min(lum_fg, lum_bg)

    # Apply the WCAG formula
    ratio = (lighter + 0.05) / (darker + 0.05)
    return ratio


def is_wcag_aa_pass(fg: str, bg: str) -> bool:
    """
    Determine whether a foreground/background pair meets WCAG AA contrast
    requirements (minimum 4.5:1).

    Parameters
        fg: Foreground colour as a hex string.
        bg: Background colour as a hex string.

    Returns
        True if the contrast ratio is at least CONTRAST_PASSES_AA, False
        otherwise.
    """
    return contrast_ratio(fg, bg) >= CONTRAST_PASSES_AA


def is_wcag_aaa_pass(fg: str, bg: str) -> bool:
    """
    Determine whether a foreground/background pair meets WCAG AAA contrast
    requirements (minimum 7.0:1).

    Parameters
        fg: Foreground colour as a hex string.
        bg: Background colour as a hex string.

    Returns
        True if the contrast ratio is at least CONTRAST_PASSES_AAA, False
        otherwise.
    """
    return contrast_ratio(fg, bg) >= CONTRAST_PASSES_AAA


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__: List[str] = [
    "CONTRAST_PASSES_AA",
    "CONTRAST_PASSES_AAA",
    "contrast_ratio",
    "is_wcag_aa_pass",
    "is_wcag_aaa_pass",
    "luminance",
    "ContrastChecker",
]


def _validate_hex(color: str) -> str:
    """
    Validate that a string is a well-formed hexadecimal colour.

    This function is used internally to provide consistent error messages.

    Parameters
        color: Colour string to validate.

    Returns
        The normalized colour string (lower-case, with leading "#").

    Raises
        ValueError: If the colour string is invalid.
    """
    normalized = color.strip().lower()
    if not normalized.startswith("#"):
        normalized = f"#{normalized}"
    try:
        _hex_to_rgb(normalized)
    except ValueError:
        raise ValueError(f"Invalid hex colour format: {color!r}")
    return normalized


# ---------------------------------------------------------------------------
# ContrastChecker class
# ---------------------------------------------------------------------------

class ContrastChecker:
    """
    Encapsulates logic for evaluating colour contrast against WCAG standards.

    Instances of this class can be used to compute contrast ratios and check
    whether a given pair passes the WCAG AA or AAA thresholds. The class is
    stateless but allows configuration of custom thresholds for future
    extensibility.
    """

    def __init__(
        self,
        aa_threshold: Optional[float] = None,
        aaa_threshold: Optional[float] = None,
    ) -> None:
        """
        Initialise a new ContrastChecker.

        Parameters
            aa_threshold: Custom contrast ratio threshold for WCAG AA.
                If None, the default CONTRAST_PASSES_AA (4.5) is used.
            aaa_threshold: Custom contrast ratio threshold for WCAG AAA.
                If None, the default CONTRAST_PASSES_AAA (7.0) is used.
        """
        self._aa_threshold = aa_threshold if aa_threshold is not None else CONTRAST_PASSES_AA
        self._aaa_threshold = aaa_threshold if aaa_threshold is not None else CONTRAST_PASSES_AAA

    @property
    def aa_threshold(self) -> float:
        """Current WCAG AA contrast ratio threshold."""
        return self._aa_threshold

    @aa_threshold.setter
    def aa_threshold(self, value: float) -> None:
        if value <= 0:
            raise ValueError("AA threshold must be a positive number.")
        self._aa_threshold = float(value)

    @property
    def aaa_threshold(self) -> float:
        """Current WCAG AAA contrast ratio threshold."""
        return self._aaa_threshold

    @aaa_threshold.setter
    def aaa_threshold(self, value: float) -> None:
        if value <= 0:
            raise ValueError("AAA threshold must be a positive number.")
        self._aaa_threshold = float(value)

    def ratio(self, fg: str, bg: str) -> float:
        """
        Compute the contrast ratio between a foreground and background colour.

        This method is a thin wrapper around the module-level
        :func:`contrast_ratio` function, provided for object-oriented usage.

        Parameters
            fg: Foreground colour in hexadecimal format.
            bg: Background colour in hexadecimal format.

        Returns
            The contrast ratio as a float.

        Raises
            ValueError: If either colour string is invalid.
        """
        fg_norm = _validate_hex(fg)
        bg_norm = _validate_hex(bg)
        return contrast_ratio(fg_norm, bg_norm)

    def is_pass_aa(self, fg: str, bg: str) -> bool:
        """
        Check whether the given colour pair meets the AA contrast threshold.

        Parameters
            fg: Foreground colour as a hex string.
            bg: Background colour as a hex string.

        Returns
            True if the contrast ratio meets or exceeds the configured AA
            threshold, False otherwise.
        """
        ratio_val = self.ratio(fg, bg)
        return ratio_val >= self._aa_threshold

    def is_pass_aaa(self, fg: str, bg: str) -> bool:
        """
        Check whether the given colour pair meets the AAA contrast threshold.

        Parameters
            fg: Foreground colour as a hex string.
            bg: Background colour as a hex string.

        Returns
            True if the contrast ratio meets or exceeds the configured AAA
            threshold, False otherwise.
        """
        ratio_val = self.ratio(fg, bg)
        return ratio_val >= self._aaa_threshold

    def luminance(self, hex_color: str) -> float:
        """
        Return the relative luminance of a colour.

        Parameters
            hex_color: Hex colour string.

        Returns
            Luminance as a float in the range 0.0-1.0.
        """
        normalized = _validate_hex(hex_color)
        return luminance(normalized)

    def suggest_accessible_foreground(
        self, background: str, *, minimum: float = 4.5
    ) -> List[str]:
        """
        Given a background colour, generate a list of foreground colours that
        meet or exceed a specified contrast ratio.

        This function uses a simple algorithm that steps through a set of
        predefined colour hues and saturations, returning those that satisfy
        the contrast requirement. The list is not exhaustive but provides a
        practical starting point for designers.

        Parameters
            background: Background colour as a hex string.
            minimum: Minimum required contrast ratio (default 4.5 for AA).

        Returns
            A list of foreground colour strings (hex) that meet the contrast
            ratio. The list may be empty if no simple hues satisfy the
            requirement.
        """
        bg_norm = _validate_hex(background)
        bg_lum = luminance(bg_norm)

        # Generate a set of candidate colours by varying hue and saturation
        candidates: List[str] = []
        for hue in range(0, 360, 30):  # 12 base hues
            for sat in (0.2, 0.4, 0.6, 0.8, 1.0):
                for lum in (0.2, 0.4, 0.6, 0.8, 1.0):
                    # Convert HSV to RGB (simple approximation)
                    # Normalise hue to [0,1)
                    h = hue / 360.0
                    s = sat
                    l = lum
                    # Approximate RGB using a basic algorithm
                    import math

                    def _hsv_to_rgb(h: float, s: float, l: float) -> Tuple[float, float, float]:
                        if s == 0:
                            return l, l, l
                        i = int(h * 6)
                        f = h * 6 - i
                        p = l * (1 - s)
                        q = l * (1 - s * f)
                        t = l * (1 - s * (1 - f))
                        i %= 6
                        if i == 0:
                            return l, t, p
                        if i == 1:
                            return q, l, p
                        if i == 2:
                            return p, l, t
                        if i == 3:
                            return p, q, l
                        if i == 4:
                            return t, p, l
                        return l, p, q

                    r, g, b = _hsv_to_rgb(h, s, l)
                    # Scale to 0-255 and back to hex
                    rgb_int = tuple(int(round(x * 255)) for x in (r, g, b))
                    hex_candidate = _rgb_to_hex(rgb_int)
                    # Ensure contrast meets the requested minimum
                    if contrast_ratio(hex_candidate, bg_norm) >= minimum:
                        candidates.append(hex_candidate)
        # Remove duplicates while preserving order
        seen = set()
        unique_candidates = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                unique_candidates.append(c)
        return unique_candidates

    def suggest_accessible_foreground_aa(self, background: str) -> List[str]:
        """
        Convenience wrapper that suggests accessible foreground colours using
        the WCAG AA threshold (4.5:1).

        Parameters
            background: Background colour as a hex string.

        Returns
            List of foreground colours that meet AA contrast.
        """
        return self.suggest_accessible_foreground(background, minimum=CONTRAST_PASSES_AA)

    def suggest_accessible_foreground_aaa(self, background: str) -> List[str]:
        """
        Convenience wrapper that suggests accessible foreground colours using
        the WCAG AAA threshold (7.0:1).

        Parameters
            background: Background colour as a hex string.

        Returns
            List of foreground colours that meet AAA contrast.
        """
        return self.suggest_accessible_foreground(background, minimum=CONTRAST_PASSES_AAA)

    def __repr__(self) -> str:
        """
        Return a string representation of the ContrastChecker instance.
        """
        return (
            f"{self.__class__.__name__}(aa_threshold={self._aa_threshold}, "
            f"aaa_threshold={self._aaa_threshold})"
        )