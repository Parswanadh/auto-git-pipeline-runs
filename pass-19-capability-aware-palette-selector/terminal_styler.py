"""terminal_styler.py - Core terminal styling engine with WCAG contrast compliance.

This module provides a layered styling system that dynamically selects ANSI
color palettes based on terminal capabilities and WCAG contrast ratios.
It is used by the CLI todo application to render colored task output.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# Helper utilities - WCAG contrast calculations
# ---------------------------------------------------------------------------

def _channel_to_relative(c: int) -> float:
    """Convert a channel value (0-255) to the sRGB relative luminance component."""
    return c / 255.0


def _adjust_channel(c: int) -> float:
    """Apply the sRGB gamma correction to a linearized channel value."""
    c_norm = _channel_to_relative(c)
    return c_norm / 12.92 if c_norm <= 0.03928 else ((c_norm + 0.055) / 1.055) ** 2.4


def _relative_luminance(r: int, g: int, b: int) -> float:
    """Calculate the relative luminance of an RGB color using the sRGB spec."""
    r_lin = _adjust_channel(r)
    g_lin = _adjust_channel(g)
    b_lin = _adjust_channel(b)
    return 0.2126 * r_lin + 0.7152 * g_lin + 0.0722 * b_lin


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert a hex colour string to an (R, G, B) tuple."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6:
        raise ValueError(f"Invalid hex colour: {hex_color}")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return r, g, b


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """Convert an (R, G, B) tuple to a hex colour string."""
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Return the WCAG contrast ratio between two hex colours.

    The ratio is defined as (Lighter + 0.05) / (Darker + 0.05).
    """
    lum_fg = _relative_luminance(*_hex_to_rgb(fg_hex))
    lum_bg = _relative_luminance(*_hex_to_rgb(bg_hex))
    lighter = max(lum_fg, lum_bg)
    darker = min(lum_fg, lum_bg)
    return (lighter + 0.05) / (darker + 0.05)


# ---------------------------------------------------------------------------
# ANSI colour mapping utilities
# ---------------------------------------------------------------------------

# 8-bit foreground/background codes
_ansi_fg_codes = {
    "black": "30",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "white": "37",
}
_ansi_bg_codes = {
    "black": "40",
    "red": "41",
    "green": "42",
    "yellow": "43",
    "blue": "44",
    "magenta": "45",
    "cyan": "46",
    "white": "47",
}


def _basic_name_to_ansi(name: str, is_background: bool = False) -> str:
    """Map a basic colour name to its ANSI SGR code.

    Parameters
    ----------
    name: str
        One of the eight basic colour names.
    is_background: bool, optional
        If True, map to a background code; otherwise map to foreground.

    Returns
    -------
    str
        The ANSI escape sequence fragment (without leading ``\\x1b``).
    """
    code_map = _ansi_bg_codes if is_background else _ansi_fg_codes
    code = code_map.get(name.lower())
    if code is None:
        raise ValueError(f"Unsupported basic colour name: {name!r}")
    return code


# ---------------------------------------------------------------------------
# Core styling engine
# ---------------------------------------------------------------------------

class TerminalStyler:
    """Apply WCAG-compliant styling to terminal output.

    The engine follows a strict pipeline:
      1. Detect terminal capabilities.
      2. Resolve a colour theme (background colour).
      3. Generate a palette that meets contrast thresholds.
      4. Apply styles to supplied text.

    All public methods match the contract defined in the project interface.
    """

    # -----------------------------------------------------------------------
    # Construction
    # -----------------------------------------------------------------------

    def __init__(self) -> None:
        """Initialise the styler with default components."""
        # Default light background; can be overridden via theme resolution.
        self.default_theme: Dict[str, str] = {"background": "#ffffff"}
        # Final mapped palette: priority -> {"foreground": str, "background": str, "bold": bool}
        self.palette: Dict[str, Dict[str, Any]] = {}
        # Cache of ANSI colour codes for fast lookup.
        self._ansi_cache: Dict[str, str] = {}

    # -----------------------------------------------------------------------
    # Private helpers - terminal capability detection
    # -----------------------------------------------------------------------

    def _detect_terminal_capabilities(self) -> Dict[str, Any]:
        """Detect basic terminal capabilities.

        Currently only reports whether 256-colour mode is available.
        """
        # Check for the presence of TERM and whether it contains 256color.
        term_exists = "TERM" in os.environ
        term_supports_256 = "256color" in os.environ.get("TERM", "")
        supports_256 = term_exists and term_supports_256
        max_colors = 256 if supports_256 else 8
        # Build the result dictionary with both boolean and integer fields.
        result: Dict[str, Any] = {
            "supports_256": supports_256,
            "max_colors": max_colors,
        }
        # Additional diagnostic information can be added here if needed.
        return result

    # -----------------------------------------------------------------------
    # Private helpers - theme resolution
    # -----------------------------------------------------------------------

    def _resolve_theme(self) -> Dict[str, str]:
        """Resolve a colour theme.

        The implementation first checks the environment variable
        ``TODO_THEME_PATH`` for a JSON file; if absent, it falls back to a
        built-in light theme. Extensions can provide custom themes by placing
        a JSON file at the specified path.
        """
        # Retrieve the optional environment variable that may point to a user theme.
        theme_path = os.getenv("TODO_THEME_PATH")
        # If the path is missing or the file does not exist, use the default.
        if not theme_path or not os.path.isfile(theme_path):
            return self.default_theme

        # Attempt to load the JSON file; any parsing error should be ignored.
        try:
            with open(theme_path, "r", encoding="utf-8") as f:
                user_theme = json.load(f)
                # Ensure the theme contains a background colour.
                if "background" in user_theme:
                    return {"background": user_theme["background"]}
        except Exception:
            # Silently fall back on any error (e.g., malformed JSON).
            pass

        # Default fallback.
        return self.default_theme

    # -----------------------------------------------------------------------
    # Private helpers - colour palette generation
    # -----------------------------------------------------------------------

    # Predefined basic colour names mapped to hex strings.
    BASIC_COLORS: Dict[str, str] = {
        "black": "#000000",
        "red": "#ff0000",
        "green": "#00ff00",
        "yellow": "#ffff00",
        "blue": "#0000ff",
        "magenta": "#ff00ff",
        "cyan": "#00ffff",
        "white": "#ffffff",
    }

    def _load_basic_colors(self) -> Dict[str, str]:
        """Return a dictionary mapping basic colour names to hex strings.

        This method centralises the colour mapping so that it can be extended
        or overridden in subclasses without modifying core logic.
        """
        # Create a shallow copy to avoid mutating the class-level constant.
        copied: Dict[str, str] = {}
        for name, hex_value in self.BASIC_COLORS.items():
            copied[name] = hex_value
        # The copy operation ensures that any future modifications to the
        # returned dictionary do not affect the original constant.
        return copied

    def _select_contrasting_color(
        self, target_priority: str, theme_bg: str, basic_colors: Dict[str, str]
    ) -> str:
        """Pick the first colour from the basic palette that meets WCAG contrast.

        The method iterates over a predefined order of colours and returns the
        first one whose contrast ratio with the background meets the required
        threshold.
        """
        # Preferred order - can be customised later.
        preferred_order = [
            "red",
            "yellow",
            "green",
            "blue",
            "magenta",
            "cyan",
            "white",
            "black",
        ]
        required_ratio = 4.5  # Minimum WCAG AA contrast for normal text
        for name in preferred_order:
            fg_hex = basic_colors[name]
            ratio = _contrast_ratio(fg_hex, theme_bg)
            if ratio >= required_ratio:
                return name
        # Fallback: always return black if nothing else passes.
        return "black"

    def _build_palette(
        self,
        theme: Dict[str, str],
        capabilities: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        """Generate a palette mapping each priority to a style dictionary.

        The palette respects terminal colour limits and WCAG contrast rules.
        """
        palette: Dict[str, Dict[str, Any]] = {}
        theme_bg = theme["background"]
        basic_colors = self._load_basic_colors()

        # Define the priority order used throughout the application.
        priorities = ["high", "medium", "low"]
        for priority in priorities:
            # Determine foreground colour based on terminal capability.
            if capabilities["supports_256"]:
                # Even when 256 colours are available we still start from the
                # basic set; later we could expand to 256-index lookup.
                fg_name = self._select_contrasting_color(
                    priority, theme_bg, basic_colors
                )
            else:
                # When only 8 colours are available we fall back to a simple map.
                priority_to_color = {
                    "high": "red",
                    "medium": "yellow",
                    "low": "green",
                }
                fg_name = priority_to_color.get(priority, "white")

            # Build the style dict for this priority.
            style_entry: Dict[str, Any] = {
                "foreground": fg_name,
                "background": theme_bg,
                "bold": True,
            }
            palette[priority] = style_entry

        # Return the fully constructed palette dictionary.
        return palette

    # -----------------------------------------------------------------------
    # Public API required by the interface contract
    # -----------------------------------------------------------------------

    def detect_capabilities(self) -> Dict[str, Any]:
        """Public accessor for terminal capabilities."""
        # Delegates to the private detection method and returns its result.
        return self._detect_terminal_capabilities()

    def resolve_theme(self) -> Dict[str, str]:
        """Public accessor for theme resolution."""
        # Delegates to the private theme resolution method.
        return self._resolve_theme()

    def build_palette(
        self, theme: Dict[str, str], capabilities: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """Public accessor for palette mapping."""
        # Delegates to the private palette building method.
        return self._build_palette(theme, capabilities)

    # -----------------------------------------------------------------------
    # Styling primitives
    # -----------------------------------------------------------------------

    def style_task(self, task: Dict[str, Any]) -> str:
        """Apply styling to the textual representation of a task.

        The method extracts the task's priority, looks up the corresponding
        style from the internal palette, and then renders the task's
        description with the appropriate ANSI escape codes.

        Args:
            task: A dictionary containing at least ``priority`` and ``description``.

        Returns:
            A string with ANSI styling applied to the description.
        """
        # Extract the priority; default to "medium" if not present.
        priority = task.get("priority", "medium")
        # Retrieve the style associated with the priority; fallback to a neutral style.
        style_dict = self.palette.get(priority, {})
        if not style_dict:
            style_dict = {
                "foreground": "white",
                "background": self.default_theme["background"],
                "bold": False,
            }
        # Obtain the raw description text; default to empty string.
        description = task.get("description", "")
        # Apply the style and return the styled string.
        return self.apply_styles(description, style_dict)

    def apply_styles(self, text: str, style: Dict[str, Any]) -> str:
        """Wrap ``text`` in ANSI escape sequences according to the supplied ``style``.

        Supported keys in ``style``:
            - ``foreground``: basic colour name (e.g., "red").
            - ``background``: basic colour name.
            - ``bold``: boolean indicating whether to apply bold weight.

        Args:
            text: The raw string to be styled.
            style: A dictionary of styling directives.

        Returns:
            The styled string with appropriate ANSI codes.
        """
        escaped_parts: List[str] = []

        # Handle bold attribute if requested.
        if style.get("bold", False):
            escaped_parts.append("\x1b[1m")

        # Process foreground colour.
        fg_name = style.get("foreground")
        if fg_name:
            try:
                fg_ansi = _basic_name_to_ansi(fg_name, is_background=False)
                escaped_parts.append(f"\x1b[{fg_ansi}m")
            except ValueError:
                # If the colour name is invalid, skip foreground styling.
                pass

        # Process background colour.
        bg_name = style.get("background")
        if bg_name:
            try:
                bg_ansi = _basic_name_to_ansi(bg_name, is_background=True)
                escaped_parts.append(f"\x1b[{bg_ansi}m")
            except ValueError:
                # If the colour name is invalid, skip background styling.
                pass

        # Append the actual text to be displayed.
        escaped_parts.append(text)
        # Reset all attributes to ensure no lingering styling.
        escaped_parts.append("\x1b[0m")

        # Join all parts into a single string and return.
        return "".join(escaped_parts)

    # -----------------------------------------------------------------------
    # Convenience aliases for backward compatibility
    # -----------------------------------------------------------------------

    def style_text(self, text: str, style: Dict[str, Any]) -> str:
        """Legacy alias for ``apply_styles`` kept for backward compatibility."""
        return self.apply_styles(text, style)

    # -----------------------------------------------------------------------
    # Helper for pretty-printing palette information (debugging)
    # -----------------------------------------------------------------------

    def dump_palette(self) -> str:
        """Return a human-readable representation of the current palette.

        This method is useful for debugging theme and palette generation.
        """
        lines: List[str] = ["Current palette:"]
        for priority, entry in self.palette.items():
            fg = entry.get("foreground", "inherit")
            bg = entry.get("background", "inherit")
            bold = "bold" if entry.get("bold") else "normal"
            lines.append(f"  {priority:5} → fg={fg}, bg={bg}, {bold}")
        # Join the lines with newline characters to produce the final output.
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Module-level helper for quick instantiation (optional)
    # -----------------------------------------------------------------------

    def get_styler() -> "TerminalStyler":
        """Factory function returning a freshly configured TerminalStyler."""
        # Create and return a new instance of the styler.
        return TerminalStyler()