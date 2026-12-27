"""Centralized B+ color tokens (Muted Earth x Muted Blue — Balanced) for the GUI."""

# Base palette (Warm Archival Linen)
CANVAS = "#F6F5F1"
SURFACE = "#FFFFFF"
BAND = "#ECEAE3"

BORDER = "#D5D2C8"
BORDER_STRONG = "#B8B4A7"

TEXT_PRIMARY = "#1C1C19"
TEXT_SECONDARY = "#57564E"

ZERO_CELL = "#ECEBE5"

# Primary action — Muted Terracotta
ACCENT = "#9A4A2E"
ACCENT_HOVER = "#7F3B23"

# Informational — Muted Blue
INFO = "#647F96"
INFO_STRONG = "#5F788E"
INFO_SOFT = "#EDF2F6"
INFO_BORDER = "#C5D4E0"

# Result A^T / Transpose — Slate Blue
SLATE_BLUE = "#4E5D6C"
TRANSPOSE_SOFT = "#EDF2F6"
TRANSPOSE_BORDER = "#C3CFD9"

# Semantic states
SUCCESS = "#2E6041"
SUCCESS_SOFT = "#ECF5EF"

ERROR = "#B91C1C"
ERROR_SOFT = "#FDF2F2"

WARNING = "#8F4B1E"
WARNING_SOFT = "#FBF4EE"

# Simple cross-platform font defaults
FONT_FAMILY = "TkDefaultFont"
FONT_MONO = "TkFixedFont"


def nonzero_color(is_transpose: bool = False) -> str:
    """Return the nonzero marker color for Input A (Terracotta) or Result A^T (Slate Blue)."""
    return SLATE_BLUE if is_transpose else ACCENT
