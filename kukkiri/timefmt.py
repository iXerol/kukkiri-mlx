from __future__ import annotations


def hms(seconds: float, decimals: int = 0) -> str:
    """Format a duration or position as h:mm:ss (hours are not capped at 24)."""
    seconds = max(0.0, float(seconds))
    if decimals:
        scale = 10 ** decimals
        whole, frac = divmod(int(round(seconds * scale)), scale)
        return f"{whole // 3600}:{whole // 60 % 60:02d}:{whole % 60:02d}.{frac:0{decimals}d}"
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"
