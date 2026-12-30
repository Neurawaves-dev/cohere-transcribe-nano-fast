"""Terminal instrument cluster. Display only: never extrapolate engine telemetry."""
from __future__ import annotations

import math

from rich.text import Text
from textual.theme import Theme
from textual.widget import Widget


STUDIO_THEMES = {
    "tokyo-night": Theme(
        name="nano-tokyo-night", background="#16161e", surface="#1a1b26", panel="#24283b",
        foreground="#d5ddf5", primary="#7aa2f7", secondary="#bb9af7", accent="#7dcfff",
        success="#9ece6a", warning="#e0af68", error="#f7768e",
    ),
    "matrix": Theme(
        name="nano-matrix", background="#060e0a", surface="#0c1811", panel="#15261b",
        foreground="#def9e4", primary="#58e582", secondary="#9debaf", accent="#76f7bb",
        success="#98ee95", warning="#f2cd78", error="#ff9e98",
    ),
    "chatgpt-dark": Theme(
        name="nano-chatgpt-dark", background="#171717", surface="#202020", panel="#2b2b2b",
        foreground="#f0efec", primary="#96dfc9", secondary="#dad8d2", accent="#9cd8e2",
        success="#9bdfba", warning="#e4c38a", error="#f4a4a4",
    ),
}
THEME_LABELS = {"tokyo-night": "Tokyo Night", "matrix": "Matrix", "chatgpt-dark": "ChatGPT Dark"}
REFERENCE = 343
BASE_SCALE = 400


def speed_label(rate: float) -> str:
    if not math.isfinite(rate) or rate <= 0:
        return "—"
    # Scientific notation leaves room for the units even with malformed telemetry.
    return (f"{rate:.1f}" if rate < 10_000 else f"{rate:.2g}") + "×"


def gauge_scale(rate: float) -> float:
    """A 0–400× dial which doubles its range as necessary; no overflow loops."""
    if not math.isfinite(rate) or rate <= BASE_SCALE:
        return BASE_SCALE
    # Use a power-of-two multiplier; saturate at the actual rate near float max.
    try:
        return math.ldexp(float(BASE_SCALE), math.ceil(math.log2(rate / BASE_SCALE)))
    except OverflowError:
        return rate


class Speedometer(Widget):
    """A segmented digital tachometer with a numerical reading and a reference tick."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.engine = self.wall = 0.0
        self.tooltip = ("RTFx = audio seconds / elapsed seconds; higher is faster. The dial shows "
                        "engine speed. Wall includes startup and transport. The 343× tick is a "
                        "visual reference, not a benchmark or physical speed.")

    def set_rates(self, engine: float, wall: float) -> None:
        rates = tuple(r if math.isfinite(r) and r > 0 else 0.0 for r in (engine, wall))
        if rates != (self.engine, self.wall):
            self.engine, self.wall = rates
            self.refresh()

    def render(self) -> Text:
        theme = self.app.current_theme
        base, bright = theme.foreground or "white", theme.primary
        accent = theme.accent or bright
        width = max(1, self.content_size.width)
        scale = gauge_scale(self.engine)
        text = Text(no_wrap=True, overflow="crop")
        text.append("ENGINE ", style=base)
        text.append(speed_label(self.engine), style=f"bold {bright}")
        text.append("  /  WALL ", style=base)
        text.append(speed_label(self.wall), style=f"bold {accent}")
        text.append("\n")
        # One glyph per cell. The dotted portion is unfilled, even without color.
        last = width - 1
        filled = min(width, max(1, round(self.engine / scale * width))) if self.engine else 0
        ref = round(REFERENCE / scale * last)
        ramp = "▁▂▃▄▅▆▇█"
        for col in range(width):
            if col == ref:
                text.append("┆", style=theme.warning or base)
            elif col < filled:
                text.append(ramp[min(7, col * 8 // width)], style=f"bold {bright}")
            else:
                text.append("·", style=theme.secondary or base)
        end = f"{scale:g}×"
        legend = f"0  ┆ {REFERENCE}× ref"
        text.append("\n" + legend + " " * max(1, width - len(legend) - len(end)) + end, style=base)
        return text
