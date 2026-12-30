#!/usr/bin/env python3
"""Render the README animation from the real Nano Studio widgets, offscreen.

Requirements: the optional Studio environment, Pillow, Fontconfig and rsvg-convert.
Example: .venv/tui/bin/python scripts/render-studio-demo.py
No audio, model, GPU, native process, desktop recording, or network is used.
Every frame contains a disclosure: all transcript and performance data are synthetic.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.pop("NO_COLOR", None)
os.environ["TERM"] = "xterm-256color"
os.environ["COLORTERM"] = "truecolor"

from PIL import Image, ImageDraw, ImageFont
from textual.widgets import Static, TextArea

from cohere_nano_fast.tui import LiveProgress, NanoStudio, Result

TRANSCRIPT = (
    "This is a synthetic preview of Nano Studio.",
    "The interface receives completed audio chunks from the native engine.",
    "The audio progress bar follows observed chunk boundaries.",
    "Engine throughput and full request throughput are displayed separately.",
    "Switch themes without restarting your transcription session.",
    "Export the final transcript, word timestamps, or your session notes.",
)
NATIVE_TIMES = (0.18, 0.32, 0.43, 0.52, 0.60, 0.67)
CHUNK_SECONDS = 20.0
TOTAL_SECONDS = CHUNK_SECONDS * len(TRANSCRIPT)


def render_svg(svg: str) -> Image.Image:
    # Remove Rich's optional external font URLs. Use the local monospaced font
    # and preserve spacing so the animation can be rebuilt without network access.
    svg = re.sub(r"@font-face\s*\{[^}]*\}", "", svg)
    svg = svg.replace("<svg class=", '<svg xml:space="preserve" class=', 1)
    result = subprocess.run(["rsvg-convert", "--width", "1050"],
                            input=svg.encode(), stdout=subprocess.PIPE, check=True)
    with Image.open(io.BytesIO(result.stdout)) as frame:
        # Remove Rich's generic window-title decoration. The README card frames
        # the actual terminal area itself without modifying any terminal content.
        return frame.convert("RGB").crop((2, 29, frame.width - 2, frame.height - 2))


def local_font(pattern: str, size: int) -> ImageFont.FreeTypeFont:
    font = subprocess.run(["fc-match", "-f", "%{file}", pattern],
                          stdout=subprocess.PIPE, text=True, check=True).stdout
    return ImageFont.truetype(font, size)


def decorate(terminal: Image.Image) -> Image.Image:
    """README presentation card; labels outside the screen are not UI controls."""
    margin, top, bottom = 28, 120, 58
    width, height = terminal.width + margin * 2, terminal.height + top + bottom
    card = Image.new("RGB", (width, height), "#0d111c")
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=18,
                           fill="#111827", outline="#344256", width=2)
    draw.rounded_rectangle((margin, 20, margin + 5, 99), radius=3, fill="#7aa2f7")
    draw.text((margin + 18, 18), "NEURAWAVES  /  COHERE NANO",
              font=local_font("monospace:style=Bold", 13), fill="#a9bad4")
    draw.text((margin + 16, 35), "Nano Studio", font=local_font("sans-serif:style=Bold", 40),
              fill="#eef3ff")
    draw.text((margin + 18, 87), "Audio progress  /  RTFx tachometer  /  Streaming text",
              font=local_font("sans-serif", 17), fill="#bdcde4")
    pill = "SYNTHETIC DEMO"
    pill_font = local_font("monospace:style=Bold", 14)
    pill_w = int(draw.textlength(pill, font=pill_font)) + 28
    pill_x = width - margin - pill_w
    draw.rounded_rectangle((pill_x, 34, width - margin, 68), radius=12,
                           fill="#30291f", outline="#bb9259", width=1)
    draw.text((pill_x + 14, 43), pill, font=pill_font, fill="#ffda98")
    # Rounded, one-pixel bezel around the original TUI render.
    box = (margin - 1, top - 1, width - margin + 1, top + terminal.height + 1)
    draw.rounded_rectangle(box, radius=12, fill="#090d16", outline="#40516d", width=1)
    mask = Image.new("L", terminal.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, terminal.width - 1, terminal.height - 1),
                                         radius=10, fill=255)
    card.paste(terminal, (margin, top), mask)
    footer = top + terminal.height + 16
    draw.text((margin, footer), "PROGRAMMATIC UI CAPTURE",
              font=local_font("monospace:style=Bold", 13), fill="#9bb8ef")
    note = "Synthetic transcript and telemetry · not a benchmark"
    note_font = local_font("sans-serif", 15)
    draw.text((width - margin - draw.textlength(note, font=note_font), footer - 1),
              note, font=note_font, fill="#c3cddd")
    return card


async def capture() -> tuple[list[Image.Image], list[int]]:
    frames, durations = [], []
    app = NanoStudio(ROOT, Path("synthetic-demo.wav"), "cuda_q8", "tokyo-night")
    async with app.run_test(size=(88, 26)) as pilot:
        await pilot.pause(.1)
        app.query_one("#brand", Static).update("NANO STUDIO  /  SYNTHETIC DEMO")
        app.query_one("#tagline", Static).update("SYNTHETIC DATA  /  NO INFERENCE")

        async def frame(duration: int) -> None:
            app.refresh_bindings()
            await pilot.pause(.12)
            frames.append(decorate(render_svg(app.export_screenshot(title="Nano Studio · synthetic demo"))))
            durations.append(duration)

        app.live = LiveProgress("demo-request", "en", "boundary")
        app.busy = True
        app.progress_supported = True
        app.toggle_busy(True)
        app.action_focus_results()
        app.query_one("#transcript", TextArea).focus()
        for i, (part, native_s) in enumerate(zip(TRANSCRIPT, NATIVE_TIMES), 1):
            processed = i * CHUNK_SECONDS
            # Simulated sample clocks, not a recorded benchmark.
            app.started_at = time.monotonic() - (native_s + .16)
            accepted = app.apply_progress({
                "protocol": "nano-progress-v1",
                "phase": "chunk_ready",
                "request_id": "demo-request",
                "chunk_index": i,
                "chunk_count": len(TRANSCRIPT),
                "chunk_start_s": processed - CHUNK_SECONDS,
                "chunk_end_s": processed,
                "audio_total_s": TOTAL_SECONDS,
                "audio_processed_s": processed,
                "native_elapsed_s": native_s,
                "text": part,
            })
            if not accepted:
                raise RuntimeError("The studio rejected a synthetic progress event.")
            app.tick()
            await frame(850)

        # Display the final-alignment state distinctly from the decoded-audio bar.
        app.started_at = time.monotonic() - .90
        app.apply_progress({
            "protocol": "nano-progress-v1", "phase": "alignment",
            "request_id": "demo-request", "chunk_index": len(TRANSCRIPT),
            "chunk_count": len(TRANSCRIPT), "audio_total_s": TOTAL_SECONDS,
            "audio_processed_s": TOTAL_SECONDS, "native_elapsed_s": .74,
        })
        app.tick()
        await frame(700)

        # The synthetic final response uses the same rendering path as a real result.
        words = []
        for i, part in enumerate(TRANSCRIPT):
            for j, word in enumerate(part.split()):
                start = i * CHUNK_SECONDS + .4 + .3 * j
                words.append({"text": word, "timestamp": [start, start + .2]})
        app.result = Result({
            "text": " ".join(TRANSCRIPT), "input": "synthetic-demo.wav",
            "audio_seconds": TOTAL_SECONDS, "audio_chunks": len(TRANSCRIPT),
            "chunks": words, "inference_s": .79, "device": "cuda",
            "effective_device": "cuda", "weights": "synthetic",
        }, wall=.98, warm=True)
        app.busy = False
        app.show_result(app.result)
        app.toggle_busy(False)
        await frame(1500)
        app.action_cycle_theme()
        await frame(1200)
        app.action_cycle_theme()
        await frame(1200)
    return frames, durations


def write_gif(frames: list[Image.Image], durations: list[int], path: Path) -> None:
    # Per-frame adaptive palettes preserve the low-contrast color gradients and
    # tiny, antialiased terminal glyphs even when switching between all themes.
    indexed = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                          dither=Image.Dither.NONE) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=durations,
                    loop=0, optimize=True, disposal=1)
    # A crisp static poster for viewers whose browsers disable animations.
    poster = path.with_suffix(".png")
    frames[3].save(poster, optimize=True)
    with Image.open(path) as gif:
        print(f"{path}: {gif.size[0]}×{gif.size[1]}, {gif.n_frames} frames, "
              f"{sum(durations)/1000:.2f} s, {path.stat().st_size:,} bytes")
    print(f"{poster}: {poster.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets/nano-studio-demo.gif")
    args = parser.parse_args()
    write_gif(*asyncio.run(capture()), args.output)
