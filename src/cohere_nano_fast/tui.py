"""A local Textual studio for the native Nano JSONL engine.

All inference and exports stay on this machine. UI timers are request wall
clock measurements; the native CLI reports its own stage/inference timing.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .studio_instruments import STUDIO_THEMES, THEME_LABELS, Speedometer

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.screen import ModalScreen
from textual.widgets import (
    Button, Collapsible, DataTable, DirectoryTree, Footer, Input, Label,
    ProgressBar, RichLog, Select, Static, TabbedContent, TabPane, TextArea,
)

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".oga", ".mp3", ".aiff", ".aif", ".au", ".caf", ".m4a"}
LANGUAGES = [
    ("Auto detect", "auto"), ("English", "en"), ("العربية · Arabic", "ar"),
    ("Français", "fr"), ("Deutsch", "de"), ("Español", "es"),
    ("Italiano", "it"), ("Ελληνικά · Greek", "el"), ("日本語 · Japanese", "ja"),
    ("한국어 · Korean", "ko"), ("Nederlands", "nl"), ("Polski", "pl"),
    ("Português", "pt"), ("Tiếng Việt", "vi"), ("中文 · Chinese", "zh"),
]
PROFILES = [
    ("CUDA · packed Q8 (fast)", "cuda_q8"), ("CPU · native", "cpu"),
    ("CUDA · checkpoint", "cuda"), ("Vulkan · native", "vulkan"),
]
MODES = [("Verbatim · all words", "verbatim"), ("Clean · omit fillers", "clean")]
TIMINGS = [("Boundary · precise words", "boundary"), ("CTC · anchor timing", "ctc"), ("None · text only", "none")]
EXPORTS = [("Text (.txt)", "txt"), ("Timed subtitles (.srt)", "srt"),
           ("Full results (.json)", "json"), ("Session notes (.md)", "md")]
MODEL_NAME = "cohere-transcribe-2.0-nano"
DEMO_NAME = "en_us-1852__row_000300.wav"
CONTROL_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*\x07)|[\x00-\x08\x0b-\x1f\x7f]")
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
PROGRESS_PREFIX = "NANO_PROGRESS "
PHASES = {
    "start": ("STARTING", "Starting local request"),
    "load": ("LOADING", "Loading model weights"),
    "ready": ("READY", "Native engine ready"),
    "read": ("READING", "Reading and splitting audio"),
    "audio_ready": ("READING", "Audio decoded and split"),
    "features": ("FEATURES", "Audio feature extraction"),
    "features_encoder": ("ENCODING", "GPU features + encoder"),
    "encoder": ("ENCODING", "Acoustic encoder"),
    "decoder": ("DECODING", "Speech-to-text decoder"),
    "chunk_ready": ("STREAMING", "Decoded chunk ready"),
    "alignment": ("ALIGNING", "Final word timestamp alignment"),
    "output": ("OUTPUT", "Assembling final result"),
    "complete": ("COMPLETE", "Final result received"),
}


@dataclass(frozen=True)
class EngineConfig:
    binary: Path
    model: Path
    device: str
    threads: int
    pack: Path | None = None

    def command(self, progress: bool = False) -> list[str]:
        cmd = [str(self.binary), "--model", str(self.model), "--device", self.device,
               "--threads", str(self.threads)]
        if self.pack is not None:
            cmd += ["--cuda-q8", str(self.pack)]
        return [*cmd, "--jsonl", *(["--progress"] if progress else [])]


@dataclass(frozen=True)
class Job:
    engine: EngineConfig
    audio: Path
    language: str
    mode: str
    timing: str

    def request(self, request_id: str | None = None) -> dict:
        payload = {"audio": str(self.audio), "language": self.language,
                   "mode": self.mode, "timing": self.timing}
        if request_id is not None:
            payload["progress_id"] = request_id
        return payload


@dataclass(frozen=True)
class Result:
    payload: dict
    wall: float
    warm: bool

    @property
    def rtf(self) -> float:
        audio = finite_number(self.payload.get("audio_seconds"))
        seconds = finite_number(self.payload.get("inference_s"))
        return audio / seconds if seconds > 0 else 0.0


def finite_number(value: object) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        n = float(value)  # type: ignore[arg-type]
        return n if math.isfinite(n) and n >= 0 else 0.0
    except (ValueError, TypeError, OverflowError):
        return 0.0


@dataclass
class LiveProgress:
    """Per-request state; no interpolation between observed chunk boundaries."""
    request_id: str
    language: str
    timing: str
    phase: str = "start"
    total: float | None = None
    processed: float = 0.0
    index: int = 0
    count: int = 0
    chunk_start: float = 0.0
    chunk_end: float = 0.0
    finished_chunks: int = 0
    native_elapsed: float = 0.0
    partials: list[str] = field(default_factory=list)
    # Audio seconds, native request seconds, UI request wall seconds on receipt.
    samples: list[tuple[float, float, float]] = field(default_factory=list)

    def accept(self, event: dict, wall: float) -> bool:
        phase = event.get("phase")
        if not isinstance(phase, str) or phase not in PHASES:
            return False
        if phase in {"load", "ready"} and "request_id" not in event:
            if self.phase not in {"start", "load", "ready"}:
                return False
            self.phase = phase
            return True
        if event.get("request_id") != self.request_id or phase in {"start", "complete", "load", "ready"}:
            return False
        native_elapsed = finite_number(event.get("native_elapsed_s"))
        if native_elapsed < self.native_elapsed:
            return False
        total = finite_number(event.get("audio_total_s"))
        processed = finite_number(event.get("audio_processed_s"))
        count = int(finite_number(event.get("chunk_count")))
        index = int(finite_number(event.get("chunk_index")))
        if (processed < self.processed or (total and processed > total + 1e-6)
                or (count and not 0 <= index <= count)):
            return False
        if self.total is not None and total and abs(total - self.total) > 1e-6:
            return False
        if phase == "chunk_ready" and index <= self.finished_chunks:
            return False
        if total > 0:
            self.total = total
        self.phase, self.native_elapsed = phase, native_elapsed
        self.processed, self.count, self.index = processed, count, index
        self.chunk_start = finite_number(event.get("chunk_start_s"))
        self.chunk_end = finite_number(event.get("chunk_end_s"))
        if phase == "chunk_ready":
            self.finished_chunks = index
            text = event.get("text")
            if isinstance(text, str) and text:
                self.partials.append(text)
            self.samples.append((processed, native_elapsed, wall))
            # At most three recent inter-chunk intervals; no unbounded history.
            self.samples = self.samples[-4:]
        return True

    @property
    def partial_text(self) -> str:
        return ("" if self.language in {"ja", "zh"} else " ").join(self.partials)

    @property
    def engine_rate(self) -> float:
        if not self.samples:
            return 0.0
        first = self.samples[0] if len(self.samples) >= 2 else (0., 0., 0.)
        last = self.samples[-1]
        delta = last[1] - first[1]
        return (last[0] - first[0]) / delta if delta > 0 else 0.0

    @property
    def wall_rate(self) -> float:
        # End-to-end average includes cold load and transport, as observed at the
        # last completed chunk. It never grows from merely animating the bar.
        return self.samples[-1][0] / self.samples[-1][2] if self.samples and self.samples[-1][2] > 0 else 0.0

    @property
    def decode_eta(self) -> float | None:
        if len(self.samples) < 2 or self.total is None or self.processed >= self.total or self.engine_rate <= 0:
            return None
        return (self.total - self.processed) / self.engine_rate


def duration_clock(seconds: float) -> str:
    value = max(0, round(seconds * 10))
    mins, deci = divmod(value, 600)
    sec, tenth = divmod(deci, 10)
    if mins >= 60:
        hrs, mins = divmod(mins, 60)
        return f"{hrs:02}:{mins:02}:{sec:02}.{tenth}"
    return f"{mins:02}:{sec:02}.{tenth}"


def clean_terminal(value: object) -> str:
    return CONTROL_RE.sub("", str(value))


def device_summary(payload: dict) -> tuple[str, bool]:
    """A requested GPU isn't proof a legacy binary actually ran on it."""
    requested = clean_terminal(payload.get("device") or "unknown")
    effective = payload.get("effective_device")
    if not isinstance(effective, str) or not effective.strip():
        return f"Requested: {requested} · effective backend unreported", False
    effective = clean_terminal(effective.strip())
    fallback = requested.casefold() not in {effective.casefold(), "auto", "unknown"}
    return (f"Requested: {requested} · effective: {effective}" + (" (fallback)" if fallback else ""), fallback)


def srt_time(value: float) -> str:
    ms = max(0, round(value * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    sec, ms = divmod(ms, 1_000)
    return f"{h:02}:{m:02}:{sec:02},{ms:03}"


def timestamp_text(value: object) -> str:
    return srt_time(finite_number(value)).replace(",", ".")


def result_words(payload: dict) -> list[tuple[str, float, float]]:
    words = []
    for item in payload.get("chunks", []):
        if not isinstance(item, dict):
            continue
        times = item.get("timestamp")
        if not isinstance(times, (tuple, list)) or len(times) != 2:
            continue
        if not all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in times):
            continue
        start, end = times
        if 0 <= start <= end:
            words.append((str(item.get("text", "")), float(start), float(end)))
    return words


def make_srt(words: list[tuple[str, float, float]]) -> str:
    """Group native words into readable cues, keeping their actual bounds."""
    if not words:
        raise ValueError("No valid timestamps; select Boundary or CTC timing first.")
    cues, group = [], []
    for word in words:
        if group and (len(group) >= 8 or word[2] - group[0][1] > 4.0
                      or word[1] - group[-1][2] > 0.7
                      or sum(len(x[0]) + 1 for x in group) + len(word[0]) > 64):
            cues.append(group)
            group = []
        group.append(word)
    if group:
        cues.append(group)
    out = []
    for i, cue in enumerate(cues, 1):
        # Individual CJK units are emitted by the native aligner for Chinese/Japanese.
        glue = "" if all(len(w[0]) == 1 and "\u3000" <= w[0] <= "\uffef" for w in cue) else " "
        label = glue.join(w[0] for w in cue).strip()
        out.append(f"{i}\n{srt_time(cue[0][1])} --> {srt_time(cue[-1][2])}\n{label}")
    return "\n\n".join(out) + "\n"


def export_result(result: Result, path: Path, kind: str, notes: str = "") -> Path:
    """Export locally, never overwriting an existing file."""
    payload = result.payload
    if kind == "txt":
        data = str(payload.get("text", "")) + "\n"
    elif kind == "srt":
        data = make_srt(result_words(payload))
    elif kind == "json":
        data = json.dumps({"engine_result": payload, "request_wall_s": result.wall,
                           "resident_warm": result.warm, "measured_rtfx": result.rtf},
                          ensure_ascii=False, indent=2) + "\n"
    elif kind == "md":
        data = (f"# Nano transcription session\n\n"
                f"- Source: {Path(str(payload.get('input', 'audio'))).name}\n"
                f"- Device: {payload.get('device', 'unknown')}\n"
                f"- Audio: {finite_number(payload.get('audio_seconds')):.2f} s\n"
                f"- Engine speed: {result.rtf:.2f}× realtime\n\n"
                f"## Transcript\n\n{payload.get('text', '')}\n\n## Notes / brainstorm\n\n{notes}\n")
    else:
        raise ValueError("Unknown export format.")
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(1, 1000):
        dest = path if i == 1 else path.with_name(f"{path.stem}-{i}{path.suffix}")
        try:
            with dest.open("x", encoding="utf-8") as f:
                f.write(data)
            return dest
        except FileExistsError:
            continue
    raise ValueError("Too many files with this name; choose another export folder.")


class AudioTree(DirectoryTree):
    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        return (p for p in paths if not p.name.startswith(".") and
                (p.is_dir() or p.suffix.lower() in AUDIO_EXTENSIONS))


class AudioPicker(ModalScreen[Path | None]):
    BINDINGS = [Binding("escape", "cancel", "Close")]
    CSS = """
    AudioPicker { align: center middle; background: $background 80%; }
    #picker { width: 90%; height: 85%; max-width: 110; border: round $primary;
              background: $surface; padding: 1 2; }
    #picker-title { text-style: bold; color: $primary; height: 2; }
    #picker-root { height: 3; }
    #picker-tree { height: 1fr; border: solid $panel-lighten-2; margin: 1 0; }
    #picker-actions { height: 3; }
    #picker-actions Button { margin-right: 1; }
    """
    def __init__(self, root: Path):
        super().__init__()
        self.root = root if root.is_dir() else root.parent
        if not self.root.is_dir():
            self.root = Path.home()

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Label("SELECT AN AUDIO FILE  /  local disk", id="picker-title")
            with Horizontal(id="picker-root"):
                yield Input(str(self.root), id="browse-root")
                yield Button("Go", id="browse-go", variant="primary")
                yield Button("Up", id="browse-up")
            yield AudioTree(self.root, id="picker-tree")
            with Horizontal(id="picker-actions"):
                yield Button("Cancel · Esc", id="browse-cancel")
                yield Label("Open folders · select a file to use it")
    
    def go(self, root: Path) -> None:
        if not root.is_dir():
            self.notify("That directory does not exist.", severity="error")
            return
        self.root = root
        self.query_one("#browse-root", Input).value = str(root)
        self.query_one("#picker-tree", AudioTree).path = root

    @on(Button.Pressed, "#browse-go")
    def browse_go(self) -> None:
        self.go(Path(self.query_one("#browse-root", Input).value).expanduser())

    @on(Input.Submitted, "#browse-root")
    def submit_root(self) -> None:
        self.browse_go()

    @on(Button.Pressed, "#browse-up")
    def browse_up(self) -> None:
        self.go(self.root.parent)

    @on(Button.Pressed, "#browse-cancel")
    def browse_cancel(self) -> None:
        self.dismiss(None)

    @on(DirectoryTree.FileSelected)
    def select_file(self, event: DirectoryTree.FileSelected) -> None:
        if event.path.is_file():
            self.dismiss(event.path.resolve())

    def action_cancel(self) -> None:
        self.dismiss(None)


class NanoStudio(App[None]):
    TITLE = "NeuraWaves · Nano Studio"
    SUB_TITLE = "Local speech-to-text"
    BINDINGS = [
        Binding("ctrl+r", "transcribe", "Run", priority=True),
        Binding("ctrl+t", "cycle_theme", "Theme", priority=True),
        Binding("ctrl+o", "browse", "Browse", priority=True),
        Binding("ctrl+x", "cancel_job", "Stop", priority=True),
        Binding("ctrl+e", "export", "Export", priority=True),
        Binding("ctrl+u", "unload", "Unload", priority=True),
        Binding("ctrl+q", "quit_studio", "Quit", priority=True),
        Binding("ctrl+f", "focus_results", "Focus", priority=True),
    ]
    CSS = """
    Screen { background: $background; color: $foreground; }
    #banner { height: 3; background: $panel; border-bottom: solid $panel-lighten-2; padding: 0 2; }
    #identity { width: 1fr; }
    #theme-control, #compact-stop { width: auto; height: 1; min-width: 1; border: none; padding: 0 1; }
    #theme-control { color: $primary; background: $surface; }
    #theme-control:focus { text-style: bold reverse; }
    #compact-stop { display: none; margin-left: 1; }
    .compact.busy-view #compact-stop { display: block; }
    #brand { color: $primary; text-style: bold; height: 1; }
    #tagline { color: $foreground 85%; height: 1; }
    #workspace { height: 1fr; padding: 1 1 0 1; }
    #controls { width: 40; height: 1fr; border: round $panel-lighten-2; background: $surface; padding: 0 1; margin-right: 1; }
    #results { width: 1fr; height: 1fr; }
    #settings { height: 1fr; }
    .section { height: 2; padding-top: 0; color: $primary; text-style: bold; }
    .field { color: $foreground 85%; height: 1; }
    Input { height: 3; border: tall $panel-lighten-3; background: $background; color: $foreground; }
    Input:focus { border: tall $primary; }
    Select { height: 3; background: $background; }
    .two-buttons { height: 3; margin-top: 0; }
    .two-buttons Button { width: 1fr; margin-right: 1; min-width: 10; }
    Button { min-width: 8; height: 3; }
    Button.-primary { background: $primary; color: $background; }
    Button.-success { background: $primary; color: $background; }
    Button.-error { background: $error; color: $background; }
    #advanced { background: $surface; border: none; margin-top: 1; }
    #hint { color: $foreground 85%; height: auto; padding-bottom: 1; }
    #metrics { height: 5; }
    .metric { width: 1fr; border: round $panel-lighten-2; background: $panel; padding: 0 1; margin-right: 1; }
    #metric-status { width: 16; }
    #metric-elapsed { width: 14; }
    #tach { width: 1fr; padding: 0 1; border: round $primary; background: $panel; color: $foreground; }
    #state-line { border: round $panel-lighten-2; padding: 0 1; height: 3; background: $surface; }
    #live-panel { height: 7; border: round $panel-lighten-2; background: $surface; padding: 0 1; margin-top: 1; }
    #timeline { height: 1; color: $primary; text-style: bold; }
    #progress { height: 1; width: 1fr; }
    ProgressBar > Bar { width: 1fr; }
    Bar > .bar--bar { color: $primary; background: $panel-lighten-2; }
    Bar > .bar--indeterminate { color: $accent; }
    Bar > .bar--complete { color: $primary; }
    #stage-line { height: 1; color: $foreground; }
    #stage-track { height: 1; }
    #eta-line { height: 1; color: $foreground 85%; }
    #tabs { height: 1fr; border: round $panel-lighten-2; background: $surface; margin-top: 1; }
    #transcript, #notes { height: 1fr; background: $background; color: $foreground; border: none; }
    #word-table { height: 1fr; }
    #diagnostics { height: 1fr; padding: 0 1; }
    #export-bar { height: 3; margin-top: 1; }
    #export-format { width: 1fr; margin-right: 1; }
    #do-export, #copy { width: 13; margin-right: 1; }
    Footer { background: $panel; color: $foreground; }
    .focus-view #controls { display: none; }
    .compact #banner { height: 2; border-bottom: none; }
    .compact #workspace { padding: 0; }
    .compact #metrics { height: 5; }
    .compact #controls { width: 27; }
    .compact .two-buttons Button { min-width: 7; margin-right: 0; }
    .compact.busy-view #export-bar { display: none; }
    .compact #state-line { display: none; }
    .compact #metric-status { display: none; }
    .compact #metric-elapsed { width: 11; padding: 0; }
    .compact #tach { padding: 0 1; }
    .compact.busy-view #controls { display: none; }
    .compact #controls .section { height: 1; }
    .compact #live-panel { height: 6; margin-top: 0; }
    .compact #stage-track { display: none; }
    .compact #tabs { margin-top: 0; }
    .compact #export-bar { margin-top: 0; }
    .compact #do-export, .compact #copy { width: 9; margin-right: 0; }
    .compact #hint { display: none; }
    .narrow #workspace { layout: vertical; }
    .narrow #controls { width: 1fr; height: 8; margin-right: 0; }
    .narrow #controls .section { height: 1; }
    .narrow #results { width: 1fr; height: 1fr; }
    """

    def __init__(self, root: Path, initial_audio: Path | None = None, initial_profile: str | None = None,
                 initial_theme: str = "tokyo-night"):
        super().__init__()
        for theme in STUDIO_THEMES.values():
            self.register_theme(theme)
        self.theme = STUDIO_THEMES[initial_theme].name
        self.root = root.resolve()
        self.fixture_dir = self.root / "models" / MODEL_NAME / "tests" / "audio"
        self.last_dir = self.fixture_dir if self.fixture_dir.is_dir() else self.root
        self.initial_audio = initial_audio
        self.profile = initial_profile or ("cuda_q8" if (self.root / "build/nano-q8/nano").is_file()
                                            and (self.root / "build/nano-q8/nano-q8.safetensors").is_file()
                                            else "cpu")
        self.proc: asyncio.subprocess.Process | None = None
        self.engine_config: EngineConfig | None = None
        self.stderr_task: asyncio.Task | None = None
        self.requests = 0
        self.job_task: asyncio.Task | None = None
        self.result: Result | None = None
        self.busy = False
        self.cancelled = False
        self.shutting_down = False
        self.started_at = 0.0
        self.status = "READY"
        self._stderr_tail: list[str] = []
        self.live: LiveProgress | None = None
        self.progress_supported = False
        self.request_serial = 0
        self._progress_dirty = False
        self._rendered_partials = 0
        self._last_metric: dict[str, tuple[str, str, str]] = {}

    def profile_paths(self, profile: str) -> tuple[Path, Path, str]:
        builds = {
            "cuda_q8": ["nano-q8"], "cpu": ["nano", "nano-cpu-throughput"],
            "cuda": ["nano-cuda"], "vulkan": ["nano-vulkan"],
        }[profile]
        candidates = [self.root / "build" / b / "nano" for b in builds]
        binary = next((p for p in candidates if p.is_file()), candidates[0])
        model = self.root / "models" / MODEL_NAME
        pack = str(self.root / "build/nano-q8/nano-q8.safetensors") if profile == "cuda_q8" else ""
        return binary, model, pack

    def compose(self) -> ComposeResult:
        binary, model, pack = self.profile_paths(self.profile)
        with Horizontal(id="banner"):
            with Vertical(id="identity"):
                yield Static("NEURAWAVES  /  NANO STUDIO", id="brand")
                yield Static("COHERE NANO   /   LOCAL ASR   /   BATCH 1", id="tagline")
            yield Button("Theme", id="theme-control", compact=True, action="app.cycle_theme",
                         tooltip="Cycle terminal palette (Ctrl+T)")
            yield Button("■ Stop", id="compact-stop", variant="error", compact=True,
                         action="app.cancel_job", tooltip="Stop this request (Ctrl+X)")
        with Horizontal(id="workspace"):
            with Vertical(id="controls"):
                with VerticalScroll(id="settings"):
                    yield Label("01  AUDIO SOURCE", classes="section")
                    yield Input(str(self.initial_audio or ""), placeholder="Enter an audio path…", id="audio")
                    with Horizontal(classes="two-buttons"):
                        yield Button("Browse", id="browse")
                        yield Button("Demo file", id="demo")
                    yield Label("02  INFERENCE CONFIGURATION", classes="section")
                    yield Label("ENGINE / BACKEND", classes="field")
                    yield Select(PROFILES, value=self.profile, allow_blank=False, id="profile")
                    yield Label("SPOKEN LANGUAGE", classes="field")
                    yield Select(LANGUAGES, value="en" if self.initial_audio and self.initial_audio.name == DEMO_NAME else "auto", allow_blank=False, id="language")
                    yield Label("TRANSCRIPT MODE", classes="field")
                    yield Select(MODES, value="verbatim", allow_blank=False, id="mode")
                    yield Label("WORD TIMING", classes="field")
                    yield Select(TIMINGS, value="boundary", allow_blank=False, id="timing")
                    yield Collapsible(
                        Label("Native executable", classes="field"), Input(str(binary), id="binary"),
                        Label("Model assets directory", classes="field"), Input(str(model), id="model"),
                        Label("Q8 pack (CUDA Q8 only)", classes="field"), Input(pack, id="pack"),
                        Label("Host threads (1–64)", classes="field"), Input("1", type="integer", id="threads"),
                        Label("Export directory", classes="field"), Input(str(self.root / "outputs" / "tui"), id="output-dir"),
                        title="Advanced / local paths", id="advanced",
                    )
                yield Label("03  TRANSCRIBE", classes="section")
                with Horizontal(classes="two-buttons"):
                    yield Button("▶ Run", id="run", variant="success")
                    yield Button("■ Stop", id="stop", variant="error", disabled=True)
                yield Static("Ctrl+U  ·  Unload resident engine", id="hint")
            with Vertical(id="results"):
                with Horizontal(id="metrics"):
                    yield Static(id="metric-status", classes="metric")
                    yield Static(id="metric-elapsed", classes="metric")
                    yield Speedometer(id="tach")
                yield Static("Choose an audio file to begin. No audio leaves this computer.", id="state-line")
                with Vertical(id="live-panel"):
                    yield Static("AUDIO  — / —  •  no request", id="timeline")
                    yield ProgressBar(total=1, show_percentage=False, show_eta=False, id="progress")
                    yield Static("STAGE  ·  Idle", id="stage-line")
                    yield Static(id="stage-track")
                    yield Static("Text streams after each completed chunk.", id="eta-line")
                with TabbedContent(id="tabs"):
                    with TabPane("Transcript", id="pane-text"):
                        yield TextArea("Ready for a recording.\n\n"
                                       "Select a source, language and timing mode. Run transcription to see "
                                       "a real result and native engine measurements here.",
                                       read_only=True, soft_wrap=True, id="transcript")
                    with TabPane("Word timestamps", id="pane-words"):
                        yield DataTable(zebra_stripes=True, cursor_type="row", id="word-table")
                    with TabPane("Engine details", id="pane-diagnostics"):
                        yield RichLog(markup=False, wrap=True, highlight=False, max_lines=500, id="diagnostics")
                    with TabPane("Notes / brainstorm", id="pane-notes"):
                        yield TextArea(placeholder="Add your own ideas, edits or action items here. Export Session notes to save them with the transcript.",
                                       soft_wrap=True, id="notes")
                with Horizontal(id="export-bar"):
                    yield Select(EXPORTS, value="txt", allow_blank=False, id="export-format")
                    yield Button("Export", id="do-export", variant="primary", disabled=True)
                    yield Button("Copy text", id="copy", disabled=True)
        yield Footer(compact=True, show_command_palette=False)

    def on_mount(self) -> None:
        self.query_one("#word-table", DataTable).add_columns("#", "Start", "End", "Word")
        self.query_one("#tach").border_title = " TACH / RTFx "
        self.query_one("#tabs").border_title = " WORKSPACE "
        self.update_theme_label()
        self.call_after_refresh(self.refresh_bindings)
        self.refresh_dashboard()
        self.refresh_metrics()
        # Idle costs no polling. During a request, ingest every event and limit
        # widget work to 12 frames/s; final, stop and errors bypass this clock.
        self._frame_clock = self.set_interval(1 / 12, self.tick, pause=True)
        self.screen.set_class(self.size.width < 94, "compact")
        self.screen.set_class(self.size.width < 64, "narrow")
        self.query_one("#audio", Input).focus()
        self.log_detail("Ready. Native engine has not been loaded.")
        if self.initial_audio is not None:
            self.set_state("READY", f"Selected {self.initial_audio.name}. Press Ctrl+R to transcribe.")

    def on_resize(self, event: Resize) -> None:
        self.screen.set_class(event.size.width < 94, "compact")
        self.screen.set_class(event.size.width < 64, "narrow")

    def log_detail(self, text: str) -> None:
        with contextlib.suppress(Exception):
            self.query_one("#diagnostics", RichLog).write(clean_terminal(text))

    def update_theme_label(self) -> None:
        name = THEME_LABELS.get(self.theme.removeprefix("nano-"), self.theme)
        self.query_one("#theme-control", Button).label = f"◈  {name.upper()}  /  ^T"
        self.query_one("#tach").refresh()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # A modal owns its keyboard and queries; don't operate on hidden controls.
        if isinstance(self.screen, ModalScreen) and action in {
            "cycle_theme", "transcribe", "browse", "export", "unload", "focus_results",
        }:
            return False
        if ((action in {"transcribe", "browse", "unload"} and self.busy)
                or (action == "cancel_job" and not self.busy)
                or (action == "export" and (self.busy or self.result is None))):
            return None
        return super().check_action(action, parameters)

    def action_cycle_theme(self) -> None:
        names = [theme.name for theme in STUDIO_THEMES.values()]
        index = names.index(self.theme) if self.theme in names else -1
        self.theme = names[(index + 1) % len(names)]
        self.update_theme_label()
        self._last_metric.clear()
        self.refresh_metrics()
        self.refresh_dashboard()

    def metric(self, ident: str, title: str, value: str, color: str) -> None:
        key = (title, value, color)
        if self._last_metric.get(ident) == key:
            return
        self._last_metric[ident] = key
        text = Text(title + "\n", style=self.current_theme.foreground)
        text.append(value, style=f"bold {color}")
        self.query_one(ident, Static).update(text)

    def refresh_metrics(self) -> None:
        elapsed = time.monotonic() - self.started_at if self.busy else self.result.wall if self.result else 0.0
        colors = self.current_theme
        color = colors.success if self.status in {"READY", "COMPLETE", "WARM"} else colors.warning if self.busy else colors.error
        self.metric("#metric-status", "STATUS", self.status, color or colors.primary)
        self.metric("#metric-elapsed", "ELAPSED", f"{elapsed:.2f} s" if self.busy or self.result else "—",
                    colors.foreground or colors.primary)
        if self.result is not None:
            engine_speed = self.result.rtf
            wall_speed = finite_number(self.result.payload.get("audio_seconds")) / self.result.wall if self.result.wall > 0 else 0.0
        elif self.live is not None:
            engine_speed, wall_speed = self.live.engine_rate, self.live.wall_rate
        else:
            engine_speed = wall_speed = 0.0
        self.query_one("#tach", Speedometer).set_rates(engine_speed, wall_speed)

    def refresh_dashboard(self) -> None:
        live = self.live
        bar = self.query_one("#progress", ProgressBar)
        title, stage, note = "AUDIO  — / —  •  no request", "Idle", "Text streams after each completed chunk."
        phase = "start"
        if live is not None:
            phase = live.phase
            if live.total is not None and live.total > 0:
                percent = 100. * live.processed / live.total
                title = (f"AUDIO  {duration_clock(live.processed)} / {duration_clock(live.total)}   "
                         f"{percent:5.1f}%  ·  {live.finished_chunks}/{live.count} chunks")
                bar.update(total=live.total, progress=live.processed)
            else:
                title = "AUDIO  duration not known yet" if self.busy else "AUDIO  duration unavailable"
                bar.update(total=None if self.busy else 1, progress=0)
            stage = PHASES.get(phase, ("", phase))[1]
            if phase in {"features", "features_encoder", "encoder", "decoder"} and live.index:
                stage += f"  ·  segment {live.index}/{live.count}"
            if self.status in {"STOPPED", "ERROR", "STOPPING", "CHECK INPUT"}:
                stage = self.status.title() + " · incomplete request"
                note = "Partial text is not a completed transcription."
            elif self.result is not None:
                stage = "Final transcript received"
                device, fallback = device_summary(self.result.payload)
                note = device if fallback else "FINAL  ·  engine: inference only  /  wall: full request"
            elif phase == "alignment":
                note = "PARTIAL  ·  audio decoded; aligning words…"
            elif phase == "output":
                note = "PARTIAL  ·  awaiting final transcript and timing"
            elif phase == "start" and not self.progress_supported:
                note = "Checking native progress capability…"
            elif not self.progress_supported:
                note = "Legacy engine: no live progress endpoint."
            elif live.decode_eta is not None:
                note = f"PARTIAL  ·  Audio ETA ≈ {live.decode_eta:.2f}s (excl. align)"
            elif live.finished_chunks:
                note = "PARTIAL  ·  RTFx at completed audio boundary"
            else:
                note = "Waiting for first completed segment"
        else:
            bar.update(total=1, progress=0)
        track = Text()
        stages = [("LOAD", {"start", "load", "ready"}), ("READ", {"read", "audio_ready"}),
                  ("FEAT", {"features", "features_encoder"}), ("ENC", {"features_encoder", "encoder"}),
                  ("DEC", {"decoder", "chunk_ready"}), ("ALIGN", {"alignment"}), ("OUT", {"output", "complete"})]
        for label, phases in stages:
            if track:
                track.append("  ›  ", style=self.current_theme.secondary)
            track.append(label, style=f"bold {self.current_theme.primary}" if live is not None and phase in phases else self.current_theme.foreground)
        self.query_one("#timeline", Static).update(Text(title))
        self.query_one("#stage-line", Static).update(Text("STAGE  " + stage))
        self.query_one("#stage-track", Static).update(track)
        self.query_one("#eta-line", Static).update(Text(note))

    def action_focus_results(self) -> None:
        self.screen.toggle_class("focus-view")
        if self.screen.has_class("focus-view"):
            self.query_one("#transcript", TextArea).focus()
        elif not self.busy:
            self.query_one("#audio", Input).focus()

    def tick(self) -> None:
        if not self.busy or self.shutting_down or not self.is_running:
            return
        if self._progress_dirty and self.live is not None and not self.cancelled:
            self._progress_dirty = False
            self.flush_partial_text()
            live = self.live
            status, desc = PHASES[live.phase]
            if live.phase in {"features", "features_encoder", "encoder", "decoder"} and live.index:
                desc += f"  ·  {duration_clock(live.chunk_start)}–{duration_clock(live.chunk_end)}"
            self.set_state(status, desc)
        else:
            self.refresh_metrics()

    def flush_partial_text(self) -> None:
        """Append only unseen native chunks; never rebuild the full buffer per event."""
        live = self.live
        if live is None or len(live.partials) <= self._rendered_partials:
            return
        area = self.query_one("#transcript", TextArea)
        glue = "" if live.language in {"ja", "zh"} else " "
        text = clean_terminal(glue.join(live.partials[self._rendered_partials:]))
        if self._rendered_partials:
            area.insert(glue + text, area.document.end)
        else:
            area.load_text(text)
        self._rendered_partials = len(live.partials)

    def set_state(self, status: str, message: str) -> None:
        self.status = status
        self.query_one("#state-line", Static).update(Text(clean_terminal(message)))
        self.refresh_metrics()
        self.refresh_dashboard()

    def apply_progress(self, event: dict) -> bool:
        live = self.live
        if not self.busy or self.cancelled or self.shutting_down or self.result is not None or live is None:
            return False
        if event.get("protocol") != "nano-progress-v1" or not live.accept(event, time.monotonic() - self.started_at):
            return False
        # Receipt time belongs to telemetry, not the later render frame.
        self._progress_dirty = True
        return True

    @on(Select.Changed, "#profile")
    def profile_changed(self, event: Select.Changed) -> None:
        if event.value not in dict((x[1], x[0]) for x in PROFILES):
            return
        self.profile = str(event.value)
        binary, model, pack = self.profile_paths(self.profile)
        self.query_one("#binary", Input).value = str(binary)
        self.query_one("#model", Input).value = str(model)
        self.query_one("#pack", Input).value = pack

    @on(Button.Pressed, "#browse")
    def browse_pressed(self) -> None:
        self.action_browse()

    def action_browse(self) -> None:
        if self.busy:
            return
        entered = Path(self.query_one("#audio", Input).value).expanduser()
        initial = entered.parent if entered.is_file() else self.last_dir
        self.push_screen(AudioPicker(initial), self.file_chosen)

    def file_chosen(self, path: Path | None) -> None:
        if path is not None:
            self.last_dir = path.parent
            self.query_one("#audio", Input).value = str(path)
            self.set_state("READY", f"Selected {path.name}. Press Ctrl+R to transcribe.")

    @on(Button.Pressed, "#demo")
    def select_demo(self) -> None:
        demo = self.fixture_dir / DEMO_NAME
        if not demo.is_file():
            self.notify("Public demo fixture is not present locally. Browse for a recording instead.", severity="warning")
            return
        self.file_chosen(demo)
        self.query_one("#language", Select).value = "en"

    def selected_job(self) -> Job:
        def path(ident: str) -> Path:
            value = self.query_one(ident, Input).value.strip()
            if not value:
                raise ValueError(f"Missing {ident[1:].replace('-', ' ')} path.")
            p = Path(value).expanduser()
            return (p if p.is_absolute() else self.root / p).resolve()
        audio, binary, model = path("#audio"), path("#binary"), path("#model")
        if not audio.is_file():
            raise ValueError("Choose an existing audio file.")
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError("Native executable is missing. Set it in Advanced or build the engine.")
        if not model.is_dir() or not (model / "config.json").is_file():
            raise ValueError("Model directory is missing the required config.json.")
        profile = str(self.query_one("#profile", Select).value)
        pack = path("#pack") if profile == "cuda_q8" else None
        if pack is not None and not pack.is_file():
            raise ValueError("Packed Q8 checkpoint missing. See docs/cuda-q8-150.md for packing instructions.")
        if pack is None and not (model / "model.safetensors").is_file():
            raise ValueError("model.safetensors missing for this backend. Select CUDA Q8 or provide the checkpoint.")
        threads = int(self.query_one("#threads", Input).value)
        if not 1 <= threads <= 64:
            raise ValueError("Host thread count must be between 1 and 64.")
        device = "cuda" if profile == "cuda_q8" else profile
        return Job(EngineConfig(binary, model, device, threads, pack), audio,
                   str(self.query_one("#language", Select).value),
                   str(self.query_one("#mode", Select).value),
                   str(self.query_one("#timing", Select).value))

    @on(Button.Pressed, "#run")
    def run_pressed(self) -> None:
        self.action_transcribe()

    def action_transcribe(self) -> None:
        if self.busy:
            return
        try:
            job = self.selected_job()
        except (OSError, ValueError) as exc:
            self.set_state("CHECK INPUT", str(exc))
            self.notify(str(exc), severity="error")
            return
        self.result = None
        self._progress_dirty = False
        self._rendered_partials = 0
        self.busy = True
        self._frame_clock.resume()
        self.cancelled = False
        self.started_at = time.monotonic()
        self.request_serial += 1
        self.live = LiveProgress(str(self.request_serial), job.language, job.timing)
        self.query_one("#transcript", TextArea).load_text("Waiting for the first actual decoded segment…")
        self.query_one("#word-table", DataTable).clear()
        self.toggle_busy(True)
        self.set_state("STARTING", f"{job.audio.name}  •  {job.engine.device.upper()}  •  BATCH 1")
        self.job_task = asyncio.create_task(self.run_job(job))

    def toggle_busy(self, busy: bool) -> None:
        self.screen.set_class(busy, "busy-view")
        for ident in ("audio", "browse", "demo", "profile", "language", "mode", "timing",
                      "binary", "model", "pack", "threads", "run"):
            self.query_one(f"#{ident}").disabled = busy
        self.query_one("#stop").disabled = not busy
        self.query_one("#copy").disabled = busy or self.result is None
        self.query_one("#do-export").disabled = busy or self.result is None
        self.refresh_bindings()
        self.refresh_dashboard()

    async def read_stderr(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stderr is not None
        while True:
            line = await proc.stderr.readline()
            if not line:
                return
            msg = line.decode("utf-8", "replace").strip()
            if msg.startswith(PROGRESS_PREFIX):
                # Do not copy stream text into the engine log a second time.
                try:
                    event = json.loads(msg[len(PROGRESS_PREFIX):])
                    if isinstance(event, dict) and proc is self.proc:
                        self.apply_progress(event)
                except (ValueError, TypeError, OverflowError):
                    self.log_detail("Ignored malformed native progress event.")
                continue
            msg = clean_terminal(msg)
            self._stderr_tail.append(msg)
            if len(self._stderr_tail) > 12:
                self._stderr_tail = self._stderr_tail[-12:]
            self.log_detail(msg)

    async def stop_engine(self, *, abrupt: bool = False) -> None:
        proc, task = self.proc, self.stderr_task
        self.proc = None
        self.stderr_task = None
        self.engine_config = None
        self.requests = 0
        self.progress_supported = False
        if proc is None:
            return
        if proc.returncode is None:
            if not abrupt and proc.stdin is not None:
                proc.stdin.close()
            else:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(task, timeout=1)

    async def probe_progress(self, config: EngineConfig) -> bool:
        """Do not break older installed native binaries without --progress."""
        probe = await asyncio.create_subprocess_exec(str(config.binary), "--help", cwd=self.root,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            out, _ = await asyncio.wait_for(probe.communicate(), timeout=3)
            return probe.returncode == 0 and b"--progress" in out and b"nano-progress-v1" in out
        except asyncio.TimeoutError:
            return False
        finally:
            if probe.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    probe.kill()
                await probe.wait()

    async def ensure_engine(self, config: EngineConfig) -> bool:
        if self.proc is not None and self.proc.returncode is None and self.engine_config == config:
            return self.requests > 0
        await self.stop_engine()
        if self.cancelled:
            raise RuntimeError("Cancelled.")
        self._stderr_tail = []
        self.progress_supported = await self.probe_progress(config)
        if self.cancelled:
            raise RuntimeError("Cancelled.")
        if self.live is not None:
            self.live.phase = "load"
        self.set_state("LOADING", "Starting the native process and loading model weights.")
        self.log_detail(f"Launch {config.binary.name} · {config.device} · {config.threads} host thread(s)")
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = str(config.threads)
        proc = await asyncio.create_subprocess_exec(*config.command(self.progress_supported), cwd=self.root, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, limit=MAX_RESPONSE_BYTES)
        self.proc = proc
        self.engine_config = config
        self.stderr_task = asyncio.create_task(self.read_stderr(proc))
        if self.cancelled:
            await self.stop_engine(abrupt=True)
            raise RuntimeError("Cancelled.")
        return False

    async def run_job(self, job: Job) -> None:
        try:
            warm = await self.ensure_engine(job.engine)
            proc = self.proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            if warm or not self.progress_supported:
                if self.live is not None:
                    self.live.phase = "ready"
                self.set_state("RUNNING", ("Resident engine • " if warm else "First request • ") +
                    ("waiting for native stages." if self.progress_supported else "legacy native engine: waiting for final JSON."))
            request_id = self.live.request_id if self.progress_supported and self.live else None
            line = (json.dumps(job.request(request_id), ensure_ascii=False) + "\n").encode()
            proc.stdin.write(line)
            await proc.stdin.drain()
            raw = await proc.stdout.readline()
            # Stop wins if requested before publishing a buffered response.
            if self.cancelled or self.shutting_down:
                raise RuntimeError("Cancelled.")
            if not raw:
                await proc.wait()
                raise RuntimeError("Native engine exited without a result. " + " ".join(self._stderr_tail[-3:]))
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict) or "error" in payload:
                raise RuntimeError(str(payload.get("error", "Invalid native response")) if isinstance(payload, dict) else "Invalid native response")
            if not isinstance(payload.get("text"), str):
                raise RuntimeError("Native response does not contain a transcript.")
            self.requests += 1
            self.result = Result(payload, time.monotonic() - self.started_at, warm)
            self.show_result(self.result)
        except asyncio.CancelledError:
            self.cancelled = True
            await self.stop_engine(abrupt=True)
            raise
        except Exception as exc:
            self._progress_dirty = False
            self.flush_partial_text()
            if self.cancelled:
                self.set_state("STOPPED", "Request stopped; resident process unloaded.")
            else:
                self.set_state("ERROR", f"Engine returned an error: {exc}")
                if self.live is None or not self.live.partials:
                    self.query_one("#transcript", TextArea).load_text("Transcription did not complete. Check Engine details for the error.")
                self.log_detail(f"ERROR: {exc}")
                await self.stop_engine(abrupt=True)
        finally:
            self._progress_dirty = False
            self._frame_clock.pause()
            self.busy = False
            if not self.shutting_down:
                self.toggle_busy(False)
                self.refresh_metrics()

    def show_result(self, result: Result) -> None:
        payload = result.payload
        transcript = self.query_one("#transcript", TextArea)
        transcript.load_text(clean_terminal(payload["text"]))
        words = result_words(payload)
        table = self.query_one("#word-table", DataTable)
        table.clear()
        for i, (word, start, end) in enumerate(words, 1):
            table.add_row(str(i), timestamp_text(start), timestamp_text(end), clean_terminal(word))
        audio_s = finite_number(payload.get("audio_seconds"))
        if self.live is not None:
            self.live.phase = "complete"
            self.live.total = audio_s or None
            self.live.processed = audio_s
            self.live.count = self.live.finished_chunks = int(finite_number(payload.get("audio_chunks")))
        warn = payload.get("alignment_error")
        device, fallback = device_summary(payload)
        suffix = device if fallback else ("alignment warning; see Engine details" if warn else "resident engine ready")
        self.set_state("COMPLETE", f"{audio_s:.2f}s audio  •  {len(words)} timed words  •  "
                        f"{payload.get('audio_chunks', '?')} chunks  •  {suffix}")
        self.log_detail("──────────────────────────────────")
        self.log_detail(f"RESULT  {'warm resident' if result.warm else 'first request'}")
        self.log_detail(f"Audio duration: {audio_s:.3f}s    Request wall: {result.wall:.3f}s")
        self.log_detail(f"Engine inference: {finite_number(payload.get('inference_s')):.3f}s    RTFx: {result.rtf:.2f}×")
        self.log_detail(f"Wall RTFx: {audio_s / result.wall:.2f}× (includes load when cold)")
        self.log_detail(f"{device}  |  Weights: {payload.get('weights', 'checkpoint')}  |  Threads: {payload.get('threads', '?')}")
        self.log_detail(f"Session's model load: {finite_number(payload.get('load_s')):.3f}s (not charged twice on warm requests)")
        self.log_detail(f"Process peak RSS: {finite_number(payload.get('peak_rss_kib')) / 1024:.1f} MiB")
        for key, value in payload.get("stages_s", {}).items():
            self.log_detail(f"{key.replace('_', ' ').title():18} {finite_number(value) * 1000:10.2f} ms")
        if warn:
            self.log_detail(f"Alignment warning: {warn}")
        self.log_detail("Engine stays resident until profile/path/thread change, Ctrl+U, Stop or Quit.")

    @on(Button.Pressed, "#stop")
    async def stop_pressed(self) -> None:
        await self.action_cancel_job()

    async def action_cancel_job(self) -> None:
        if not self.busy:
            return
        self.cancelled = True
        self._progress_dirty = False
        self.flush_partial_text()
        self.set_state("STOPPING", "Stopping only this studio's native subprocess.")
        await self.stop_engine(abrupt=True)

    async def action_unload(self) -> None:
        if self.busy:
            self.notify("Stop the current request first.", severity="warning")
            return
        await self.stop_engine()
        self.set_state("READY", "Resident engine unloaded. Next request will reload the model.")
        self.log_detail("Resident engine unloaded.")

    @on(Button.Pressed, "#do-export")
    def export_pressed(self) -> None:
        self.action_export()

    def action_export(self) -> None:
        if not self.result or self.busy:
            return
        kind = str(self.query_one("#export-format", Select).value)
        p = Path(self.query_one("#output-dir", Input).value.strip()).expanduser()
        out = p if p.is_absolute() else self.root / p
        audio = Path(str(self.result.payload.get("input", "transcript")))
        name = re.sub(r"[^\w. -]", "_", audio.stem) or "transcript"
        try:
            dest = export_result(self.result, out / (name + "." + kind), kind,
                                 self.query_one("#notes", TextArea).text)
        except (OSError, ValueError) as exc:
            self.notify(f"Export failed: {exc}", severity="error")
            return
        self.log_detail(f"Exported {dest}")
        self.notify(f"Saved locally: {dest.name}")

    @on(Button.Pressed, "#copy")
    def copy_pressed(self) -> None:
        if self.result and not self.busy:
            self.copy_to_clipboard(self.result.payload["text"])
            self.notify("Transcript copied to terminal clipboard.")

    async def action_quit_studio(self) -> None:
        self.shutting_down = True
        await self.shutdown_engine()
        self.exit()

    async def shutdown_engine(self) -> None:
        self.shutting_down = True
        self.cancelled = True
        if self.job_task is not None and not self.job_task.done():
            self.job_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.job_task
        await self.stop_engine(abrupt=True)

    async def on_unmount(self) -> None:
        await self.shutdown_engine()


def find_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    cwd = Path.cwd()
    if (cwd / "native/nano").is_dir():
        return cwd
    package_root = Path(__file__).resolve().parents[2]
    return package_root if (package_root / "native/nano").is_dir() else cwd


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="NeuraWaves Nano terminal studio")
    parser.add_argument("--root", type=Path, help="Cohere Nano checkout root")
    parser.add_argument("--audio", type=Path, help="Select a local recording")
    parser.add_argument("--demo", action="store_true", help="Select the public pinned English fixture (does not automatically run)")
    parser.add_argument("--profile", choices=[p[1] for p in PROFILES], help="Initial backend")
    parser.add_argument("--theme", choices=tuple(STUDIO_THEMES), default="tokyo-night",
                        help="Initial studio palette (Ctrl+T cycles at any time)")
    args = parser.parse_args(argv)
    root = find_root(args.root)
    audio = root / "models" / MODEL_NAME / "tests/audio" / DEMO_NAME if args.demo else args.audio
    app = NanoStudio(root, audio, args.profile, args.theme)
    app.run()


if __name__ == "__main__":
    main()
