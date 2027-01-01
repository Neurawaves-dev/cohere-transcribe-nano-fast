#!/usr/bin/env python3
"""Generate the native pipeline and benchmark charts from committed evidence.

No third-party dependencies. Run from any directory:
    python3 scripts/render-doc-charts.py
"""
from collections import defaultdict
from html import escape
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "benchmarks/runs/native"
OUT = ROOT / "docs/assets"
BG = "#101c2c"
PANEL = "#1a293d"
FG = "#f1f6fc"
MUTED = "#b1c4d9"
TEAL = "#43d9b5"
BLUE = "#91a8c3"
GOLD = "#ffd479"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def paired(name, subset=None):
    rows = records(RUNS / "attention96/followup" / f"{name}.jsonl")
    setup = rows[0]
    durations = {c["id"]: c["audio_s"] for c in setup["cases"]}
    samples = defaultdict(list)
    for row in rows:
        if row.get("type") == "sample" and row["phase"] == "warm":
            if subset is None or row["case"] in subset:
                samples[(row["arm"], row["case"])].append(row["wall_s"])
    ids = sorted(set(case for _, case in samples))
    assert ids and all((arm, c) in samples for c in ids for arm in ("baseline", "candidate"))
    audio = sum(durations[c] for c in ids)
    rtf = tuple(audio / sum(median(samples[arm, c]) for c in ids)
                for arm in ("baseline", "candidate"))
    summary = next(row for row in rows if row.get("type") == "summary")
    if subset is None:
        assert all(abs(v - summary["aggregate"][a]["wall_rtfx"]) < 1e-8
                   for a, v in zip(("baseline", "candidate"), rtf))
    assert rows[-1] == {"status": "pass", "type": "finish"}
    return rtf, audio, len(ids), summary


def historic_152():
    rows = records(RUNS / "cuda-q8-152.jsonl")
    row = next(row for row in rows if row.get("label") == "stream-load")
    samples = [s for s in row["samples"] if s["warm"]]
    assert all(s["exact"] for s in samples)
    duration = samples[0]["result"]["audio_seconds"]
    return duration * 1000 / median(s["ms"] for s in samples)


def rect(x, y, w, h, fill=PANEL, rx=10):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"/>'


def label(x, y, content, size=20, fill=FG, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(content))}</text>')


def line(x1, y1, x2, y2, color=MUTED, arrow=False):
    return (f'<path d="M{x1} {y1}L{x2} {y2}" fill="none" stroke="{color}" '
            f'stroke-width="2"{" marker-end=\"url(#arrow)\"" if arrow else ""}/>')


def write(name, title, desc, width, height, content):
    # Explicit foreground / background colors preserve contrast in both themes.
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}" role="img" aria-labelledby="title desc">\n'
           f'<title id="title">{escape(title)}</title>\n<desc id="desc">{escape(desc)}</desc>\n'
           '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" '
           'markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" '
           f'fill="{MUTED}"/></marker></defs>\n'
           + rect(0, 0, width, height, BG, 16) + '\n'
           '<g font-family="system-ui,Segoe UI,Arial,sans-serif">\n'
           + '\n'.join(content) + '\n</g>\n</svg>\n')
    (OUT / name).write_text(svg, encoding="utf-8")


def pipeline():
    p = [label(28, 40, "Native speech-to-text pipeline", 27, weight=700),
         label(28, 67, "One request • local model weights • batch size 1", 16, MUTED)]
    # Six horizontal stages arranged in two rows for mobile legibility.
    boxes = [
        (28, 95, "01  Request", "CLI / JSONL / Studio", "File audio + options"),
        (340, 95, "02  Frontend", "16 kHz mono PCM", "≤35 s slices + log-Mel"),
        (652, 95, "03  Encoder", "24 blocks", "Contextual audio state"),
        (652, 257, "04  Decoder", "4 greedy layers", "Chunk text / token IDs"),
        (340, 257, "05  Alignment", "Optional CTC / boundary", "Word intervals"),
        (28, 257, "06  Response", "Final transcript", "JSONL or Studio output"),
    ]
    for x, y, head, a, b in boxes:
        p.extend([rect(x, y, 280, 124), label(x+17, y+29, head, 19, TEAL, 700),
                  label(x+17, y+66, a, 20, weight=600), label(x+17, y+94, b, 16, MUTED)])
    p.extend([line(309, 157, 337, 157, arrow=True), line(621, 157, 649, 157, arrow=True),
              line(792, 219, 792, 254, arrow=True), line(651, 319, 623, 319, arrow=True),
              line(339, 319, 311, 319, arrow=True),
              label(28, 421, "CPU: native AVX2 + BLAS", 16, MUTED),
              label(932, 421, "CUDA Q8: resident weights + graph reuse", 16, MUTED, anchor="end"),
              label(28, 448, "Packed decoder: ≤512 frames / tokens per segment; no cross-chunk context.", 15, MUTED)])
    write("native-pipeline.svg", "Native speech-to-text pipeline",
          "Audio passes through frontend, encoder, greedy decoder and optional alignment before response. Packed CUDA uses resident weights and graph reuse.", 960, 472, p)


def throughput():
    groups = [(paired("wide28"), "Full corpus • 28 clips / stock vs SM75", "4 alternating blocks • 12 measured requests per clip/arm"),
              (paired("wide-screen"), "Three-clip screen • prior optimized vs SM75", "4 alternating blocks • 20 measured requests per clip/arm")]
    p = [label(28, 41, "Matched native CUDA throughput", 28, weight=700),
         label(28, 69, "Warm wall RTFx • higher is better • identical inputs within each pair", 16, MUTED),
         rect(28, 86, 13, 13, BLUE, 3), label(49, 98, "Baseline", 15, MUTED),
         rect(151, 86, 13, 13, TEAL, 3), label(172, 98, "Candidate", 15, MUTED)]
    for i, ((rtfx, audio, n, _), title, subtitle) in enumerate(groups):
        y = 121 + i*155
        p += [rect(28, y, 904, 144), label(45, y+25, title, 19, weight=650),
              label(915, y+25, f"+{(rtfx[1]/rtfx[0]-1)*100:.2f}%", 24, TEAL, 700, "end"),
              label(45, y+45, f"{audio:g} s audio · {subtitle}", 13, MUTED)]
        for j, (v, c) in enumerate(zip(rtfx, (BLUE, TEAL))):
            yy = y+59+j*35
            p += [rect(45, yy, round(724*v/250, 2), 25, c, 5),
                  label(55+724*v/250, yy+19, f"{v:.2f}×", 17, FG, 700)]
    p += [label(28, 449, "Identical stock outputs; 26/28 official transcript matches on the full corpus.", 15, GOLD),
          label(28, 472, "Different workloads and clock conditions: compare the paired gains, not absolute bars across cards.", 14, MUTED)]
    write("matched-throughput.svg", "Matched warm wall throughput",
          "Full corpus stock 149.87x versus SM75 179.52x, 19.78 percent gain. Three clip prior optimization 225.31x versus SM75 239.14x, 6.14 percent gain. Comparisons are within each matched run only.", 960, 492, p)


def scope():
    old = historic_152()
    latest, _, _, _ = paired("wide28")
    earlier, _, _, _ = paired("combined28")
    p = [label(28, 40, "Why 210× and 180× can both be true", 27, weight=700),
         label(28, 68, "Different workload scope and operating clocks — not a matched regression test.", 16, MUTED)]
    cells = [
        (28, "HISTORICAL • E152", f"{old:.2f}×", "Single English fixture", "25.68 s · warm wall", "Candidate-only screen"),
        (340, "EARLIER • SM75", f"{earlier[1]:.2f}×", "28 multilingual clips", "488.4 s · warm wall", "Median SM clock 1,560 MHz"),
        (652, "LATEST • SM75", f"{latest[1]:.2f}×", "28 multilingual clips", "488.4 s · warm wall", "Median SM clock 1,350 MHz"),
    ]
    for x, tag, val, a, b, c in cells:
        p += [rect(x, 93, 280, 195), label(x+17, 119, tag, 14, MUTED, 700),
              label(x+17, 177, val, 40, TEAL, 700), label(x+17, 216, a, 18, weight=600),
              label(x+17, 242, b, 16, MUTED), label(x+17, 268, c, 15, MUTED)]
    p += [rect(28, 309, 904, 97), label(47, 339, "Measure improvement inside each matched A/B session.", 21, GOLD, 650),
          label(47, 369, "RTFx = total audio seconds ÷ sum of per-clip median warm wall seconds.", 17, FG),
          label(47, 391, "Cold starts and warmups are separate. No cross-session causal speedup is claimed.", 15, MUTED)]
    write("benchmark-scope.svg", "Different benchmark scopes",
          "Historical single English clip 214.12x is not comparable to the 28-clip corpus measurements at differing clock conditions. Use paired sessions for performance claims.", 960, 426, p)


def readiness():
    # Audited local graph snapshot; exact commit relationships are in branch-audit.md.
    p = [label(28, 40, "Local integration readiness", 28, weight=700),
         label(28, 69, "Workstreams at 31 Dec 2026 • common stock: main 4766317", 16, MUTED),
         rect(28, 91, 904, 56), label(47, 115, "Preserve main and uncommitted safety edits", 19, weight=700),
         label(47, 137, "No default change, merge or remote publication during the audit.", 15, MUTED)]
    cards = [
        (28, 166, "CUDA • CUMULATIVE", "Tested opt-in", "ce69e04 → 4173c8b", "+19.78% matched throughput", TEAL),
        (340, 166, "CPU • DIRECT Q8", "Quality gate open", "08c23ea → 34d6fca", "28/28 text; interval drift", GOLD),
        (652, 166, "CPU • LEGACY SIMD", "Partial evidence", "96c1216 → 04108f7", "Local speed unverified", GOLD),
        (28, 315, "SAFETY", "Integrate once", "08c23ea → 6c7990a", "Resolve shared build / model code", TEAL),
        (340, 315, "BENCHMARK TOOLING", "Ready for review", "d7ef317", "Fail-closed paired harness", TEAL),
        (652, 315, "ALTERNATIVES", "Do not promote", "U7, FP32 FFN, others", "Failed or neutral; keep evidence", MUTED),
    ]
    for x, y, tag, state, rev, note, accent in cards:
        p += [rect(x, y, 280, 135), label(x+15, y+26, tag, 13, MUTED, 700),
              label(x+15, y+56, state, 22, accent, 700), label(x+15, y+86, rev, 16, weight=600),
              label(x+15, y+111, note, 14, MUTED)]
    p += [label(28, 474, "Independent paths and experimental alternatives do not add to one CUDA speedup.", 15, GOLD)]
    write("branch-readiness.svg", "Local branch integration readiness",
          "CUDA opt-in validated; CPU direct Q8 and SIMD require additional gates. Safety and benchmark tooling are independent integration candidates, rejected alternatives stay experimental.", 960, 494, p)


if __name__ == "__main__":
    pipeline()
    throughput()
    scope()
    readiness()
