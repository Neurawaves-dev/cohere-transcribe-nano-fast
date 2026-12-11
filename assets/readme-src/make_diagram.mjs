// README diagram GIF source — authored entirely in JavaScript (Omni scene JSON).
// Renders: (1) pipeline flow diagram, (2) animated RTFx bar chart.
// Regenerate: node assets/readme-src/make_diagram.mjs
//   then: cd ~/.kiro/crew/workspace/omni && node packages/agent/bin/omni.ts render \
//     <repo>/assets/readme-src/scene.json -o <repo>/assets/readme-src/diagram.mp4 --workers 2 --yes
//   then ffmpeg palettepass -> ../readme/diagram.gif (see README assets).
// No chargeable/external APIs are used by this generator or its render.
import { writeFileSync } from "node:fs";

const W = 1280, H = 720, DUR = 12;
const CYAN = "#22d3ee", TEAL = "#2dd4bf", VIOLET = "#818cf8", WHITE = "#f8fafc", DIM = "#8ea2b8";
const FONT = "Inter";
const tw = (from, to, start, duration, easing = "cubic-out") => ({ kind: "tween", from, to, start, duration, easing });
const fadeIn = (start, duration = 0.5) => tw(0, 1, start, duration);
const pop = (start, duration = 0.5) => tw(0, 1, start, duration, "back-out");
let uid = 0; const id = (p) => `${p}${uid++}`;
const rect = (x, y, w, h, fill, extra = {}) => ({ type: "rect", id: id("r"), x, y, width: w, height: h, fill, ...extra });
const text = (s, x, y, size, fill, extra = {}) => ({ type: "text", id: id("t"), text: s, font: FONT, size, weight: 800, fill, x, y, anchorX: 0, ...extra });
const path = (d, stroke, strokeWidth, extra = {}) => ({ type: "path", id: id("p"), d, stroke, strokeWidth, strokeCap: "round", ...extra });
const group = (gid, win, children) => ({ type: "group", id: gid, window: win, children });
let seed = 424242;
const rnd = () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

const root = [];
root.push(rect(W / 2, H / 2, W, H, "#04070f", { id: "bg" }));
root.push(path("M 0 700 L 1280 700", "#164e63", 4, { dash: [22, 16], dashOffset: tw(0, -900, 0, DUR, "linear") }));

// ---------- Scene A (0-6s): pipeline flow ----------
{
  const s = [];
  s.push(text("HOW IT WORKS", 56, 64, 40, WHITE, { y: tw(96, 64, 0.15, 0.6), opacity: fadeIn(0.15) }));
  s.push(text("sound in — exact words out", 56, 108, 24, DIM, { weight: 600, opacity: fadeIn(0.5, 0.8) }));
  const stages = [
    { label: "AUDIO IN", sub: "waveform" },
    { label: "LOG-MEL", sub: "128 bins" },
    { label: "ENCODER ×24", sub: "FastConformer" },
    { label: "WORDS + TIMES", sub: "exact output" },
  ];
  const bw = 250, bh = 200, gap = 52, total = stages.length * bw + (stages.length - 1) * gap;
  const sx = (W - total) / 2, cy = 360;
  stages.forEach((st, i) => {
    const x = sx + i * (bw + gap) + bw / 2;
    const at = 0.5 + i * 0.55;
    s.push(rect(x, cy, bw, bh, "#0b2038", { radius: 18, stroke: CYAN, strokeWidth: 2, scaleX: pop(at), scaleY: pop(at) }));
    s.push(text(st.label, x, cy - bh / 2 + 34, 25, WHITE, { anchorX: 0.5, opacity: fadeIn(at + 0.15) }));
    s.push(text(st.sub, x, cy + bh / 2 + 30, 20, DIM, { anchorX: 0.5, weight: 600, opacity: fadeIn(at + 0.25) }));
    if (i < 3) s.push(text("→", sx + (i + 1) * bw + i * gap + gap / 2, cy - 16, 36, CYAN, { anchorX: 0.5, opacity: fadeIn(at + 0.45) }));
  });
  // stage 1 contents: waveform bars growing
  for (let i = 0; i < 12; i++) {
    const h = 34 + rnd() * 62, x = sx + 34 + i * 17, at = 1.0 + i * 0.06;
    s.push(rect(x, cy + 34 - h / 2, 9, h, i % 3 ? TEAL : CYAN, { radius: 4, height: tw(8, h, at, 0.45), y: tw(cy + 54, cy + 58 - h / 2, at, 0.45), opacity: tw(0.2, 0.95, at, 0.3) }));
  }
  // stage 2 contents: spectrogram grid
  const gridCols = ["#164e63", "#0e7490", "#0891b2", "#22d3ee", "#818cf8"];
  for (let r = 0; r < 5; r++) for (let c = 0; c < 8; c++) {
    const at = 1.7 + r * 0.12 + c * 0.05;
    s.push(rect(sx + bw + gap + 36 + c * 24, cy - 16 + r * 24, 18, 18, gridCols[(r + ((c * 7 + r * 3) % 3)) % 5], { radius: 4, scaleX: pop(at, 0.35), scaleY: pop(at, 0.35) }));
  }
  // stage 3 contents: stacked layers
  for (let i = 0; i < 5; i++) {
    const at = 2.4 + i * 0.16;
    s.push(rect(sx + 2 * (bw + gap) + bw / 2, cy - 28 + i * 30, 170 - i * 10, 18, i % 2 ? VIOLET : CYAN, { radius: 9, x: tw(sx + 2 * (bw + gap) + bw / 2 - 60, sx + 2 * (bw + gap) + bw / 2, at, 0.45), opacity: fadeIn(at, 0.35) }));
  }
  // stage 4 contents: word lines
  ["\"exact words.\"", "\"word times kept.\""].forEach((line, i) => {
    s.push(text(line, sx + 3 * (bw + gap) + bw / 2, cy - 16 + i * 38, 23, i ? TEAL : WHITE, { anchorX: 0.5, y: tw(cy + 6 + i * 38, cy - 16 + i * 38, 3.1 + i * 0.5, 0.5), opacity: fadeIn(3.1 + i * 0.5, 0.4) }));
  });
  // highlight sweep across stages
  s.push(rect(sx + bw / 2, cy, 8, bh + 36, "#a5f3fc", { radius: 4, x: tw(sx + bw / 2, sx + total - bw / 2, 0.6, 4.6, "cubic-in-out"), opacity: tw(0.35, 0.35, 0, 0.1) }));
  root.push(group("diagram-pipeline", [0, 6], s));
}

// ---------- Scene B (6-12s): animated RTFx bars ----------
{
  const s = [];
  s.push(text("SPEED, VISUALIZED", 56, 64, 40, WHITE, { y: tw(96, 64, 6.15, 0.6), opacity: fadeIn(6.15) }));
  s.push(text("RTFx — audio seconds per wall second (higher is better)", 56, 108, 24, DIM, { weight: 600, opacity: fadeIn(6.5, 0.8) }));
  const baseY = 600, maxH = 330;
  const bars = [
    { label: "CPU\nfirst build", v: 2.109, color: "#155e75", outline: false },
    { label: "CPU\noptimized", v: 12.535, color: TEAL, outline: false },
    { label: "CrispASR\nVulkan ref", v: 25.68, color: DIM, outline: true },
    { label: "Native CUDA\nfinal", v: 112.35, color: CYAN, outline: false },
  ];
  const bw = 180, gap = 70, total = bars.length * bw + (bars.length - 1) * gap;
  const sx = (W - total) / 2;
  s.push(path(`M ${sx - 40} ${baseY} L ${sx + total + 40} ${baseY}`, "#1e3a56", 3, { trimEnd: tw(0, 1, 6.4, 0.8) }));
  bars.forEach((b, i) => {
    const h = Math.max(12, (b.v / 112.35) * maxH);
    const x = sx + i * (bw + gap) + bw / 2;
    const at = 6.7 + i * 0.85;
    const fill = b.outline ? "#22d3ee00" : b.color;
    const extra = b.outline ? { stroke: DIM, strokeWidth: 3 } : {};
    if (!b.outline && i === 3) {
      s.push(rect(x, baseY - h / 2, bw + 26, h + 18, CYAN, { radius: 12, height: tw(10, h + 18, at, 0.9), y: tw(baseY - 5, baseY - h / 2, at, 0.9), opacity: tw(0.12, 0.12, 0, 0.1) }));
    }
    s.push(rect(x, baseY - h / 2, bw, h, fill, { radius: 10, height: tw(8, h, at, 0.9), y: tw(baseY - 4, baseY - h / 2, at, 0.9), opacity: fadeIn(at, 0.3), ...extra }));
    s.push(text(`${b.v}`, x, baseY - h - 26, 34, b.outline ? DIM : WHITE, { anchorX: 0.5, y: tw(baseY - h - 52, baseY - h - 26, at + 0.55, 0.45), opacity: fadeIn(at + 0.55, 0.35) }));
    b.label.split("\n").forEach((ln, li) => {
      s.push(text(ln, x, baseY + 34 + li * 28, 22, DIM, { anchorX: 0.5, weight: 600, opacity: fadeIn(at + 0.7 + li * 0.15, 0.4) }));
    });
  });
  // dashed reference line at 25.68 height once third bar lands
  const refY = baseY - (25.68 / 112.35) * maxH;
  s.push(path(`M ${sx - 40} ${refY} L ${sx + total + 40} ${refY}`, DIM, 2, { dash: [10, 8], opacity: fadeIn(9.2, 0.7) }));
  s.push(text("28/28 exact in every lane", sx + total + 40, 660, 24, TEAL, { anchorX: 1, weight: 700, opacity: fadeIn(10.6, 0.8) }));
  root.push(group("diagram-bars", [6, 12], s));
}

const scene = { id: "readme-diagram", width: W, height: H, fps: 30, duration: DUR, seed: 7, children: root };
writeFileSync(new URL("./scene.json", import.meta.url), JSON.stringify(scene, null, 1));
console.log(`diagram scene: ${root.length} root nodes, ${DUR}s`);
