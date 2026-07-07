#!/usr/bin/env python3
"""Browser UI for tuning inserted vehicle asset color on saved render layers."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RENDER_DIR = PROJECT_ROOT / "output/20260703/random_insert_dataset_v003_rgb_composite_scaled_allcams/CAM_FRONT"
CAMERA_ORDER = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
]
DEFAULT_SETTINGS = {
    "brightness": 0.72,
    "exposure": 0.0,
    "contrast": 1.0,
    "saturation": 0.96,
    "gamma": 1.0,
    "red": 1.0,
    "green": 1.0,
    "blue": 1.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-dir", type=Path, default=DEFAULT_RENDER_DIR)
    parser.add_argument("--gs-para-dir", type=Path, default=None, help="Override original-image root from summary.json.")
    parser.add_argument("--camera", default=None, help="Camera folder to pick when --render-dir is a multicam root.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true")
    return parser.parse_args()


def resolve_render_dir(path: Path, camera: str | None) -> Path:
    render_dir = path.expanduser().resolve()
    if (render_dir / "frames").is_dir():
        return render_dir

    candidates = [camera] if camera else CAMERA_ORDER
    for camera_name in candidates:
        if camera_name is None:
            continue
        candidate = render_dir / camera_name
        if (candidate / "frames").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(f"No frames directory found under {render_dir}")


def load_summary(render_dir: Path) -> dict[str, Any]:
    summary_path = render_dir / "summary.json"
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def find_current_dir(frames_dir: Path) -> Path | None:
    names = [
        "original_with_inserted_asset_sam_occluded",
        "original_with_inserted_asset",
        "original_with_inserted_asset_vehicle_affine",
        "insert_render",
    ]
    for name in names:
        candidate = frames_dir / name
        if candidate.is_dir():
            return candidate
    return None


def build_frame_records(render_dir: Path, gs_para_override: Path | None) -> list[dict[str, Any]]:
    frames_dir = render_dir / "frames"
    asset_dir = frames_dir / "asset_only"
    alpha_dir = frames_dir / "asset_alpha"
    if not asset_dir.is_dir() or not alpha_dir.is_dir():
        raise FileNotFoundError(
            "Need frames/asset_only and frames/asset_alpha. "
            "For the v005 RGB route, rerun with RENDER_FRAME_EXPORT_PROFILE=composite_with_asset_layers KEEP_RENDER=1."
        )

    summary = load_summary(render_dir)
    camera_index = int(summary.get("camera_index", 0))
    gs_para_dir = gs_para_override.expanduser().resolve() if gs_para_override else None
    if gs_para_dir is None and summary.get("gs_para_dir"):
        gs_para_dir = Path(summary["gs_para_dir"]).expanduser().resolve()

    per_frame = summary.get("render", {}).get("per_frame", [])
    frame_by_output_index = {
        int(item["output_index"]): int(item["frame"])
        for item in per_frame
        if "output_index" in item and "frame" in item
    }
    current_dir = find_current_dir(frames_dir)

    records = []
    for asset_path in sorted(asset_dir.glob("*.png")):
        alpha_path = alpha_dir / asset_path.name
        if not alpha_path.exists():
            continue
        output_index = int(asset_path.stem)
        source_frame = frame_by_output_index.get(output_index, output_index)
        background_path = None
        if gs_para_dir is not None:
            candidate = gs_para_dir / "images" / f"{source_frame:03d}_{camera_index}.jpg"
            if candidate.exists():
                background_path = candidate.resolve()
        current_path = None
        if current_dir is not None and (current_dir / asset_path.name).exists():
            current_path = (current_dir / asset_path.name).resolve()
        records.append(
            {
                "name": asset_path.name,
                "output_index": output_index,
                "source_frame": source_frame,
                "asset_path": asset_path.resolve(),
                "alpha_path": alpha_path.resolve(),
                "background_path": background_path,
                "current_path": current_path,
            }
        )
    if not records:
        raise RuntimeError(f"No matching asset/alpha PNG frames found in {render_dir}")
    return records


def settings_from_render_adjustment(summary: dict[str, Any]) -> dict[str, float] | None:
    adjustment = summary.get("asset_color_adjustment") or summary.get("render", {}).get("asset_color_adjustment")
    if not adjustment:
        return None
    rgb = adjustment.get("rgb_multiplier", (1.0, 1.0, 1.0))
    return {
        "brightness": float(adjustment.get("brightness", 1.0)),
        "exposure": float(adjustment.get("exposure", 0.0)),
        "contrast": float(adjustment.get("contrast", 1.0)),
        "saturation": float(adjustment.get("saturation", 1.0)),
        "gamma": float(adjustment.get("gamma", 1.0)),
        "red": float(rgb[0]) if len(rgb) > 0 else 1.0,
        "green": float(rgb[1]) if len(rgb) > 1 else 1.0,
        "blue": float(rgb[2]) if len(rgb) > 2 else 1.0,
    }


def read_settings(render_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    path = render_dir / "asset_color_tuning.json"
    settings = settings_from_render_adjustment(summary) or dict(DEFAULT_SETTINGS)
    if not path.exists():
        return settings
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return settings
    settings.update(data.get("settings", data))
    return settings


def json_response(handler: BaseHTTPRequestHandler, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def serve_file(handler: BaseHTTPRequestHandler, path: Path) -> None:
    if not path.exists() or not path.is_file():
        handler.send_error(HTTPStatus.NOT_FOUND)
        return
    content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    stat = path.stat()
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(stat.st_size))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            handler.wfile.write(chunk)


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Asset Color Tuning</title>
<style>
:root {
  color-scheme: light;
  --bg: #f5f6f4;
  --ink: #1d2522;
  --muted: #66706c;
  --line: #cfd6d1;
  --panel: #ffffff;
  --accent: #2f7d68;
  --accent-2: #a05f20;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 14px/1.45 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
button, input, textarea, select { font: inherit; }
.app {
  display: grid;
  grid-template-columns: minmax(320px, 420px) minmax(0, 1fr);
  min-height: 100vh;
}
.side {
  border-right: 1px solid var(--line);
  background: #fbfcfa;
  padding: 16px;
  overflow: auto;
}
.main {
  padding: 16px;
  overflow: auto;
}
h1 {
  font-size: 18px;
  line-height: 1.2;
  margin: 0 0 14px;
  letter-spacing: 0;
}
.meta {
  color: var(--muted);
  display: grid;
  gap: 4px;
  margin-bottom: 14px;
}
.toolbar {
  display: grid;
  grid-template-columns: 44px 1fr 44px;
  gap: 8px;
  align-items: center;
  margin-bottom: 14px;
}
button {
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--panel);
  color: var(--ink);
  min-height: 36px;
  padding: 7px 10px;
  cursor: pointer;
}
button.primary {
  background: var(--accent);
  border-color: var(--accent);
  color: white;
}
button:hover { border-color: var(--accent); }
select {
  width: 100%;
  min-height: 36px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: white;
  color: var(--ink);
  padding: 6px 8px;
}
.control {
  display: grid;
  grid-template-columns: 92px minmax(120px, 1fr) 72px;
  gap: 8px;
  align-items: center;
  padding: 7px 0;
  border-top: 1px solid #e7ebe8;
}
.control label { color: var(--muted); }
.control input[type="range"] { width: 100%; accent-color: var(--accent); }
.control input[type="number"] {
  width: 72px;
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 5px 6px;
  background: white;
}
.actions {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
  margin: 14px 0;
}
textarea {
  width: 100%;
  min-height: 118px;
  border: 1px solid var(--line);
  border-radius: 6px;
  resize: vertical;
  padding: 8px;
  color: var(--ink);
  background: white;
}
.status {
  min-height: 22px;
  color: var(--accent-2);
  margin-top: 8px;
}
.views {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(280px, 0.65fr);
  gap: 14px;
  align-items: start;
}
.panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 10px;
}
.panel h2 {
  font-size: 13px;
  color: var(--muted);
  font-weight: 600;
  margin: 0 0 8px;
  letter-spacing: 0;
}
canvas {
  display: block;
  width: 100%;
  height: auto;
  background: #111;
  border-radius: 4px;
}
.stack {
  display: grid;
  gap: 14px;
}
@media (max-width: 920px) {
  .app { grid-template-columns: 1fr; }
  .side { border-right: 0; border-bottom: 1px solid var(--line); }
  .views { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="app">
  <aside class="side">
    <h1>Asset Color Tuning</h1>
    <div class="meta">
      <div id="renderDir"></div>
      <div id="frameInfo"></div>
      <div id="backgroundInfo"></div>
    </div>
    <div class="toolbar">
      <button id="prevBtn">Prev</button>
      <select id="frameSelect"></select>
      <button id="nextBtn">Next</button>
    </div>
    <div id="controls"></div>
    <div class="actions">
      <button id="resetBtn">Reset</button>
      <button class="primary" id="saveBtn">Save JSON</button>
    </div>
    <textarea id="commandText" readonly></textarea>
    <div class="actions">
      <button id="copyArgsBtn">Copy Args</button>
      <button id="copyEnvBtn">Copy Env</button>
    </div>
    <div class="status" id="status"></div>
  </aside>
  <main class="main">
    <div class="views">
      <section class="panel">
        <h2>Tuned Composite</h2>
        <canvas id="previewCanvas"></canvas>
      </section>
      <div class="stack">
        <section class="panel">
          <h2>Current Render</h2>
          <canvas id="currentCanvas"></canvas>
        </section>
        <section class="panel">
          <h2>Adjusted Asset Layer</h2>
          <canvas id="assetCanvas"></canvas>
        </section>
      </div>
    </div>
  </main>
</div>
<script>
const controlDefs = [
  ["brightness", "Brightness", 0.30, 1.30, 0.01],
  ["exposure", "Exposure", -2.00, 1.00, 0.05],
  ["contrast", "Contrast", 0.50, 1.50, 0.01],
  ["saturation", "Saturation", 0.00, 1.50, 0.01],
  ["gamma", "Gamma", 0.60, 2.20, 0.01],
  ["red", "Red", 0.50, 1.50, 0.01],
  ["green", "Green", 0.50, 1.50, 0.01],
  ["blue", "Blue", 0.50, 1.50, 0.01],
];
const state = {
  frames: [],
  settings: {},
  initialSettings: {},
  layerSettings: {},
  currentIndex: 0,
  images: {},
  renderDir: "",
};
const els = {
  renderDir: document.getElementById("renderDir"),
  frameInfo: document.getElementById("frameInfo"),
  backgroundInfo: document.getElementById("backgroundInfo"),
  frameSelect: document.getElementById("frameSelect"),
  controls: document.getElementById("controls"),
  commandText: document.getElementById("commandText"),
  status: document.getElementById("status"),
  previewCanvas: document.getElementById("previewCanvas"),
  currentCanvas: document.getElementById("currentCanvas"),
  assetCanvas: document.getElementById("assetCanvas"),
};

function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

function format(v) {
  return Number(v).toFixed(3).replace(/0+$/, "").replace(/\.$/, ".0");
}

function cliArgs() {
  const s = state.settings;
  return [
    "--asset-color-brightness", format(s.brightness),
    "--asset-color-exposure", format(s.exposure),
    "--asset-color-contrast", format(s.contrast),
    "--asset-color-saturation", format(s.saturation),
    "--asset-color-gamma", format(s.gamma),
    "--asset-color-rgb-multiplier", format(s.red), format(s.green), format(s.blue),
  ].join(" ");
}

function envArgs() {
  const s = state.settings;
  return [
    `ASSET_COLOR_BRIGHTNESS=${format(s.brightness)}`,
    `ASSET_COLOR_EXPOSURE=${format(s.exposure)}`,
    `ASSET_COLOR_CONTRAST=${format(s.contrast)}`,
    `ASSET_COLOR_SATURATION=${format(s.saturation)}`,
    `ASSET_COLOR_GAMMA=${format(s.gamma)}`,
    `ASSET_COLOR_RGB_MULTIPLIER="${format(s.red)} ${format(s.green)} ${format(s.blue)}"`,
  ].join(" ");
}

function updateCommandText() {
  els.commandText.value = `${cliArgs()}\n\n${envArgs()}`;
}

function buildControls() {
  els.controls.innerHTML = "";
  for (const [key, label, min, max, step] of controlDefs) {
    const row = document.createElement("div");
    row.className = "control";
    const lab = document.createElement("label");
    lab.textContent = label;
    const range = document.createElement("input");
    range.type = "range";
    range.min = min;
    range.max = max;
    range.step = step;
    range.value = state.settings[key];
    const num = document.createElement("input");
    num.type = "number";
    num.min = min;
    num.max = max;
    num.step = step;
    num.value = state.settings[key];
    const setValue = (raw) => {
      const value = clamp(parseFloat(raw), min, max);
      state.settings[key] = value;
      range.value = value;
      num.value = value;
      updateCommandText();
      render();
    };
    range.addEventListener("input", () => setValue(range.value));
    num.addEventListener("input", () => setValue(num.value));
    row.append(lab, range, num);
    els.controls.appendChild(row);
  }
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    if (!url) {
      resolve(null);
      return;
    }
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load ${url}`));
    img.src = `${url}&t=${Date.now()}`;
  });
}

function drawImageToData(img, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height);
}

function drawImageToCanvas(canvas, img) {
  if (!img) return;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0);
}

async function loadFrame(index) {
  state.currentIndex = index;
  const frame = state.frames[index];
  els.frameSelect.value = String(index);
  els.frameInfo.textContent = `Frame ${frame.name} · source ${String(frame.source_frame).padStart(3, "0")}`;
  els.backgroundInfo.textContent = frame.has_background ? "Background: original RGB" : "Background: estimated from current render";
  try {
    const urls = {
      asset: `/image?idx=${index}&kind=asset`,
      alpha: `/image?idx=${index}&kind=alpha`,
      background: frame.has_background ? `/image?idx=${index}&kind=background` : null,
      current: frame.has_current ? `/image?idx=${index}&kind=current` : null,
    };
    const [asset, alpha, background, current] = await Promise.all([
      loadImage(urls.asset),
      loadImage(urls.alpha),
      loadImage(urls.background),
      loadImage(urls.current),
    ]);
    state.images = { asset, alpha, background, current };
    drawImageToCanvas(els.currentCanvas, current || background);
    render();
  } catch (err) {
    els.status.textContent = String(err);
  }
}

function adjustedRgb(r, g, b, s) {
  r *= s.brightness * Math.pow(2, s.exposure);
  g *= s.brightness * Math.pow(2, s.exposure);
  b *= s.brightness * Math.pow(2, s.exposure);
  r = (r - 0.5) * s.contrast + 0.5;
  g = (g - 0.5) * s.contrast + 0.5;
  b = (b - 0.5) * s.contrast + 0.5;
  const gray = r * 0.299 + g * 0.587 + b * 0.114;
  r = gray + (r - gray) * s.saturation;
  g = gray + (g - gray) * s.saturation;
  b = gray + (b - gray) * s.saturation;
  r *= s.red;
  g *= s.green;
  b *= s.blue;
  r = Math.pow(clamp(r, 0, 1), Math.max(0.000001, s.gamma));
  g = Math.pow(clamp(g, 0, 1), Math.max(0.000001, s.gamma));
  b = Math.pow(clamp(b, 0, 1), Math.max(0.000001, s.gamma));
  return [r, g, b];
}

function unadjustRgb(r, g, b, s) {
  r = Math.pow(clamp(r, 0, 1), 1 / Math.max(0.000001, s.gamma));
  g = Math.pow(clamp(g, 0, 1), 1 / Math.max(0.000001, s.gamma));
  b = Math.pow(clamp(b, 0, 1), 1 / Math.max(0.000001, s.gamma));
  r /= Math.max(0.000001, s.red);
  g /= Math.max(0.000001, s.green);
  b /= Math.max(0.000001, s.blue);
  const gray = r * 0.299 + g * 0.587 + b * 0.114;
  if (Math.abs(s.saturation) > 0.000001) {
    r = gray + (r - gray) / s.saturation;
    g = gray + (g - gray) / s.saturation;
    b = gray + (b - gray) / s.saturation;
  }
  r = (r - 0.5) / Math.max(0.000001, s.contrast) + 0.5;
  g = (g - 0.5) / Math.max(0.000001, s.contrast) + 0.5;
  b = (b - 0.5) / Math.max(0.000001, s.contrast) + 0.5;
  const scale = Math.max(0.000001, s.brightness * Math.pow(2, s.exposure));
  return [r / scale, g / scale, b / scale];
}

function render() {
  const { asset, alpha, background, current } = state.images;
  if (!asset || !alpha || (!background && !current)) return;
  const width = asset.naturalWidth;
  const height = asset.naturalHeight;
  const bgImg = background || current;
  const assetData = drawImageToData(asset, width, height).data;
  const alphaData = drawImageToData(alpha, width, height).data;
  const bgData = drawImageToData(bgImg, width, height).data;
  const out = new ImageData(width, height);
  const assetOut = new ImageData(width, height);
  const hasBackground = Boolean(background);

  for (let i = 0; i < out.data.length; i += 4) {
    const a = alphaData[i] / 255;
    let bgR = bgData[i] / 255;
    let bgG = bgData[i + 1] / 255;
    let bgB = bgData[i + 2] / 255;
    let srcR = 0;
    let srcG = 0;
    let srcB = 0;
    if (a > 0.001) {
      srcR = clamp((assetData[i] / 255) / a, 0, 1);
      srcG = clamp((assetData[i + 1] / 255) / a, 0, 1);
      srcB = clamp((assetData[i + 2] / 255) / a, 0, 1);
      const renderedR = srcR;
      const renderedG = srcG;
      const renderedB = srcB;
      if (!hasBackground && a < 0.98) {
        bgR = clamp((bgR - renderedR * a) / (1 - a), 0, 1);
        bgG = clamp((bgG - renderedG * a) / (1 - a), 0, 1);
        bgB = clamp((bgB - renderedB * a) / (1 - a), 0, 1);
      }
      [srcR, srcG, srcB] = unadjustRgb(srcR, srcG, srcB, state.layerSettings);
    }
    const [r, g, b] = adjustedRgb(srcR, srcG, srcB, state.settings);
    out.data[i] = Math.round((r * a + bgR * (1 - a)) * 255);
    out.data[i + 1] = Math.round((g * a + bgG * (1 - a)) * 255);
    out.data[i + 2] = Math.round((b * a + bgB * (1 - a)) * 255);
    out.data[i + 3] = 255;
    assetOut.data[i] = Math.round(r * a * 255);
    assetOut.data[i + 1] = Math.round(g * a * 255);
    assetOut.data[i + 2] = Math.round(b * a * 255);
    assetOut.data[i + 3] = 255;
  }

  for (const [canvas, data] of [[els.previewCanvas, out], [els.assetCanvas, assetOut]]) {
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d").putImageData(data, 0, 0);
  }
}

async function saveSettings() {
  const frame = state.frames[state.currentIndex];
  const payload = {
    settings: state.settings,
    frame: frame.name,
    cli_args: cliArgs(),
    env: envArgs(),
  };
  const res = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    els.status.textContent = "Save failed";
    return;
  }
  const data = await res.json();
  els.status.textContent = `Saved ${data.path}`;
}

async function init() {
  const res = await fetch("/api/frames");
  if (!res.ok) {
    els.status.textContent = await res.text();
    return;
  }
  const data = await res.json();
  state.frames = data.frames;
  state.settings = data.settings;
  state.initialSettings = { ...data.settings };
  state.layerSettings = data.layer_settings;
  state.renderDir = data.render_dir;
  els.renderDir.textContent = data.render_dir;
  for (const [index, frame] of state.frames.entries()) {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = `${frame.name} · source ${String(frame.source_frame).padStart(3, "0")}`;
    els.frameSelect.appendChild(option);
  }
  buildControls();
  updateCommandText();
  await loadFrame(0);
}

document.getElementById("prevBtn").addEventListener("click", () => loadFrame((state.currentIndex - 1 + state.frames.length) % state.frames.length));
document.getElementById("nextBtn").addEventListener("click", () => loadFrame((state.currentIndex + 1) % state.frames.length));
els.frameSelect.addEventListener("change", () => loadFrame(parseInt(els.frameSelect.value, 10)));
document.getElementById("resetBtn").addEventListener("click", () => {
  state.settings = { ...state.initialSettings };
  buildControls();
  updateCommandText();
  render();
});
document.getElementById("saveBtn").addEventListener("click", saveSettings);
document.getElementById("copyArgsBtn").addEventListener("click", async () => {
  await navigator.clipboard.writeText(cliArgs());
  els.status.textContent = "Copied CLI args";
});
document.getElementById("copyEnvBtn").addEventListener("click", async () => {
  await navigator.clipboard.writeText(envArgs());
  els.status.textContent = "Copied env";
});
init();
</script>
</body>
</html>
"""


class PreviewServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        render_dir: Path,
        frames: list[dict[str, Any]],
        settings: dict[str, Any],
        layer_settings: dict[str, Any],
    ):
        super().__init__(server_address, PreviewHandler)
        self.render_dir = render_dir
        self.frames = frames
        self.settings = settings
        self.layer_settings = layer_settings
        self.started_at = time.time()


class PreviewHandler(BaseHTTPRequestHandler):
    server: PreviewServer

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = INDEX_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/frames":
            frames = []
            for item in self.server.frames:
                frames.append(
                    {
                        "name": item["name"],
                        "output_index": item["output_index"],
                        "source_frame": item["source_frame"],
                        "has_background": item["background_path"] is not None,
                        "has_current": item["current_path"] is not None,
                    }
                )
            json_response(
                self,
                {
                    "render_dir": str(self.server.render_dir),
                    "frames": frames,
                    "settings": self.server.settings,
                    "layer_settings": self.server.layer_settings,
                },
            )
            return
        if parsed.path == "/image":
            qs = parse_qs(parsed.query)
            try:
                index = int(qs.get("idx", ["0"])[0])
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            kind = qs.get("kind", [""])[0]
            if index < 0 or index >= len(self.server.frames):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            key_by_kind = {
                "asset": "asset_path",
                "alpha": "alpha_path",
                "background": "background_path",
                "current": "current_path",
            }
            key = key_by_kind.get(kind)
            if key is None:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            path = self.server.frames[index].get(key)
            if path is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            serve_file(self, Path(path))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/settings":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        path = self.server.render_dir / "asset_color_tuning.json"
        payload["saved_at_unix"] = time.time()
        payload["render_dir"] = str(self.server.render_dir)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, path)
        self.server.settings = dict(DEFAULT_SETTINGS)
        self.server.settings.update(payload.get("settings", {}))
        json_response(self, {"path": str(path)})


def main() -> None:
    args = parse_args()
    render_dir = resolve_render_dir(args.render_dir, args.camera)
    summary = load_summary(render_dir)
    frames = build_frame_records(render_dir, args.gs_para_dir)
    layer_settings = settings_from_render_adjustment(summary) or {
        "brightness": 1.0,
        "exposure": 0.0,
        "contrast": 1.0,
        "saturation": 1.0,
        "gamma": 1.0,
        "red": 1.0,
        "green": 1.0,
        "blue": 1.0,
    }
    settings = read_settings(render_dir, summary)
    server = PreviewServer((args.host, args.port), render_dir, frames, settings, layer_settings)
    url = f"http://{args.host}:{args.port}/"
    print(f"Serving {render_dir}")
    print(f"Open {url}")
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
