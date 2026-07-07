#!/usr/bin/env python3
"""Browser UI for per-asset soft color-region tuning."""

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
DEFAULT_RENDER_DIR = PROJECT_ROOT / "output/20260706_163931/render/CAM_FRONT"
CAMERA_ORDER = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
]
DEFAULT_RULE_ADJUSTMENT = {
    "brightness": 1.0,
    "exposure": 0.0,
    "contrast": 1.0,
    "saturation": 1.0,
    "gamma": 1.0,
    "rgb_multiplier": [1.0, 1.0, 1.0],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-dir", type=Path, default=DEFAULT_RENDER_DIR)
    parser.add_argument("--gs-para-dir", type=Path, default=None)
    parser.add_argument("--camera", default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open-browser", action="store_true")
    return parser.parse_args()


def resolve_render_dir(path: Path, camera: str | None) -> Path:
    render_dir = path.expanduser().resolve()
    if (render_dir / "frames").is_dir():
        return render_dir
    for camera_name in ([camera] if camera else CAMERA_ORDER):
        if not camera_name:
            continue
        candidate = render_dir / camera_name
        if (candidate / "frames").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(f"No frames directory found under {render_dir}")


def load_summary(render_dir: Path) -> dict[str, Any]:
    path = render_dir / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def find_current_dir(frames_dir: Path) -> Path | None:
    for name in [
        "original_with_inserted_asset_sam_occluded",
        "original_with_inserted_asset",
        "original_with_inserted_asset_vehicle_affine",
        "insert_render",
    ]:
        candidate = frames_dir / name
        if candidate.is_dir():
            return candidate
    return None


def build_frame_records(render_dir: Path, gs_para_override: Path | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frames_dir = render_dir / "frames"
    asset_dir = frames_dir / "asset_only"
    alpha_dir = frames_dir / "asset_alpha"
    if not asset_dir.is_dir() or not alpha_dir.is_dir():
        raise FileNotFoundError(
            "Need frames/asset_only and frames/asset_alpha. "
            "Run v005 with RENDER_FRAME_EXPORT_PROFILE=composite_with_asset_layers KEEP_RENDER=1."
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
    bboxes_by_output_index = {
        int(item["output_index"]): list(item.get("bboxes", []))
        for item in per_frame
        if "output_index" in item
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
        vehicles = []
        for box in bboxes_by_output_index.get(output_index, []):
            bbox = box.get("bbox_2d_scaled") or box.get("bbox_2d")
            if not bbox:
                continue
            vehicles.append(
                {
                    "insertion_index": int(box.get("insertion_index", len(vehicles))),
                    "asset_id": str(box.get("asset_id", "")),
                    "bbox": [float(v) for v in bbox],
                    "depth_center_m": float(box.get("depth_center_m", 1e9)),
                    "depth_min_m": float(box.get("depth_min_m", 1e9)),
                    "visible_ratio_estimate": float(box.get("visible_ratio_estimate", 1.0)),
                }
            )
        records.append(
            {
                "name": asset_path.name,
                "output_index": output_index,
                "source_frame": source_frame,
                "asset_path": asset_path.resolve(),
                "alpha_path": alpha_path.resolve(),
                "background_path": background_path,
                "current_path": current_path,
                "vehicles": vehicles,
            }
        )
    if not records:
        raise RuntimeError(f"No matching asset/alpha PNG frames found in {render_dir}")
    return records, summary


def default_config() -> dict[str, Any]:
    return {
        "version": 1,
        "description": "Per-asset soft color-region tuning. Rules preserve local color distribution by applying transforms to similar source colors.",
        "assets": {},
    }


def read_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return default_config()
    data = json.loads(path.read_text(encoding="utf-8"))
    config = default_config()
    config.update(data)
    config.setdefault("assets", {})
    return config


def json_response(handler: BaseHTTPRequestHandler, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def serve_file(handler: BaseHTTPRequestHandler, path: Path) -> None:
    if not path or not path.exists() or not path.is_file():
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
<title>Asset Palette Tuning</title>
<style>
:root {
  --bg:#f4f5f2; --panel:#fff; --ink:#1f2623; --muted:#66716c; --line:#cfd7d2;
  --accent:#2f7d68; --warn:#a45c1c;
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
button,input,select,textarea { font:inherit; }
.app { display:grid; grid-template-columns:420px minmax(0,1fr); min-height:100vh; }
.side { padding:16px; background:#fbfcfa; border-right:1px solid var(--line); overflow:auto; }
.main { padding:16px; overflow:auto; }
h1 { margin:0 0 12px; font-size:18px; line-height:1.2; letter-spacing:0; }
.meta { color:var(--muted); display:grid; gap:4px; margin-bottom:12px; }
.row { display:grid; grid-template-columns:110px minmax(0,1fr); gap:8px; align-items:center; margin:8px 0; }
select, input[type="number"], textarea { width:100%; border:1px solid var(--line); border-radius:6px; background:#fff; color:var(--ink); padding:6px 8px; }
button { border:1px solid var(--line); border-radius:6px; min-height:34px; background:#fff; color:var(--ink); padding:6px 10px; cursor:pointer; }
button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
button:hover { border-color:var(--accent); }
.buttons { display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; margin:10px 0; }
.control { display:grid; grid-template-columns:96px minmax(110px,1fr) 70px; gap:8px; align-items:center; padding:6px 0; border-top:1px solid #e5eae6; }
.control label { color:var(--muted); }
.control input[type="range"] { width:100%; accent-color:var(--accent); }
.control input[type="number"] { width:70px; }
.swatch { width:44px; height:28px; border:1px solid var(--line); border-radius:4px; background:#888; }
.canvases { display:grid; grid-template-columns:minmax(0,1fr) 360px; gap:14px; align-items:start; }
.panel { border:1px solid var(--line); border-radius:8px; background:#fff; padding:10px; }
.panel h2 { margin:0 0 8px; font-size:13px; color:var(--muted); letter-spacing:0; }
canvas { display:block; width:100%; height:auto; background:#111; border-radius:4px; }
.stack { display:grid; gap:14px; }
textarea { min-height:110px; resize:vertical; }
.status { min-height:22px; color:var(--warn); margin-top:8px; }
@media (max-width:960px) { .app { grid-template-columns:1fr; } .side { border-right:0; border-bottom:1px solid var(--line); } .canvases { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div class="app">
  <aside class="side">
    <h1>Asset Palette Tuning</h1>
    <div class="meta">
      <div id="renderDir"></div>
      <div id="configPath"></div>
      <div id="clickInfo">Click vehicle pixels to set the source color.</div>
    </div>
    <div class="row"><label>Frame</label><select id="frameSelect"></select></div>
    <div class="row"><label>Vehicle</label><select id="vehicleSelect"></select></div>
    <div class="row"><label>Rule</label><select id="ruleSelect"></select></div>
    <div class="buttons">
      <button id="newRuleBtn">New</button>
      <button id="deleteRuleBtn">Delete</button>
      <button class="primary" id="saveBtn">Save</button>
    </div>
    <div class="row"><label>Source</label><div style="display:flex; gap:8px; align-items:center;"><div class="swatch" id="sourceSwatch"></div><span id="sourceText"></span></div></div>
    <div id="controls"></div>
    <div class="buttons">
      <button id="copyEnvBtn">Copy Env</button>
      <button id="copyArgsBtn">Copy Args</button>
      <button id="resetBtn">Reload</button>
    </div>
    <textarea id="commandText" readonly></textarea>
    <div class="status" id="status"></div>
  </aside>
  <main class="main">
    <div class="canvases">
      <section class="panel">
        <h2>Tuned Composite</h2>
        <canvas id="previewCanvas"></canvas>
      </section>
      <div class="stack">
        <section class="panel">
          <h2>Selection Mask</h2>
          <canvas id="maskCanvas"></canvas>
        </section>
        <section class="panel">
          <h2>Current Render</h2>
          <canvas id="currentCanvas"></canvas>
        </section>
      </div>
    </div>
  </main>
</div>
<script>
const controlDefs = [
  ["radius","Radius",0.005,0.80,0.005],
  ["softness","Softness",0.005,0.80,0.005],
  ["strength","Strength",0.0,1.0,0.01],
  ["brightness","Brightness",0.20,1.80,0.01],
  ["exposure","Exposure",-2.50,2.00,0.05],
  ["contrast","Contrast",0.30,1.80,0.01],
  ["saturation","Saturation",0.0,2.0,0.01],
  ["gamma","Gamma",0.50,2.50,0.01],
  ["red","Red",0.30,2.00,0.01],
  ["green","Green",0.30,2.00,0.01],
  ["blue","Blue",0.30,2.00,0.01],
];
const state = { frames:[], config:{assets:{}}, currentIndex:0, selectedVehicle:null, activeRuleId:null, images:{}, imageData:null, configPath:"" };
const els = {
  renderDir:document.getElementById("renderDir"), configPath:document.getElementById("configPath"),
  clickInfo:document.getElementById("clickInfo"), frameSelect:document.getElementById("frameSelect"),
  vehicleSelect:document.getElementById("vehicleSelect"), ruleSelect:document.getElementById("ruleSelect"),
  controls:document.getElementById("controls"), sourceSwatch:document.getElementById("sourceSwatch"),
  sourceText:document.getElementById("sourceText"), status:document.getElementById("status"),
  commandText:document.getElementById("commandText"), previewCanvas:document.getElementById("previewCanvas"),
  maskCanvas:document.getElementById("maskCanvas"), currentCanvas:document.getElementById("currentCanvas"),
};
function clamp(v, lo, hi){ return Math.min(hi, Math.max(lo, v)); }
function fmt(v){ return Number(v).toFixed(4).replace(/0+$/,"").replace(/\.$/,".0"); }
function uid(){ return `rule_${Date.now()}_${Math.floor(Math.random()*100000)}`; }
function defaultRule(assetId){
  return { id:uid(), name:"rule", enabled:true, source_rgb:[0.5,0.5,0.5], radius:0.08, softness:0.08, strength:1.0,
    adjustment:{brightness:1, exposure:0, contrast:1, saturation:1, gamma:1, rgb_multiplier:[1,1,1]}, asset_id:assetId };
}
function currentFrame(){ return state.frames[state.currentIndex]; }
function assetConfig(assetId){
  state.config.assets ||= {};
  state.config.assets[assetId] ||= { rules:[] };
  state.config.assets[assetId].rules ||= [];
  return state.config.assets[assetId];
}
function activeRule(){
  const v = state.selectedVehicle;
  if (!v) return null;
  return assetConfig(v.asset_id).rules.find(r => r.id === state.activeRuleId) || null;
}
function vehicleLabel(v){ return `${v.insertion_index}:${v.asset_id} depth=${fmt(v.depth_center_m)}`; }
function adjustmentFromRule(rule){
  const a = rule.adjustment || {};
  const rgb = a.rgb_multiplier || [1,1,1];
  return { brightness:+(a.brightness ?? 1), exposure:+(a.exposure ?? 0), contrast:+(a.contrast ?? 1),
    saturation:+(a.saturation ?? 1), gamma:+(a.gamma ?? 1), red:+(rgb[0] ?? 1), green:+(rgb[1] ?? 1), blue:+(rgb[2] ?? 1) };
}
function writeAdjustmentToRule(rule, values){
  rule.radius = +(values.radius ?? rule.radius);
  rule.softness = +(values.softness ?? rule.softness);
  rule.strength = +(values.strength ?? rule.strength);
  rule.adjustment = {
    brightness:+values.brightness, exposure:+values.exposure, contrast:+values.contrast,
    saturation:+values.saturation, gamma:+values.gamma,
    rgb_multiplier:[+values.red,+values.green,+values.blue],
  };
}
function ruleValues(rule){ return Object.assign({radius:rule.radius, softness:rule.softness, strength:rule.strength}, adjustmentFromRule(rule)); }
function setStatus(text){ els.status.textContent = text; }
function updateCommands(){
  const cfg = state.configPath;
  els.commandText.value = `ASSET_COLOR_TUNING_CONFIG="${cfg}"\n\n--asset-color-tuning-config "${cfg}"`;
}
function buildFrameSelect(){
  els.frameSelect.innerHTML = "";
  state.frames.forEach((frame, i) => {
    const option = document.createElement("option");
    option.value = String(i);
    option.textContent = `${frame.name} source=${String(frame.source_frame).padStart(3,"0")}`;
    els.frameSelect.appendChild(option);
  });
}
function buildVehicleSelect(){
  els.vehicleSelect.innerHTML = "";
  const frame = currentFrame();
  frame.vehicles.forEach((v, i) => {
    const option = document.createElement("option");
    option.value = String(i);
    option.textContent = vehicleLabel(v);
    els.vehicleSelect.appendChild(option);
  });
  state.selectedVehicle = frame.vehicles[0] || null;
}
function buildRuleSelect(){
  els.ruleSelect.innerHTML = "";
  const v = state.selectedVehicle;
  if (!v) return;
  const rules = assetConfig(v.asset_id).rules;
  rules.forEach((rule, i) => {
    const option = document.createElement("option");
    option.value = rule.id;
    option.textContent = `${i}: ${rule.name || rule.id}`;
    els.ruleSelect.appendChild(option);
  });
  if (!rules.find(r => r.id === state.activeRuleId)) state.activeRuleId = rules[0]?.id || null;
  if (state.activeRuleId) els.ruleSelect.value = state.activeRuleId;
}
function buildControls(){
  els.controls.innerHTML = "";
  const rule = activeRule();
  const values = rule ? ruleValues(rule) : {};
  for (const [key,label,min,max,step] of controlDefs){
    const row = document.createElement("div"); row.className = "control";
    const lab = document.createElement("label"); lab.textContent = label;
    const range = document.createElement("input"); range.type = "range"; range.min = min; range.max = max; range.step = step; range.disabled = !rule;
    const num = document.createElement("input"); num.type = "number"; num.min = min; num.max = max; num.step = step; num.disabled = !rule;
    const value = values[key] ?? (key === "strength" ? 1 : key === "radius" || key === "softness" ? 0.08 : key === "exposure" ? 0 : 1);
    range.value = value; num.value = value;
    const setValue = raw => {
      const active = activeRule(); if (!active) return;
      const next = ruleValues(active); next[key] = clamp(parseFloat(raw), min, max);
      writeAdjustmentToRule(active, next);
      range.value = next[key]; num.value = next[key];
      updateRuleHeader(); render();
    };
    range.addEventListener("input", () => setValue(range.value));
    num.addEventListener("input", () => setValue(num.value));
    row.append(lab, range, num); els.controls.appendChild(row);
  }
  updateRuleHeader();
}
function updateRuleHeader(){
  const rule = activeRule();
  if (!rule) { els.sourceSwatch.style.background = "#888"; els.sourceText.textContent = "no rule"; return; }
  const [r,g,b] = rule.source_rgb;
  els.sourceSwatch.style.background = `rgb(${Math.round(r*255)},${Math.round(g*255)},${Math.round(b*255)})`;
  els.sourceText.textContent = `${fmt(r)}, ${fmt(g)}, ${fmt(b)}`;
  updateCommands();
}
function loadImage(url){
  return new Promise((resolve,reject) => {
    if (!url) { resolve(null); return; }
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load ${url}`));
    img.src = `${url}&t=${Date.now()}`;
  });
}
function imageData(img,w,h){
  const c = document.createElement("canvas"); c.width=w; c.height=h;
  const ctx = c.getContext("2d", {willReadFrequently:true}); ctx.drawImage(img,0,0,w,h);
  return ctx.getImageData(0,0,w,h);
}
function drawToCanvas(canvas,img){
  if (!img) return;
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  canvas.getContext("2d").drawImage(img,0,0);
}
async function loadFrame(index){
  state.currentIndex = index;
  els.frameSelect.value = String(index);
  buildVehicleSelect();
  buildRuleSelect();
  buildControls();
  const frame = currentFrame();
  const urls = {
    asset:`/image?idx=${index}&kind=asset`,
    alpha:`/image?idx=${index}&kind=alpha`,
    background: frame.has_background ? `/image?idx=${index}&kind=background` : null,
    current: frame.has_current ? `/image?idx=${index}&kind=current` : null,
  };
  const [asset,alpha,background,current] = await Promise.all([loadImage(urls.asset),loadImage(urls.alpha),loadImage(urls.background),loadImage(urls.current)]);
  state.images = {asset,alpha,background,current};
  drawToCanvas(els.currentCanvas, current || background);
  prepareImageData(); render();
}
function prepareImageData(){
  const {asset,alpha,background,current} = state.images;
  const w = asset.naturalWidth, h = asset.naturalHeight;
  state.imageData = {
    w,h,
    asset:imageData(asset,w,h).data,
    alpha:imageData(alpha,w,h).data,
    bg:imageData(background || current,w,h).data,
    hasBackground:Boolean(background),
  };
}
function vehicleAt(x,y){
  const data = state.imageData; if (!data) return null;
  const i = (Math.floor(y)*data.w + Math.floor(x))*4;
  if ((data.alpha[i] || 0) < 3) return null;
  let best = null;
  for (const v of currentFrame().vehicles){
    const [x1,y1,x2,y2] = v.bbox;
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
      if (!best || v.depth_center_m < best.depth_center_m) best = v;
    }
  }
  return best;
}
function adjustedRgb(r,g,b,a){
  r *= a.brightness * Math.pow(2,a.exposure);
  g *= a.brightness * Math.pow(2,a.exposure);
  b *= a.brightness * Math.pow(2,a.exposure);
  r = (r - 0.5) * a.contrast + 0.5;
  g = (g - 0.5) * a.contrast + 0.5;
  b = (b - 0.5) * a.contrast + 0.5;
  const gray = r*0.299 + g*0.587 + b*0.114;
  r = gray + (r-gray)*a.saturation; g = gray + (g-gray)*a.saturation; b = gray + (b-gray)*a.saturation;
  r *= a.red; g *= a.green; b *= a.blue;
  r = Math.pow(clamp(r,0,1), Math.max(0.000001,a.gamma));
  g = Math.pow(clamp(g,0,1), Math.max(0.000001,a.gamma));
  b = Math.pow(clamp(b,0,1), Math.max(0.000001,a.gamma));
  return [r,g,b];
}
function ruleWeight(rgb, rule){
  const c = rule.source_rgb || [0.5,0.5,0.5];
  const d = Math.hypot(rgb[0]-c[0], rgb[1]-c[1], rgb[2]-c[2]);
  const radius = Math.max(0.000001, rule.radius ?? 0.08);
  const softness = Math.max(0.000001, rule.softness ?? 0.08);
  let w = 1 - clamp((d-radius)/softness,0,1);
  w = w*w*(3-2*w);
  return w * clamp(rule.strength ?? 1,0,1);
}
function applyRules(rgb, assetId){
  const rules = (state.config.assets?.[assetId]?.rules || []).filter(r => r.enabled !== false);
  let out = rgb.slice();
  for (const rule of rules){
    const w = ruleWeight(rgb, rule);
    if (w <= 0) continue;
    const adj = adjustmentFromRule(rule);
    const tuned = adjustedRgb(out[0],out[1],out[2],adj);
    out = [out[0]*(1-w)+tuned[0]*w, out[1]*(1-w)+tuned[1]*w, out[2]*(1-w)+tuned[2]*w];
  }
  return out;
}
function render(){
  const data = state.imageData; if (!data) return;
  const out = new ImageData(data.w,data.h);
  const mask = new ImageData(data.w,data.h);
  const active = activeRule();
  for (let y=0; y<data.h; y++){
    for (let x=0; x<data.w; x++){
      const i = (y*data.w+x)*4;
      const a = data.alpha[i]/255;
      let br = data.bg[i]/255, bg = data.bg[i+1]/255, bb = data.bg[i+2]/255;
      let ar=0, ag=0, ab=0, assetId=null, selectedWeight=0;
      if (a > 0.001){
        ar = clamp((data.asset[i]/255)/a,0,1);
        ag = clamp((data.asset[i+1]/255)/a,0,1);
        ab = clamp((data.asset[i+2]/255)/a,0,1);
        if (!data.hasBackground && a < 0.98){
          br = clamp((br-ar*a)/(1-a),0,1); bg = clamp((bg-ag*a)/(1-a),0,1); bb = clamp((bb-ab*a)/(1-a),0,1);
        }
        const v = vehicleAt(x,y); assetId = v?.asset_id;
        if (assetId) [ar,ag,ab] = applyRules([ar,ag,ab], assetId);
        if (active && state.selectedVehicle && assetId === state.selectedVehicle.asset_id) {
          selectedWeight = ruleWeight([clamp((data.asset[i]/255)/a,0,1), clamp((data.asset[i+1]/255)/a,0,1), clamp((data.asset[i+2]/255)/a,0,1)], active);
        }
      }
      out.data[i] = Math.round((ar*a + br*(1-a))*255);
      out.data[i+1] = Math.round((ag*a + bg*(1-a))*255);
      out.data[i+2] = Math.round((ab*a + bb*(1-a))*255);
      out.data[i+3] = 255;
      mask.data[i] = Math.round(40 + selectedWeight*215);
      mask.data[i+1] = Math.round(40 + selectedWeight*120);
      mask.data[i+2] = Math.round(40);
      mask.data[i+3] = 255;
    }
  }
  for (const [canvas,img] of [[els.previewCanvas,out],[els.maskCanvas,mask]]){
    canvas.width=data.w; canvas.height=data.h; canvas.getContext("2d").putImageData(img,0,0);
  }
}
function canvasClick(ev){
  const data = state.imageData; if (!data) return;
  const rect = els.previewCanvas.getBoundingClientRect();
  const x = Math.floor((ev.clientX - rect.left) * data.w / rect.width);
  const y = Math.floor((ev.clientY - rect.top) * data.h / rect.height);
  const v = vehicleAt(x,y);
  if (!v){ setStatus("Click inside a visible inserted vehicle."); return; }
  state.selectedVehicle = v;
  const frameVehicles = currentFrame().vehicles;
  els.vehicleSelect.value = String(frameVehicles.findIndex(item => item.insertion_index === v.insertion_index));
  let rule = activeRule();
  if (!rule || rule.asset_id !== v.asset_id) {
    rule = defaultRule(v.asset_id);
    rule.name = `color ${assetConfig(v.asset_id).rules.length}`;
    assetConfig(v.asset_id).rules.push(rule);
    state.activeRuleId = rule.id;
  }
  const i = (y*data.w+x)*4;
  const a = Math.max(data.alpha[i]/255, 0.001);
  rule.source_rgb = [clamp((data.asset[i]/255)/a,0,1), clamp((data.asset[i+1]/255)/a,0,1), clamp((data.asset[i+2]/255)/a,0,1)];
  els.clickInfo.textContent = `Picked ${v.asset_id} at x=${x}, y=${y}`;
  buildRuleSelect(); buildControls(); render();
}
async function saveConfig(){
  const payload = { config: state.config };
  const res = await fetch("/api/tuning", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
  if (!res.ok){ setStatus("Save failed"); return; }
  const data = await res.json(); state.configPath = data.path; els.configPath.textContent = data.path; updateCommands(); setStatus(`Saved ${data.path}`);
}
async function init(){
  const res = await fetch("/api/state");
  if (!res.ok){ setStatus(await res.text()); return; }
  const payload = await res.json();
  state.frames = payload.frames; state.config = payload.config || {assets:{}}; state.config.assets ||= {}; state.configPath = payload.config_path;
  els.renderDir.textContent = payload.render_dir; els.configPath.textContent = payload.config_path;
  buildFrameSelect(); updateCommands(); await loadFrame(0);
}
els.frameSelect.addEventListener("change", () => loadFrame(parseInt(els.frameSelect.value,10)));
els.vehicleSelect.addEventListener("change", () => {
  state.selectedVehicle = currentFrame().vehicles[parseInt(els.vehicleSelect.value,10)] || null;
  state.activeRuleId = assetConfig(state.selectedVehicle?.asset_id || "").rules[0]?.id || null;
  buildRuleSelect(); buildControls(); render();
});
els.ruleSelect.addEventListener("change", () => { state.activeRuleId = els.ruleSelect.value; buildControls(); render(); });
document.getElementById("newRuleBtn").addEventListener("click", () => {
  if (!state.selectedVehicle) return;
  const cfg = assetConfig(state.selectedVehicle.asset_id); const rule = defaultRule(state.selectedVehicle.asset_id);
  rule.name = `color ${cfg.rules.length}`; cfg.rules.push(rule); state.activeRuleId = rule.id;
  buildRuleSelect(); buildControls(); render();
});
document.getElementById("deleteRuleBtn").addEventListener("click", () => {
  if (!state.selectedVehicle || !state.activeRuleId) return;
  const cfg = assetConfig(state.selectedVehicle.asset_id);
  cfg.rules = cfg.rules.filter(r => r.id !== state.activeRuleId);
  state.activeRuleId = cfg.rules[0]?.id || null;
  buildRuleSelect(); buildControls(); render();
});
document.getElementById("saveBtn").addEventListener("click", saveConfig);
document.getElementById("copyEnvBtn").addEventListener("click", async () => { await navigator.clipboard.writeText(`ASSET_COLOR_TUNING_CONFIG="${state.configPath}"`); setStatus("Copied env"); });
document.getElementById("copyArgsBtn").addEventListener("click", async () => { await navigator.clipboard.writeText(`--asset-color-tuning-config "${state.configPath}"`); setStatus("Copied args"); });
document.getElementById("resetBtn").addEventListener("click", () => location.reload());
els.previewCanvas.addEventListener("click", canvasClick);
init();
</script>
</body>
</html>
"""


class PaletteServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        render_dir: Path,
        frames: list[dict[str, Any]],
        config_path: Path,
        config: dict[str, Any],
        summary: dict[str, Any],
    ) -> None:
        super().__init__(server_address, PaletteHandler)
        self.render_dir = render_dir
        self.frames = frames
        self.config_path = config_path
        self.config = config
        self.summary = summary


class PaletteHandler(BaseHTTPRequestHandler):
    server: PaletteServer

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
        if parsed.path == "/api/state":
            frames = []
            for item in self.server.frames:
                frames.append(
                    {
                        "name": item["name"],
                        "output_index": item["output_index"],
                        "source_frame": item["source_frame"],
                        "has_background": item["background_path"] is not None,
                        "has_current": item["current_path"] is not None,
                        "vehicles": item["vehicles"],
                    }
                )
            json_response(
                self,
                {
                    "render_dir": str(self.server.render_dir),
                    "config_path": str(self.server.config_path),
                    "config": self.server.config,
                    "frames": frames,
                    "asset_color_adjustment": self.server.summary.get("asset_color_adjustment"),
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
            key_by_kind = {
                "asset": "asset_path",
                "alpha": "alpha_path",
                "background": "background_path",
                "current": "current_path",
            }
            key = key_by_kind.get(kind)
            if key is None or index < 0 or index >= len(self.server.frames):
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
        if parsed.path != "/api/tuning":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        config = default_config()
        config.update(payload.get("config", {}))
        config.setdefault("assets", {})
        config["saved_at_unix"] = time.time()
        config["render_dir"] = str(self.server.render_dir)
        tmp_path = self.server.config_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, self.server.config_path)
        self.server.config = config
        json_response(self, {"path": str(self.server.config_path)})


def main() -> None:
    args = parse_args()
    render_dir = resolve_render_dir(args.render_dir, args.camera)
    frames, summary = build_frame_records(render_dir, args.gs_para_dir)
    config_path = args.config.expanduser().resolve() if args.config else (render_dir / "asset_palette_tuning.json")
    config = read_config(config_path)
    server = PaletteServer((args.host, args.port), render_dir, frames, config_path, config, summary)
    url = f"http://{args.host}:{args.port}/"
    print(f"Serving {render_dir}")
    print(f"Config {config_path}")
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
