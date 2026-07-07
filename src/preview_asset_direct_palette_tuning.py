#!/usr/bin/env python3
"""Browser UI for per-vehicle asset palette tuning without scene composites."""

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
DEFAULT_MANIFEST = PROJECT_ROOT / "output/asset_manifest_13_665F_gs0p5x.json"
DEFAULT_CONFIG = PROJECT_ROOT / "output/asset_palette_tuning/asset_palette_tuning.json"
VIEW_ORDER = [
    "front",
    "front_right",
    "right",
    "rear_right",
    "rear",
    "left",
    "front_high",
    "top_oblique",
    "contact_sheet",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open-browser", action="store_true")
    return parser.parse_args()


def default_config() -> dict[str, Any]:
    return {
        "version": 1,
        "description": "Per-asset soft color-region tuning. Rules preserve local color distribution by transforming colors close to source_rgb.",
        "assets": {},
    }


def read_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return default_config()
    config = default_config()
    config.update(json.loads(path.read_text(encoding="utf-8")))
    config.setdefault("assets", {})
    return config


def resolve_path(path_value: str | Path, manifest_path: Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    for root in [manifest_path.parent, PROJECT_ROOT, PROJECT_ROOT.parent]:
        candidate = root / path
        if candidate.exists():
            return candidate.resolve()
    return path.resolve()


def collect_asset_views(asset: dict[str, Any], manifest_path: Path) -> list[dict[str, str]]:
    views_dir_raw = asset.get("views_dir")
    if not views_dir_raw:
        return []
    views_dir = resolve_path(views_dir_raw, manifest_path)
    views = []
    for view_name in VIEW_ORDER:
        path = views_dir / f"{view_name}.png"
        if path.exists():
            views.append({"name": view_name, "path": str(path.resolve())})
    extra = sorted(
        path
        for path in views_dir.glob("*.png")
        if path.stem not in {view["name"] for view in views}
    )
    for path in extra:
        views.append({"name": path.stem, "path": str(path.resolve())})
    return views


def load_assets(manifest_path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = []
    for asset in manifest.get("assets", []):
        if asset.get("status") != "ready":
            continue
        views = collect_asset_views(asset, manifest_path)
        if not views:
            continue
        assets.append(
            {
                "asset_id": asset["asset_id"],
                "group": asset.get("group", ""),
                "source_hint": asset.get("source_hint", ""),
                "gaussian_count": asset.get("gaussian_count"),
                "views": views,
            }
        )
    if not assets:
        raise RuntimeError(f"No ready assets with preview views found in {manifest_path}")
    return assets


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
<title>Vehicle Asset Palette Tuning</title>
<style>
:root { --bg:#f4f5f2; --panel:#fff; --ink:#1e2522; --muted:#66716c; --line:#cfd7d2; --accent:#2f7d68; --warn:#a05f20; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
button,input,select,textarea { font:inherit; }
.app { display:grid; grid-template-columns:430px minmax(0,1fr); min-height:100vh; }
.side { background:#fbfcfa; border-right:1px solid var(--line); padding:16px; overflow:auto; }
.main { padding:16px; overflow:auto; }
h1 { margin:0 0 12px; font-size:18px; line-height:1.2; letter-spacing:0; }
.meta { color:var(--muted); display:grid; gap:4px; margin-bottom:12px; }
.row { display:grid; grid-template-columns:106px minmax(0,1fr); gap:8px; align-items:center; margin:8px 0; }
select,input[type=number],textarea { width:100%; border:1px solid var(--line); border-radius:6px; background:#fff; color:var(--ink); padding:6px 8px; }
button { border:1px solid var(--line); border-radius:6px; min-height:34px; background:#fff; color:var(--ink); padding:6px 10px; cursor:pointer; }
button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
button:hover { border-color:var(--accent); }
.buttons { display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; margin:10px 0; }
.control { display:grid; grid-template-columns:96px minmax(110px,1fr) 70px; gap:8px; align-items:center; padding:6px 0; border-top:1px solid #e5eae6; }
.control label { color:var(--muted); }
.control input[type=range] { width:100%; accent-color:var(--accent); }
.control input[type=number] { width:70px; }
.swatch { width:44px; height:28px; border:1px solid var(--line); border-radius:4px; background:#888; }
.canvases { display:grid; grid-template-columns:minmax(0,1fr) 360px; gap:14px; align-items:start; }
.panel { border:1px solid var(--line); border-radius:8px; background:#fff; padding:10px; }
.panel h2 { margin:0 0 8px; font-size:13px; color:var(--muted); letter-spacing:0; }
canvas { display:block; width:100%; height:auto; background:#111; border-radius:4px; }
.stack { display:grid; gap:14px; }
textarea { min-height:116px; resize:vertical; }
.status { min-height:22px; color:var(--warn); margin-top:8px; }
@media (max-width:960px) { .app { grid-template-columns:1fr; } .side { border-right:0; border-bottom:1px solid var(--line); } .canvases { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div class="app">
  <aside class="side">
    <h1>Vehicle Asset Palette Tuning</h1>
    <div class="meta">
      <div id="manifestPath"></div>
      <div id="configPath"></div>
      <div id="pickInfo">Pick an asset and click a vehicle color.</div>
    </div>
    <div class="row"><label>Vehicle</label><select id="assetSelect"></select></div>
    <div class="row"><label>View</label><select id="viewSelect"></select></div>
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
      <button id="reloadBtn">Reload</button>
    </div>
    <textarea id="commandText" readonly></textarea>
    <div class="status" id="status"></div>
  </aside>
  <main class="main">
    <div class="canvases">
      <section class="panel"><h2>Tuned Asset View</h2><canvas id="previewCanvas"></canvas></section>
      <div class="stack">
        <section class="panel"><h2>Selection Mask</h2><canvas id="maskCanvas"></canvas></section>
        <section class="panel"><h2>Original View</h2><canvas id="originalCanvas"></canvas></section>
      </div>
    </div>
  </main>
</div>
<script>
const controlDefs = [
  ["radius","Radius",0.005,0.80,0.005], ["softness","Softness",0.005,0.80,0.005],
  ["strength","Strength",0.0,1.0,0.01], ["brightness","Brightness",0.20,1.80,0.01],
  ["exposure","Exposure",-2.50,2.00,0.05], ["contrast","Contrast",0.30,1.80,0.01],
  ["saturation","Saturation",0.0,2.0,0.01], ["gamma","Gamma",0.50,2.50,0.01],
  ["red","Red",0.30,2.00,0.01], ["green","Green",0.30,2.00,0.01], ["blue","Blue",0.30,2.00,0.01],
];
const state = { assets:[], config:{assets:{}}, assetIndex:0, viewIndex:0, activeRuleId:null, image:null, imageData:null, configPath:"" };
const els = {
  manifestPath:document.getElementById("manifestPath"), configPath:document.getElementById("configPath"), pickInfo:document.getElementById("pickInfo"),
  assetSelect:document.getElementById("assetSelect"), viewSelect:document.getElementById("viewSelect"), ruleSelect:document.getElementById("ruleSelect"),
  controls:document.getElementById("controls"), sourceSwatch:document.getElementById("sourceSwatch"), sourceText:document.getElementById("sourceText"),
  commandText:document.getElementById("commandText"), status:document.getElementById("status"),
  previewCanvas:document.getElementById("previewCanvas"), maskCanvas:document.getElementById("maskCanvas"), originalCanvas:document.getElementById("originalCanvas"),
};
function clamp(v,lo,hi){ return Math.min(hi, Math.max(lo, v)); }
function fmt(v){ return Number(v).toFixed(4).replace(/0+$/,"").replace(/\.$/,".0"); }
function uid(){ return `rule_${Date.now()}_${Math.floor(Math.random()*100000)}`; }
function asset(){ return state.assets[state.assetIndex]; }
function view(){ return asset().views[state.viewIndex]; }
function assetConfig(assetId){ state.config.assets ||= {}; state.config.assets[assetId] ||= {rules:[]}; state.config.assets[assetId].rules ||= []; return state.config.assets[assetId]; }
function defaultRule(assetId){ return {id:uid(), name:"color", enabled:true, asset_id:assetId, source_rgb:[0.5,0.5,0.5], radius:0.08, softness:0.08, strength:1, adjustment:{brightness:1,exposure:0,contrast:1,saturation:1,gamma:1,rgb_multiplier:[1,1,1]}}; }
function activeRule(){ return assetConfig(asset().asset_id).rules.find(r => r.id === state.activeRuleId) || null; }
function adjustmentFromRule(rule){ const a=rule.adjustment||{}, rgb=a.rgb_multiplier||[1,1,1]; return {brightness:+(a.brightness??1), exposure:+(a.exposure??0), contrast:+(a.contrast??1), saturation:+(a.saturation??1), gamma:+(a.gamma??1), red:+(rgb[0]??1), green:+(rgb[1]??1), blue:+(rgb[2]??1)}; }
function ruleValues(rule){ return Object.assign({radius:rule.radius, softness:rule.softness, strength:rule.strength}, adjustmentFromRule(rule)); }
function writeRule(rule, values){ rule.radius=+values.radius; rule.softness=+values.softness; rule.strength=+values.strength; rule.adjustment={brightness:+values.brightness, exposure:+values.exposure, contrast:+values.contrast, saturation:+values.saturation, gamma:+values.gamma, rgb_multiplier:[+values.red,+values.green,+values.blue]}; }
function setStatus(text){ els.status.textContent=text; }
function updateCommands(){ els.commandText.value = `ASSET_COLOR_TUNING_CONFIG="${state.configPath}"\n\n--asset-color-tuning-config "${state.configPath}"`; }
function buildAssetSelect(){ els.assetSelect.innerHTML=""; state.assets.forEach((a,i)=>{ const o=document.createElement("option"); o.value=String(i); o.textContent=`${a.asset_id}${a.group ? " · "+a.group : ""}`; els.assetSelect.appendChild(o); }); els.assetSelect.value=String(state.assetIndex); }
function buildViewSelect(){ els.viewSelect.innerHTML=""; asset().views.forEach((v,i)=>{ const o=document.createElement("option"); o.value=String(i); o.textContent=v.name; els.viewSelect.appendChild(o); }); els.viewSelect.value=String(state.viewIndex); }
function buildRuleSelect(){ els.ruleSelect.innerHTML=""; const rules=assetConfig(asset().asset_id).rules; rules.forEach((r,i)=>{ const o=document.createElement("option"); o.value=r.id; o.textContent=`${i}: ${r.name||r.id}`; els.ruleSelect.appendChild(o); }); if(!rules.find(r=>r.id===state.activeRuleId)) state.activeRuleId=rules[0]?.id||null; if(state.activeRuleId) els.ruleSelect.value=state.activeRuleId; }
function buildControls(){ els.controls.innerHTML=""; const rule=activeRule(); const values=rule?ruleValues(rule):{}; for(const [key,label,min,max,step] of controlDefs){ const row=document.createElement("div"); row.className="control"; const lab=document.createElement("label"); lab.textContent=label; const range=document.createElement("input"); range.type="range"; range.min=min; range.max=max; range.step=step; range.disabled=!rule; const num=document.createElement("input"); num.type="number"; num.min=min; num.max=max; num.step=step; num.disabled=!rule; const value=values[key] ?? (key==="radius"||key==="softness"?0.08:key==="strength"?1:key==="exposure"?0:1); range.value=value; num.value=value; const setValue=raw=>{ const r=activeRule(); if(!r)return; const next=ruleValues(r); next[key]=clamp(parseFloat(raw),min,max); writeRule(r,next); range.value=next[key]; num.value=next[key]; updateRuleHeader(); render(); }; range.addEventListener("input",()=>setValue(range.value)); num.addEventListener("input",()=>setValue(num.value)); row.append(lab,range,num); els.controls.appendChild(row); } updateRuleHeader(); }
function updateRuleHeader(){ const r=activeRule(); if(!r){ els.sourceSwatch.style.background="#888"; els.sourceText.textContent="no rule"; return; } const [rr,g,b]=r.source_rgb; els.sourceSwatch.style.background=`rgb(${Math.round(rr*255)},${Math.round(g*255)},${Math.round(b*255)})`; els.sourceText.textContent=`${fmt(rr)}, ${fmt(g)}, ${fmt(b)}`; updateCommands(); }
function loadImage(url){ return new Promise((resolve,reject)=>{ const img=new Image(); img.onload=()=>resolve(img); img.onerror=()=>reject(new Error(`Failed to load ${url}`)); img.src=`${url}&t=${Date.now()}`; }); }
function imageData(img){ const c=document.createElement("canvas"); c.width=img.naturalWidth; c.height=img.naturalHeight; const ctx=c.getContext("2d",{willReadFrequently:true}); ctx.drawImage(img,0,0); return ctx.getImageData(0,0,c.width,c.height); }
function drawOriginal(){ const img=state.image; els.originalCanvas.width=img.naturalWidth; els.originalCanvas.height=img.naturalHeight; els.originalCanvas.getContext("2d").drawImage(img,0,0); }
async function loadCurrentView(){ state.image=await loadImage(`/image?asset=${encodeURIComponent(asset().asset_id)}&view=${encodeURIComponent(view().name)}`); state.imageData=imageData(state.image); drawOriginal(); render(); }
function adjustedRgb(r,g,b,a){ r*=a.brightness*Math.pow(2,a.exposure); g*=a.brightness*Math.pow(2,a.exposure); b*=a.brightness*Math.pow(2,a.exposure); r=(r-0.5)*a.contrast+0.5; g=(g-0.5)*a.contrast+0.5; b=(b-0.5)*a.contrast+0.5; const gray=r*0.299+g*0.587+b*0.114; r=gray+(r-gray)*a.saturation; g=gray+(g-gray)*a.saturation; b=gray+(b-gray)*a.saturation; r*=a.red; g*=a.green; b*=a.blue; return [Math.pow(clamp(r,0,1),Math.max(0.000001,a.gamma)), Math.pow(clamp(g,0,1),Math.max(0.000001,a.gamma)), Math.pow(clamp(b,0,1),Math.max(0.000001,a.gamma))]; }
function ruleWeight(rgb, rule){ const c=rule.source_rgb||[0.5,0.5,0.5]; const d=Math.hypot(rgb[0]-c[0],rgb[1]-c[1],rgb[2]-c[2]); const radius=Math.max(0.000001,rule.radius??0.08), softness=Math.max(0.000001,rule.softness??0.08); let w=1-clamp((d-radius)/softness,0,1); w=w*w*(3-2*w); return w*clamp(rule.strength??1,0,1); }
function applyRules(rgb){ const rules=(assetConfig(asset().asset_id).rules||[]).filter(r=>r.enabled!==false); let out=rgb.slice(); for(const rule of rules){ const w=ruleWeight(rgb,rule); if(w<=0)continue; const tuned=adjustedRgb(out[0],out[1],out[2],adjustmentFromRule(rule)); out=[out[0]*(1-w)+tuned[0]*w,out[1]*(1-w)+tuned[1]*w,out[2]*(1-w)+tuned[2]*w]; } return out; }
function render(){ if(!state.imageData)return; const src=state.imageData.data, w=state.imageData.width, h=state.imageData.height; const out=new ImageData(w,h), mask=new ImageData(w,h); const active=activeRule(); for(let i=0;i<src.length;i+=4){ const rgb=[src[i]/255,src[i+1]/255,src[i+2]/255]; const tuned=applyRules(rgb); const selected=active?ruleWeight(rgb,active):0; out.data[i]=Math.round(tuned[0]*255); out.data[i+1]=Math.round(tuned[1]*255); out.data[i+2]=Math.round(tuned[2]*255); out.data[i+3]=255; mask.data[i]=Math.round(35+selected*220); mask.data[i+1]=Math.round(35+selected*120); mask.data[i+2]=35; mask.data[i+3]=255; } for(const [canvas,data] of [[els.previewCanvas,out],[els.maskCanvas,mask]]){ canvas.width=w; canvas.height=h; canvas.getContext("2d").putImageData(data,0,0); } }
function pickColor(ev){ if(!state.imageData)return; const rect=els.previewCanvas.getBoundingClientRect(); const x=Math.floor((ev.clientX-rect.left)*state.imageData.width/rect.width); const y=Math.floor((ev.clientY-rect.top)*state.imageData.height/rect.height); const i=(y*state.imageData.width+x)*4; const rgb=[state.imageData.data[i]/255,state.imageData.data[i+1]/255,state.imageData.data[i+2]/255]; let rule=activeRule(); if(!rule){ rule=defaultRule(asset().asset_id); rule.name=`color ${assetConfig(asset().asset_id).rules.length}`; assetConfig(asset().asset_id).rules.push(rule); state.activeRuleId=rule.id; } rule.source_rgb=rgb; els.pickInfo.textContent=`Picked ${asset().asset_id} ${view().name} x=${x}, y=${y}`; buildRuleSelect(); buildControls(); render(); }
async function saveConfig(){ const res=await fetch("/api/tuning",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({config:state.config})}); if(!res.ok){ setStatus("Save failed"); return; } const p=await res.json(); state.configPath=p.path; els.configPath.textContent=p.path; updateCommands(); setStatus(`Saved ${p.path}`); }
async function init(){ const res=await fetch("/api/state"); if(!res.ok){ setStatus(await res.text()); return; } const p=await res.json(); state.assets=p.assets; state.config=p.config||{assets:{}}; state.config.assets ||= {}; state.configPath=p.config_path; els.manifestPath.textContent=p.manifest; els.configPath.textContent=p.config_path; buildAssetSelect(); buildViewSelect(); buildRuleSelect(); buildControls(); await loadCurrentView(); }
els.assetSelect.addEventListener("change",async()=>{ state.assetIndex=parseInt(els.assetSelect.value,10); state.viewIndex=0; state.activeRuleId=null; buildViewSelect(); buildRuleSelect(); buildControls(); await loadCurrentView(); });
els.viewSelect.addEventListener("change",async()=>{ state.viewIndex=parseInt(els.viewSelect.value,10); await loadCurrentView(); });
els.ruleSelect.addEventListener("change",()=>{ state.activeRuleId=els.ruleSelect.value; buildControls(); render(); });
document.getElementById("newRuleBtn").addEventListener("click",()=>{ const cfg=assetConfig(asset().asset_id); const rule=defaultRule(asset().asset_id); rule.name=`color ${cfg.rules.length}`; cfg.rules.push(rule); state.activeRuleId=rule.id; buildRuleSelect(); buildControls(); render(); });
document.getElementById("deleteRuleBtn").addEventListener("click",()=>{ const cfg=assetConfig(asset().asset_id); cfg.rules=cfg.rules.filter(r=>r.id!==state.activeRuleId); state.activeRuleId=cfg.rules[0]?.id||null; buildRuleSelect(); buildControls(); render(); });
document.getElementById("saveBtn").addEventListener("click",saveConfig);
document.getElementById("copyEnvBtn").addEventListener("click",async()=>{ await navigator.clipboard.writeText(`ASSET_COLOR_TUNING_CONFIG="${state.configPath}"`); setStatus("Copied env"); });
document.getElementById("copyArgsBtn").addEventListener("click",async()=>{ await navigator.clipboard.writeText(`--asset-color-tuning-config "${state.configPath}"`); setStatus("Copied args"); });
document.getElementById("reloadBtn").addEventListener("click",()=>location.reload());
els.previewCanvas.addEventListener("click",pickColor);
init();
</script>
</body>
</html>
"""


class DirectPaletteServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        manifest_path: Path,
        config_path: Path,
        assets: list[dict[str, Any]],
        config: dict[str, Any],
    ) -> None:
        super().__init__(server_address, DirectPaletteHandler)
        self.manifest_path = manifest_path
        self.config_path = config_path
        self.assets = assets
        self.config = config
        self.asset_by_id = {asset["asset_id"]: asset for asset in assets}


class DirectPaletteHandler(BaseHTTPRequestHandler):
    server: DirectPaletteServer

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
            json_response(
                self,
                {
                    "manifest": str(self.server.manifest_path),
                    "config_path": str(self.server.config_path),
                    "assets": self.server.assets,
                    "config": self.server.config,
                },
            )
            return
        if parsed.path == "/image":
            qs = parse_qs(parsed.query)
            asset_id = qs.get("asset", [""])[0]
            view_name = qs.get("view", [""])[0]
            asset = self.server.asset_by_id.get(asset_id)
            if not asset:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            view = next((item for item in asset["views"] if item["name"] == view_name), None)
            if view is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            serve_file(self, Path(view["path"]))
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
        config["asset_manifest"] = str(self.server.manifest_path)
        self.server.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.server.config_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, self.server.config_path)
        self.server.config = config
        json_response(self, {"path": str(self.server.config_path)})


def main() -> None:
    args = parse_args()
    manifest_path = args.asset_manifest.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    assets = load_assets(manifest_path)
    config = read_config(config_path)
    server = DirectPaletteServer((args.host, args.port), manifest_path, config_path, assets, config)
    url = f"http://{args.host}:{args.port}/"
    print(f"Manifest {manifest_path}")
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
