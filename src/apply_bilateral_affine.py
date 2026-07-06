"""Standalone bilateral-grid color correction (no project import needed).

Apply the multi-scale bilateral-grid transform from bilateral-driving checkpoints.
Only requires: torch, numpy, pillow; opencv-python for video mode.

Modes:
  save   - extract grids from checkpoint -> bilateral_affine.pth
  image  - one rendered image (--frame/--cam or --idx)
  dir    - batch folder, filenames like 010_0.png
  video  - single-camera video (--cam)
"""
import argparse
import glob
import os
import re
import subprocess

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# [grid_X(=W), grid_Y(=H), grid_W(=L guidance)] per scale
GRID = [[2, 2, 1], [4, 4, 2], [8, 8, 4]]
GUIDANCE_FACTOR = [4, 4, 2]
NUM_CAMS = 6


# ---- minimal bilateral grid (from lib_bilagrid, no tensorly) ---- #
def color_affine_transform(affine_mats, rgb):
    return torch.matmul(affine_mats[..., :3], rgb.unsqueeze(-1)).squeeze(-1) + affine_mats[..., 3]


class BilateralGrid(nn.Module):
    def __init__(self, num, grid_X=16, grid_Y=16, grid_W=8, mode="bilinear"):
        super().__init__()
        self.grid_width, self.grid_height, self.grid_guidance = grid_X, grid_Y, grid_W
        self.mode = mode
        grid = torch.tensor([1., 0, 0, 0, 0, 1., 0, 0, 0, 0, 1., 0]).float()
        grid = grid.repeat([grid_W * grid_Y * grid_X, 1])
        grid = grid.reshape(1, grid_W, grid_Y, grid_X, -1).permute(0, 4, 1, 2, 3)
        self.grids = nn.Parameter(grid.tile(num, 1, 1, 1, 1))
        self.register_buffer("rgb2gray_weight", torch.Tensor([[0.299, 0.587, 0.114]]))
        self.rgb2gray = lambda rgb: (rgb @ self.rgb2gray_weight.T) * 2.0 - 1.0

    def forward(self, grid_xy, rgb, idx=None):
        grids = self.grids[idx] if idx is not None else self.grids
        input_ndims = len(grid_xy.shape)
        for _ in range(5 - input_ndims):
            grid_xy = grid_xy.unsqueeze(1)
            rgb = rgb.unsqueeze(1)
        grid_xy = (grid_xy - 0.5) * 2
        grid_xyz = torch.cat([grid_xy, self.rgb2gray(rgb)], dim=-1)
        aff = F.grid_sample(grids, grid_xyz, mode=self.mode, align_corners=True, padding_mode="border")
        aff = aff.permute(0, 2, 3, 4, 1)
        aff = aff.reshape(*aff.shape[:-1], 3, 4)
        for _ in range(5 - input_ndims):
            aff = aff.squeeze(1)
        return aff


def slice(bil_grids, xy, rgb, grid_idx):
    sh_ = rgb.shape
    if len(torch.unique(grid_idx)) == 1:
        grid_idx = torch.unique(grid_idx)
        xy, rgb = xy.unsqueeze(0), rgb.unsqueeze(0)
    affine_mats = bil_grids(xy, rgb, grid_idx)
    return {
        "rgb": color_affine_transform(affine_mats, rgb).reshape(*sh_),
        "rgb_affine_mats": affine_mats.reshape(*sh_[:-1], 3, 4),
    }


# ---- application logic ---- #
def _build_grids_from_state(state_dicts, device):
    grids = []
    n = None
    for i, (gx, gy, gw) in enumerate(GRID):
        bg = BilateralGrid(num=state_dicts[i]["grids"].shape[0], grid_X=gx, grid_Y=gy, grid_W=gw)
        bg.load_state_dict(state_dicts[i])
        bg.to(device).eval()
        grids.append(bg)
        n = state_dicts[i]["grids"].shape[0]
    return grids, n


def load_grids(path, device):
    """Load from full checkpoint (.pth) or exported bilateral_affine.pth."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if "state" in obj:
        states = [obj["state"][f"bil_grids{i}"] for i in range(len(GRID))]
        return _build_grids_from_state(states, device)
    sd = obj["models"]["Affine"]
    states = []
    for i in range(len(GRID)):
        prefix = f"bil_grids{i}."
        states.append({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
    return _build_grids_from_state(states, device)


def get_sample_grid(factor, H, W, rgb, device):
    Hd, Wd = max(H // factor, 1), max(W // factor, 1)
    rgb_low = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(Hd, Wd),
                            mode="bilinear", align_corners=False).permute(0, 2, 3, 1).squeeze(0)
    gy, gx = torch.meshgrid(torch.linspace(0, 1, Hd, device=device),
                            torch.linspace(0, 1, Wd, device=device), indexing="ij")
    grid_xy = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    return grid_xy, rgb_low


def fill_matrix_res(H, W, m):
    _, Hm, Wm, _, _ = m.shape
    if Hm == H and Wm == W:
        return m
    flat = m.flatten(start_dim=-2)
    return F.interpolate(flat.permute(0, 3, 1, 2), size=(H, W), mode="bilinear",
                         align_corners=False).permute(0, 2, 3, 1).view(1, H, W, 3, 4)


@torch.no_grad()
def apply_affine(rgb, grids, idx, device):
    """rgb: (H,W,3) float in [0,1]; returns corrected (H,W,3) float in [0,1]."""
    H, W, _ = rgb.shape
    out = rgb
    for i in range(len(GRID)):
        grid_xy, rgb_low = get_sample_grid(GUIDANCE_FACTOR[i], H, W, rgb, device)
        aff = slice(bil_grids=grids[i], rgb=rgb_low.unsqueeze(0), xy=grid_xy,
                    grid_idx=torch.tensor(idx, device=device, dtype=torch.long))["rgb_affine_mats"]
        aff = fill_matrix_res(H, W, aff).reshape(H, W, 3, 4)
        out = (aff[..., :3, :3] @ out[..., None] + aff[..., :3, 3:])[..., 0]
    return out.clamp(0, 1)


def to_tensor(img_np, device):
    return torch.from_numpy(img_np.astype(np.float32) / 255.0).to(device)


def to_uint8(t):
    return (t.detach().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def resolve_idx(args):
    if args.idx is not None:
        return args.idx
    if args.frame is None or args.cam is None:
        raise SystemExit("provide either --idx, or both --frame and --cam")
    return args.frame * args.num_cams + args.cam


# ------------------------------- modes -------------------------------- #
def run_save(args):
    grids, n = load_grids(args.weights, "cpu")
    payload = {"grid": GRID, "guidance_factor": GUIDANCE_FACTOR, "num_grids": n,
               "state": {f"bil_grids{i}": g.state_dict() for i, g in enumerate(grids)}}
    torch.save(payload, args.output)
    print(f"Saved {n} bilateral grids (3 scales) -> {args.output}")


def run_image(args):
    device = args.device
    grids, n = load_grids(args.weights, device)
    idx = resolve_idx(args)
    if idx >= n:
        raise SystemExit(f"index {idx} out of range (only {n} grids)")
    rgb = to_tensor(np.asarray(Image.open(args.input).convert("RGB")), device)
    out = apply_affine(rgb, grids, idx, device)
    Image.fromarray(to_uint8(out)).save(args.output)
    print(f"Applied bilateral grid (idx={idx}) -> {args.output}")


def run_dir(args):
    device = args.device
    grids, n = load_grids(args.weights, device)
    os.makedirs(args.output, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.input, "*.png")) +
                   glob.glob(os.path.join(args.input, "*.jpg")))
    pat = re.compile(args.pattern)
    done = 0
    for f in files:
        m = pat.search(os.path.basename(f))
        if not m:
            print(f"skip (no frame/cam in name): {os.path.basename(f)}")
            continue
        frame, cam = int(m.group("frame")), int(m.group("cam"))
        idx = frame * args.num_cams + cam
        if idx >= n:
            print(f"skip idx {idx} >= {n}: {os.path.basename(f)}")
            continue
        rgb = to_tensor(np.asarray(Image.open(f).convert("RGB")), device)
        out = apply_affine(rgb, grids, idx, device)
        Image.fromarray(to_uint8(out)).save(os.path.join(args.output, os.path.basename(f)))
        done += 1
    print(f"Applied bilateral grid to {done} images -> {args.output}")


def run_video(args):
    import cv2

    device = args.device
    grids, n = load_grids(args.weights, device)
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", args.output,
    ], stdin=subprocess.PIPE)
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx = f * args.num_cams + args.cam
        if idx >= n:
            print(f"warning: frame {f} idx {idx} >= {n}, using last grid")
            idx = n - 1
        rgb = to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), device)
        out = to_uint8(apply_affine(rgb, grids, idx, device))
        ff.stdin.write(out.tobytes())
        f += 1
    cap.release()
    ff.stdin.close()
    ff.wait()
    print(f"Applied bilateral grid to {f} frames (cam={args.cam}) -> {args.output}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)

    ps = sub.add_parser("save")
    ps.add_argument("--weights", "--ckpt", dest="weights", required=True,
                    help="checkpoint .pth or exported bilateral_affine.pth")
    ps.add_argument("--output", required=True)
    ps.set_defaults(func=run_save)

    for name, fn in [("image", run_image), ("video", run_video), ("dir", run_dir)]:
        sp = sub.add_parser(name)
        sp.add_argument("--weights", "--ckpt", dest="weights", required=True,
                        help="checkpoint .pth or exported bilateral_affine.pth")
        sp.add_argument("--input", required=True)
        sp.add_argument("--output", required=True)
        sp.add_argument("--num_cams", type=int, default=NUM_CAMS)
        sp.add_argument("--cam", type=int, default=None)
        sp.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name == "image":
            sp.add_argument("--frame", type=int, default=None)
            sp.add_argument("--idx", type=int, default=None)
        if name == "dir":
            # filename must expose (?P<frame>..) and (?P<cam>..), e.g. 003_0.png
            sp.add_argument("--pattern", default=r"(?P<frame>\d+)_(?P<cam>\d+)")
        sp.set_defaults(func=fn)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
