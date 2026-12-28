#!/usr/bin/env python3
"""Local Apple Silicon (PyTorch MPS) tiled AI super-resolution upscaler via spandrel.

Models (in ~/.cache/pictures-index/upscale_models/):
  - art   : 4x_NMKD-Siax_200k.pth          (photos, paintings, prints, scans)
  - anime : RealESRGAN_x4plus_anime_6B.pth (animation, comics, cel, line art)

When run in-place on a library image (no --out):
  1. Archives the untouched original to Archives/Source Masters/Pre-Upscale/<rel_path>
     (never overwrites an existing archive so the true original is always preserved).
  2. Upscales via tiled MPS inference (4x native, or 4x -> Lanczos 2x for crisp 2x).
  3. Copies all XMP/IPTC/EXIF tags from the original via exiftool (clearing Orientation).
  4. Updates width/height/size_bytes/mtime in index.sqlite and refreshes the WebP thumb.

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/upscale_image.py <rel_path> --model art --scale 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
import pillow_heif
from spandrel import ModelLoader

Image.MAX_IMAGE_PIXELS = 500_000_000
pillow_heif.register_heif_opener()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import cfg

MODELS = {
    "art": "4x_NMKD-Siax_200k.pth",
    "anime": "RealESRGAN_x4plus_anime_6B.pth",
}
MODEL_DIR = cfg.cache_dir / "upscale_models"
ARCHIVE_DIR = cfg.root / "Archives" / "Source Masters" / "Pre-Upscale"
MAX_OUT_DIM = 12000


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def upscale_rgb_tiled(
    rgb: Image.Image,
    model_desc,
    device: torch.device,
    tile: int = 512,
    overlap: int = 32,
) -> Image.Image:
    """Run tiled super-resolution on an RGB PIL Image."""
    scale = int(model_desc.scale)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # H, W, 3
    h, w, _ = arr.shape
    out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)

    use_fp16 = device.type in ("mps", "cuda")
    model = model_desc.model.to(device).eval()
    if use_fp16:
        model = model.half()

    tiles_x = math.ceil(w / tile)
    tiles_y = math.ceil(h / tile)

    with torch.inference_mode():
        for ty in range(tiles_y):
            for tx in range(tiles_x):
                x0 = tx * tile
                y0 = ty * tile
                x1 = min(x0 + tile, w)
                y1 = min(y0 + tile, h)

                ix0 = max(x0 - overlap, 0)
                iy0 = max(y0 - overlap, 0)
                ix1 = min(x1 + overlap, w)
                iy1 = min(y1 + overlap, h)

                patch = arr[iy0:iy1, ix0:ix1, :]
                t_in = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
                if use_fp16:
                    t_in = t_in.half()
                t_out = model(t_in).float().clamp(0.0, 1.0)
                p_out = t_out.squeeze(0).permute(1, 2, 0).cpu().numpy()

                # Crop away overlap margins
                cx0 = (x0 - ix0) * scale
                cy0 = (y0 - iy0) * scale
                cx1 = cx0 + (x1 - x0) * scale
                cy1 = cy0 + (y1 - y0) * scale

                out[y0 * scale : y1 * scale, x0 * scale : x1 * scale, :] = p_out[cy0:cy1, cx0:cx1, :]

    out_u8 = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


def save_image_preserving_format(im: Image.Image, dst: Path, ext: str):
    ext = ext.lower()
    if ext in (".jpg", ".jpeg"):
        im.convert("RGB").save(dst, "JPEG", quality=95, subsampling=0)
    elif ext == ".png":
        im.save(dst, "PNG", optimize=True)
    elif ext == ".webp":
        im.save(dst, "WEBP", quality=95, method=4)
    elif ext in (".tif", ".tiff"):
        im.save(dst, "TIFF", compression="tiff_deflate")
    else:
        im.save(dst)


def main():
    ap = argparse.ArgumentParser(description="Upscale an image with spandrel on Apple Silicon MPS")
    ap.add_argument("rel_path", help="Relative path inside Pictures root (or absolute path with --out)")
    ap.add_argument("--model", choices=list(MODELS.keys()), default="art", help="art (photo/paintings) or anime (cel/line art)")
    ap.add_argument("--scale", type=int, choices=[2, 4], default=2, help="Output scale factor (2 or 4)")
    ap.add_argument("--out", default="", help="Optional output path (does not modify library or DB)")
    ap.add_argument("--no-archive", action="store_true", help="Skip archiving original to Archives/Source Masters/Pre-Upscale")
    ap.add_argument("--force", action="store_true", help="Bypass max output dimension guard")
    args = ap.parse_args()

    t0 = time.time()
    p = Path(args.rel_path)
    if not p.is_absolute():
        p = (cfg.root / args.rel_path).resolve()
    if not args.out and not str(p).startswith(str(cfg.root.resolve())):
        print(json.dumps({"ok": False, "error": f"Path outside Pictures root: {args.rel_path}"}))
        sys.exit(1)
    if not p.is_file():
        print(json.dumps({"ok": False, "error": f"File not found: {args.rel_path}"}))
        sys.exit(1)

    model_path = MODEL_DIR / MODELS[args.model]
    if not model_path.is_file():
        print(json.dumps({"ok": False, "error": f"Model weights missing: {model_path}"}))
        sys.exit(1)

    with Image.open(p) as im_raw:
        if getattr(im_raw, "is_animated", False) and getattr(im_raw, "n_frames", 1) > 1:
            print(json.dumps({"ok": False, "error": "Animated GIF/WebP upscaling is not supported."}))
            sys.exit(1)
        im = ImageOps.exif_transpose(im_raw)
        old_w, old_h = im.size
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            rgba = im.convert("RGBA")
            rgb_in = rgba.convert("RGB")
            alpha_in = rgba.getchannel("A")
        else:
            rgb_in = im.convert("RGB")
            alpha_in = None

    target_w = old_w * args.scale
    target_h = old_h * args.scale
    if not args.force and max(target_w, target_h) > MAX_OUT_DIM:
        print(json.dumps({
            "ok": False,
            "error": f"Output {target_w}x{target_h} exceeds safety limit ({MAX_OUT_DIM}px). Pass --force to override.",
        }))
        sys.exit(1)

    device = pick_device()
    model_desc = ModelLoader().load_from_file(str(model_path))
    sr_rgb = upscale_rgb_tiled(rgb_in, model_desc, device=device)

    if sr_rgb.size != (target_w, target_h):
        sr_rgb = sr_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

    if alpha_in is not None:
        sr_a = alpha_in.resize((target_w, target_h), Image.Resampling.LANCZOS)
        sr_out = sr_rgb.convert("RGBA")
        sr_out.putalpha(sr_a)
    else:
        sr_out = sr_rgb

    # Standalone output mode (--out)
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_image_preserving_format(sr_out, out_p, out_p.suffix or p.suffix)
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original", "-TagsFromFile", str(p), "-all:all", "-Orientation=", str(out_p)],
            capture_output=True,
        )
        print(json.dumps({
            "ok": True,
            "out": str(out_p),
            "old_w": old_w, "old_h": old_h,
            "new_w": target_w, "new_h": target_h,
            "model": args.model, "scale": args.scale,
            "device": str(device),
            "elapsed_s": round(time.time() - t0, 2),
        }))
        return

    # In-place library mode: archive original, replace atomically, copy XMP/IPTC/EXIF, update DB + thumb
    rel_path = str(p.relative_to(cfg.root.resolve()))
    archived_rel = ""
    if not args.no_archive:
        arch_dst = ARCHIVE_DIR / rel_path
        if not arch_dst.exists():
            arch_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(p), str(arch_dst))
        archived_rel = str(arch_dst.relative_to(cfg.root.resolve()))

    ext = p.suffix.lower()
    if ext == ".gif":
        ext = ".png"  # static GIF -> PNG for full color fidelity

    with tempfile.TemporaryDirectory() as td:
        tmp_out = Path(td) / f"upscaled{ext}"
        save_image_preserving_format(sr_out, tmp_out, ext)
        # Preserve all XMP/IPTC/EXIF metadata (clear Orientation since pixels are already transposed)
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original", "-TagsFromFile", str(p), "-all:all", "-Orientation=", str(tmp_out)],
            capture_output=True,
        )
        shutil.move(str(tmp_out), str(p))

    # Refresh WebP thumbnail & SQLite dimensions
    st_stat = p.stat()
    thumb_name = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:16] + ".webp"
    thumb_path = cfg.thumbs_dir / thumb_name
    try:
        thumb_im = sr_out.copy()
        if thumb_im.mode == "RGBA":
            bg = Image.new("RGB", thumb_im.size, (18, 20, 25))
            bg.paste(thumb_im, mask=thumb_im.split()[3])
            thumb_im = bg
        else:
            thumb_im = thumb_im.convert("RGB")
        thumb_im.thumbnail((480, 480), Image.Resampling.LANCZOS)
        thumb_im.save(thumb_path, "WEBP", quality=82, method=4)
    except Exception:
        pass

    if cfg.db_path.exists():
        conn = sqlite3.connect(cfg.db_path)
        conn.execute(
            "UPDATE images SET width=?, height=?, size_bytes=?, mtime=?, thumb_name=? WHERE rel_path=?",
            (target_w, target_h, st_stat.st_size, st_stat.st_mtime, thumb_name, rel_path),
        )
        conn.commit()
        conn.close()

    print(json.dumps({
        "ok": True,
        "rel_path": rel_path,
        "old_w": old_w, "old_h": old_h,
        "new_w": target_w, "new_h": target_h,
        "model": args.model, "scale": args.scale,
        "archived": archived_rel,
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
    }))


if __name__ == "__main__":
    main()
