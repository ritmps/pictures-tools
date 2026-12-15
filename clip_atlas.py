#!/usr/bin/env python3
"""Project the entire Pictures catalog's 512-D CLIP space into 2D UMAP atlases.

Outputs (saved to ~/.cache/pictures-index/atlas/ by default so Google Drive isn't bloated):
  1. clip_atlas_coords.npz  - cached 2D UMAP coordinates (instant re-renders with --reuse-coords)
  2. clip_atlas_cloud.jpg   - 12k x 12k organic UMAP galaxy with aspect-preserving micro-thumbnails
  3. clip_atlas_packed.jpg  - 12k x 12k zero-overlap grid-snapped mosaic (every image 100% visible)
  4. clip_atlas_map.png     - 3k x 3k semantic bucket color map with top-folder annotations

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/clip_atlas.py
  ~/.venvs/pictures-tools/bin/python _Tools/clip_atlas.py --reuse-coords --canvas 16000 --tile 80
"""
from __future__ import annotations

import argparse
import collections
import math
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from config import cfg

Image.MAX_IMAGE_PIXELS = 500_000_000

BUCKET_COLORS = {
    "Graphic Design": (96, 165, 250),   # blue
    "World":          (52, 211, 153),   # emerald
    "SciTech":        (251, 191, 36),   # amber
    "Media":          (244, 114, 182),  # pink
    "Art":            (192, 132, 252),  # purple
    "Comics":         (248, 113, 113),  # red
    "Animation":      (45, 212, 191),   # teal
    "Taxa":           (163, 230, 53),   # lime
    "Funny":          (251, 146, 60),   # orange
    "Humor":          (251, 146, 60),   # orange (legacy alias)
}
FALLBACK_PALETTE = [
    (56, 189, 248), (250, 204, 21), (244, 63, 94), (167, 139, 250),
    (74, 222, 128), (251, 146, 60), (232, 121, 249), (45, 212, 191),
]
DEFAULT_COLOR = (148, 163, 184)


def bucket_color(bucket: str) -> tuple[int, int, int]:
    if bucket in BUCKET_COLORS:
        return BUCKET_COLORS[bucket]
    return FALLBACK_PALETTE[sum(ord(c) for c in bucket) % len(FALLBACK_PALETTE)]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_catalog() -> tuple[list[dict], np.ndarray]:
    if not cfg.emb_path.exists():
        raise SystemExit(f"Missing {cfg.emb_path} — run embed_index.py first.")
    ed = np.load(cfg.emb_path, allow_pickle=True)
    emb_paths = [str(p) for p in ed["rel_paths"]]
    emb_vecs = ed["vectors"].astype(np.float32)

    conn = sqlite3.connect(f"file:{cfg.db_path}?mode=ro", uri=True)
    db_meta = {
        r[0]: {"rel_path": r[0], "top_bucket": r[1], "folder": r[2], "thumb_name": r[3], "title": r[4] or ""}
        for r in conn.execute("SELECT rel_path, top_bucket, folder, thumb_name, title FROM images")
    }
    conn.close()

    items = []
    vecs = []
    for rp, v in zip(emb_paths, emb_vecs):
        m = db_meta.get(rp)
        if not m or not m["thumb_name"]:
            continue
        tp = cfg.thumbs_dir / m["thumb_name"]
        if not tp.exists():
            continue
        m["thumb_path"] = str(tp)
        items.append(m)
        vecs.append(v)

    mat = np.stack(vecs).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat /= np.maximum(norms, 1e-8)
    return items, mat


def compute_umap(vecs: np.ndarray, n_neighbors: int, min_dist: float, seed: int) -> np.ndarray:
    import umap

    t0 = time.time()
    print(f"[UMAP] Projecting {vecs.shape[0]:,} x {vecs.shape[1]} cosine vectors "
          f"(n_neighbors={n_neighbors}, min_dist={min_dist})...", flush=True)
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=seed,
        low_memory=False,
        verbose=False,
    )
    xy = reducer.fit_transform(vecs).astype(np.float32)
    print(f"[UMAP] Done in {time.time() - t0:.1f}s.", flush=True)
    return xy


def normalize_xy(xy: np.ndarray, clip_pct: float = 0.35) -> np.ndarray:
    lo = np.percentile(xy, clip_pct, axis=0)
    hi = np.percentile(xy, 100.0 - clip_pct, axis=0)
    clipped = np.clip(xy, lo, hi)
    span = np.maximum(hi - lo, 1e-6)
    norm = (clipped - lo) / span
    # Invert Y so high-Y is at top of image canvas
    norm[:, 1] = 1.0 - norm[:, 1]
    return norm


def _load_micro_thumb(args: tuple[int, str, int, bool]) -> tuple[int, Image.Image | None]:
    idx, path, size, square = args
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            if square:
                rgb = ImageOps.fit(rgb, (size, size), method=Image.Resampling.LANCZOS)
            else:
                rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
            return idx, rgb
    except Exception:
        return idx, None


def draw_legend(draw: ImageDraw.ImageDraw, canvas_w: int, canvas_h: int, bucket_counts: dict[str, int], title: str):
    scale = max(1.0, canvas_w / 3000.0)
    f_title = load_font(int(34 * scale))
    f_lbl = load_font(int(20 * scale))
    pad = int(32 * scale)

    # Top-left title pill
    draw.text((pad, pad), title, fill=(235, 240, 248), font=f_title)

    # Bottom-left bucket legend
    y = canvas_h - pad - int(30 * scale)
    x = pad
    swatch = int(18 * scale)
    gap = int(22 * scale)
    for b, cnt in sorted(bucket_counts.items(), key=lambda kv: -kv[1]):
        col = bucket_color(b)
        draw.rounded_rectangle([x, y, x + swatch, y + swatch], radius=int(4 * scale), fill=col)
        txt = f"{b} ({cnt:,})"
        draw.text((x + swatch + int(8 * scale), y - int(2 * scale)), txt, fill=(210, 218, 230), font=f_lbl)
        bbox = draw.textbbox((0, 0), txt, font=f_lbl)
        x += swatch + int(8 * scale) + (bbox[2] - bbox[0]) + gap
        if x > canvas_w - int(350 * scale):
            x = pad
            y -= int(32 * scale)


def render_map(items: list[dict], norm_xy: np.ndarray, out_path: Path, size: int = 3200):
    t0 = time.time()
    margin = int(size * 0.05)
    usable = size - 2 * margin
    img = Image.new("RGB", (size, size), (11, 13, 16))
    draw = ImageDraw.Draw(img)

    bucket_counts = collections.Counter(it["top_bucket"] for it in items)
    by_folder: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)

    r = max(2, int(size / 1200))
    for it, (nx, ny) in zip(items, norm_xy):
        px = int(margin + nx * usable)
        py = int(margin + ny * usable)
        col = bucket_color(it["top_bucket"])
        draw.ellipse([px - r, py - r, px + r, py + r], fill=col)
        by_folder[it["folder"]].append((px, py))

    # Annotate top 28 largest folders at their median UMAP coordinate
    font_lbl = load_font(max(16, int(size / 145)))
    top_folders = sorted(by_folder.items(), key=lambda kv: -len(kv[1]))[:28]
    placed_boxes: list[tuple[int, int, int, int]] = []
    for folder, pts in top_folders:
        if len(pts) < 80:
            continue
        arr = np.array(pts)
        mx, my = int(np.median(arr[:, 0])), int(np.median(arr[:, 1]))
        lbl = folder.split("/")[-1]
        tb = draw.textbbox((0, 0), lbl, font=font_lbl)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        box = (mx - tw // 2 - 6, my - th // 2 - 4, mx + tw // 2 + 6, my + th // 2 + 4)
        # Skip if overlapping an already-placed label
        if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed_boxes):
            continue
        placed_boxes.append(box)
        draw.rounded_rectangle(box, radius=5, fill=(15, 18, 24), outline=(70, 82, 100), width=1)
        draw.text((mx - tw // 2, my - th // 2 - 1), lbl, fill=(242, 246, 252), font=font_lbl)

    draw_legend(draw, size, size, bucket_counts, f"Pictures CLIP Atlas — {len(items):,} images (UMAP cosine)")
    img.save(out_path, "PNG", optimize=True)
    print(f"[Map] Saved {out_path} ({size}x{size}) in {time.time() - t0:.1f}s.", flush=True)


def render_cloud(items: list[dict], norm_xy: np.ndarray, out_path: Path, canvas: int, tile: int, border: bool):
    t0 = time.time()
    margin = int(canvas * 0.04)
    usable = canvas - 2 * margin
    img = Image.new("RGB", (canvas, canvas), (11, 13, 16))

    # Draw sparser/edge points first, denser cluster interiors on top for crisp visual islands
    grid_bins = 64
    gx = np.clip((norm_xy[:, 0] * grid_bins).astype(int), 0, grid_bins - 1)
    gy = np.clip((norm_xy[:, 1] * grid_bins).astype(int), 0, grid_bins - 1)
    density = collections.Counter(zip(gx.tolist(), gy.tolist()))
    order = sorted(range(len(items)), key=lambda i: density[(int(gx[i]), int(gy[i]))])

    print(f"[Cloud] Rendering {len(items):,} micro-thumbnails ({tile}px) onto {canvas}x{canvas} canvas...", flush=True)
    jobs = [(i, items[i]["thumb_path"], tile, False) for i in order]
    pasted = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, thumb in ex.map(_load_micro_thumb, jobs, chunksize=64):
            if thumb is None:
                continue
            tw, th = thumb.size
            cx = int(margin + norm_xy[i, 0] * usable)
            cy = int(margin + norm_xy[i, 1] * usable)
            x0 = max(0, min(canvas - tw, cx - tw // 2))
            y0 = max(0, min(canvas - th, cy - th // 2))
            if border:
                col = bucket_color(items[i]["top_bucket"])
                framed = Image.new("RGB", (tw + 2, th + 2), col)
                framed.paste(thumb, (1, 1))
                img.paste(framed, (max(0, x0 - 1), max(0, y0 - 1)))
            else:
                img.paste(thumb, (x0, y0))
            pasted += 1

    draw = ImageDraw.Draw(img)
    bucket_counts = collections.Counter(it["top_bucket"] for it in items)
    draw_legend(draw, canvas, canvas, bucket_counts, f"Pictures CLIP Galaxy — {pasted:,} images (UMAP cosine)")
    img.save(out_path, "JPEG", quality=92, subsampling=0)
    print(f"[Cloud] Saved {out_path} ({out_path.stat().st_size/1e6:.1f} MB) in {time.time() - t0:.1f}s.", flush=True)


def render_packed(items: list[dict], norm_xy: np.ndarray, out_path: Path, canvas: int, tile: int):
    """Zero-overlap grid-snapped UMAP mosaic: every single image visible in its own cell."""
    t0 = time.time()
    n = len(items)
    pad = 2
    step = tile + pad
    # Ensure grid has enough cells with ~15% breathing room so UMAP topology stays crisp
    min_side = int(math.ceil(math.sqrt(n * 1.18)))
    cells = max(min_side, (canvas - 240) // step)
    actual_canvas = cells * step + 240
    margin_x = 120
    margin_y = 140

    print(f"[Packed] Assigning {n:,} images to {cells}x{cells} grid ({cells*cells:,} cells, {tile}px tiles -> {actual_canvas}x{actual_canvas}px)...", flush=True)

    # Precompute spiral offsets for fast nearest-free-cell lookup
    max_r = min(cells, 48)
    spiral = []
    for r in range(max_r + 1):
        if r == 0:
            spiral.append((0, 0))
            continue
        pts = []
        for dx in range(-r, r + 1):
            pts.append((dx, -r))
            pts.append((dx, r))
        for dy in range(-r + 1, r):
            pts.append((-r, dy))
            pts.append((r, dy))
        pts.sort(key=lambda p: p[0] * p[0] + p[1] * p[1])
        spiral.extend(pts)

    # Place images closest to center first so dense cores stay faithful to UMAP
    center_dist = np.sum((norm_xy - 0.5) ** 2, axis=1)
    order = np.argsort(center_dist)

    occupied = np.zeros((cells, cells), dtype=bool)
    assigned: list[tuple[int, int, int]] = []  # (idx, gx, gy)
    for idx in order:
        tx = int(np.clip(round(norm_xy[idx, 0] * (cells - 1)), 0, cells - 1))
        ty = int(np.clip(round(norm_xy[idx, 1] * (cells - 1)), 0, cells - 1))
        placed = False
        for dx, dy in spiral:
            nx, ny = tx + dx, ty + dy
            if 0 <= nx < cells and 0 <= ny < cells and not occupied[ny, nx]:
                occupied[ny, nx] = True
                assigned.append((int(idx), nx, ny))
                placed = True
                break
        if not placed:
            # Fallback: nearest free cell globally
            fy, fx = np.where(~occupied)
            if len(fx):
                d2 = (fx - tx) ** 2 + (fy - ty) ** 2
                best = int(np.argmin(d2))
                nx, ny = int(fx[best]), int(fy[best])
                occupied[ny, nx] = True
                assigned.append((int(idx), nx, ny))

    img = Image.new("RGB", (actual_canvas, actual_canvas), (11, 13, 16))
    jobs = [(idx, items[idx]["thumb_path"], tile, True) for idx, _, _ in assigned]
    pos_map = {idx: (gx, gy) for idx, gx, gy in assigned}

    pasted = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, thumb in ex.map(_load_micro_thumb, jobs, chunksize=64):
            if thumb is None:
                continue
            gx, gy = pos_map[idx]
            img.paste(thumb, (margin_x + gx * step, margin_y + gy * step))
            pasted += 1

    draw = ImageDraw.Draw(img)
    bucket_counts = collections.Counter(it["top_bucket"] for it in items)
    draw_legend(draw, actual_canvas, actual_canvas, bucket_counts, f"Pictures CLIP Packed Mosaic — {pasted:,} images (zero-overlap UMAP)")
    img.save(out_path, "JPEG", quality=92, subsampling=0)
    print(f"[Packed] Saved {out_path} ({out_path.stat().st_size/1e6:.1f} MB) in {time.time() - t0:.1f}s.", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Generate 2D UMAP visual atlases of the Pictures CLIP space")
    ap.add_argument("--out-dir", type=str, default=str(cfg.cache_dir / "atlas"), help="Output directory")
    ap.add_argument("--mode", choices=("all", "cloud", "packed", "map"), default="all", help="Which outputs to render")
    ap.add_argument("--canvas", type=int, default=12000, help="Target canvas size in pixels (default 12000)")
    ap.add_argument("--tile", type=int, default=68, help="Micro-thumbnail size in pixels (default 68)")
    ap.add_argument("--n-neighbors", type=int, default=25, help="UMAP n_neighbors (default 25)")
    ap.add_argument("--min-dist", type=float, default=0.12, help="UMAP min_dist (default 0.12)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--border", action="store_true", help="Add 1px top-bucket colored rim around cloud thumbnails")
    ap.add_argument("--reuse-coords", action="store_true", help="Reuse cached clip_atlas_coords.npz if paths match")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    coords_path = out_dir / "clip_atlas_coords.npz"

    t_all = time.time()
    items, vecs = load_catalog()
    print(f"Loaded {len(items):,} embedded images with local thumbnails.", flush=True)

    xy = None
    if args.reuse_coords and coords_path.exists():
        cd = np.load(coords_path, allow_pickle=True)
        cached_paths = [str(p) for p in cd["rel_paths"]]
        if cached_paths == [it["rel_path"] for it in items]:
            xy = cd["xy"].astype(np.float32)
            print(f"Reused cached UMAP coords from {coords_path}.", flush=True)

    if xy is None:
        xy = compute_umap(vecs, args.n_neighbors, args.min_dist, args.seed)
        np.savez_compressed(
            coords_path,
            rel_paths=np.array([it["rel_path"] for it in items], dtype=object),
            xy=xy,
        )
        print(f"Saved UMAP coords -> {coords_path}", flush=True)

    norm_xy = normalize_xy(xy)

    if args.mode in ("all", "map"):
        render_map(items, norm_xy, out_dir / "clip_atlas_map.png")
    if args.mode in ("all", "cloud"):
        render_cloud(items, norm_xy, out_dir / "clip_atlas_cloud.jpg", args.canvas, args.tile, args.border)
    if args.mode in ("all", "packed"):
        render_packed(items, norm_xy, out_dir / "clip_atlas_packed.jpg", args.canvas, min(args.tile, 64))

    print(f"=== CLIP Atlas complete in {time.time() - t_all:.1f}s -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
