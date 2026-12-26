#!/usr/bin/env python3
"""Compute perceptual & colorimetric descriptors for all indexed thumbnails.

Computes exact sRGB -> Linear -> CIE XYZ (D65) -> CIE xy and OKLab/OKLCH metrics:
  - mean_L (perceptual lightness 0..1), contrast (RMS L std), mean_C (chroma),
    p95_C, is_mono (B&W detector), complexity (Sobel edge energy), aspect (W/H)
  - 3-color dominant palette in OKLab + CIE xy + sRGB hex (stored in SQLite & NPZ
    for sub-millisecond vectorized OKLab Delta-E color queries).

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/perceptual_index.py [--force]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from config import cfg

Image.MAX_IMAGE_PIXELS = 500_000_000


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def linear_rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """rgb: [..., 3] float32 in [0, 1] -> OKLab [..., 3]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(np.maximum(l, 0.0))
    m_ = np.cbrt(np.maximum(m, 0.0))
    s_ = np.cbrt(np.maximum(s, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_], axis=-1)


def oklab_to_linear_rgb(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_ = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return np.stack([r, g, b_], axis=-1)


def linear_rgb_to_cie_xy(rgb: np.ndarray) -> tuple[float, float]:
    r, g, b = float(np.clip(rgb[0], 0, 1)), float(np.clip(rgb[1], 0, 1)), float(np.clip(rgb[2], 0, 1))
    X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    denom = X + Y + Z
    if denom <= 1e-6:
        return 0.3127, 0.3290  # D65 whitepoint
    return X / denom, Y / denom


def _fast_kmeans_oklab(pts: np.ndarray, k: int = 3, iters: int = 8, ab_scale: float = 2.2) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic lightweight k-means in chroma-scaled OKLab on [M, 3] pixels.

    Scaling (a, b) relative to L during assignment prevents complementary hues at
    similar lightness (e.g., blue sky + warm ochre) from collapsing into a single
    lightness band and cancelling toward gray. Returned centers are unscaled OKLab.
    """
    m = pts.shape[0]
    if m == 0:
        return np.zeros((k, 3), dtype=np.float32), np.array([1.0 / k] * k, dtype=np.float32)
    scale = np.array([1.0, ab_scale, ab_scale], dtype=np.float32)
    spts = pts * scale
    # Deterministic farthest-point seeding starting from highest-chroma pixel (or darkest if mono)
    C = np.hypot(pts[:, 1], pts[:, 2])
    idx0 = int(np.argmax(C)) if float(C.max()) > 0.04 else int(np.argmin(pts[:, 0]))
    chosen = [idx0]
    min_d2 = np.sum((spts - spts[idx0]) ** 2, axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((spts - spts[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    centers = spts[chosen].copy()
    for _ in range(iters):
        d2 = np.sum((spts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(d2, axis=1)
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                centers[ci] = spts[mask].mean(axis=0)
    d2 = np.sum((spts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(d2, axis=1)
    weights = np.array([(labels == ci).mean() for ci in range(k)], dtype=np.float32)
    raw_centers = centers / scale
    # Sort by weight descending
    order = np.argsort(-weights)
    return raw_centers[order], weights[order]


def analyze_one(args: tuple[str, str, int | None, int | None]) -> tuple | None:
    rel_path, thumb_path, w, h = args
    try:
        with Image.open(thumb_path) as im:
            rgb = im.convert("RGB")
            tw, th = rgb.size
            rgb.thumbnail((96, 96), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
    except Exception:
        return None

    lin = srgb_to_linear(arr)
    lab = linear_rgb_to_oklab(lin)
    L = lab[:, :, 0]
    C = np.sqrt(lab[:, :, 1] ** 2 + lab[:, :, 2] ** 2)

    mean_L = float(L.mean())
    contrast = float(L.std())
    mean_C = float(C.mean())
    p95_C = float(np.percentile(C, 95))
    is_mono = 1 if p95_C < 0.035 else 0

    # Visual complexity: mean gradient magnitude on L channel
    if L.shape[0] >= 3 and L.shape[1] >= 3:
        gx = L[:, 2:] - L[:, :-2]
        gy = L[2:, :] - L[:-2, :]
        gm = np.sqrt(gx[1:-1, :] ** 2 + gy[:, 1:-1] ** 2)
        complexity = float(np.clip(gm.mean() * 2.5, 0.0, 1.0))
    else:
        complexity = 0.0

    aspect = float(w / h) if (w and h and h > 0) else (float(tw / th) if th > 0 else 1.0)

    # Subsample up to 1,600 pixels for fast 3-color OKLab palette
    flat = lab.reshape(-1, 3)
    step = max(1, flat.shape[0] // 1600)
    pts = flat[::step]
    centers, weights = _fast_kmeans_oklab(pts, k=3, iters=6)

    palette = []
    for c_lab, cw in zip(centers, weights):
        c_lin = np.clip(oklab_to_linear_rgb(c_lab), 0.0, 1.0)
        c_srgb = np.clip(linear_to_srgb(c_lin) * 255.0 + 0.5, 0, 255).astype(int)
        hx = f"#{c_srgb[0]:02x}{c_srgb[1]:02x}{c_srgb[2]:02x}"
        cx, cy = linear_rgb_to_cie_xy(c_lin)
        chroma = float(np.hypot(c_lab[1], c_lab[2]))
        palette.append({
            "hex": hx,
            "L": round(float(c_lab[0]), 4),
            "a": round(float(c_lab[1]), 4),
            "b": round(float(c_lab[2]), 4),
            "C": round(chroma, 4),
            "x": round(cx, 4),
            "y": round(cy, 4),
            "w": round(float(cw), 3),
        })

    # Choose representative dominant color: prefer the most chromatic swatch with >= 12% weight
    # so colorful images on white/black paper still surface their true hue on CIE/OKLCH plots
    dom = max(palette, key=lambda s: s["w"] * (0.25 + 3.0 * s["C"]))

    return (
        rel_path,
        round(mean_L, 4),
        round(contrast, 4),
        round(mean_C, 4),
        round(p95_C, 4),
        is_mono,
        round(complexity, 4),
        round(aspect, 4),
        dom["L"], dom["a"], dom["b"],
        dom["x"], dom["y"], dom["hex"],
        json.dumps(palette, separators=(",", ":")),
    )


def init_table(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS perceptual (
            rel_path TEXT PRIMARY KEY,
            mean_L REAL,
            contrast REAL,
            mean_C REAL,
            p95_C REAL,
            is_mono INTEGER,
            complexity REAL,
            aspect REAL,
            dom_L REAL,
            dom_a REAL,
            dom_b REAL,
            dom_x REAL,
            dom_y REAL,
            dom_hex TEXT,
            palette_json TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_perc_mono ON perceptual(is_mono)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_perc_L ON perceptual(mean_L)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_perc_C ON perceptual(mean_C)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_perc_comp ON perceptual(complexity)")


def main():
    ap = argparse.ArgumentParser(description="Compute perceptual & colorimetric descriptors into SQLite + NPZ")
    ap.add_argument("--force", action="store_true", help="Recompute all images even if already present")
    args = ap.parse_args()

    t0 = time.time()
    conn = sqlite3.connect(cfg.db_path)
    init_table(conn)

    rows = conn.execute(
        "SELECT rel_path, thumb_name, width, height FROM images ORDER BY rel_path"
    ).fetchall()
    live_paths = {r[0] for r in rows}

    # Prune stale perceptual rows
    existing = {r[0] for r in conn.execute("SELECT rel_path FROM perceptual")}
    stale = existing - live_paths
    if stale:
        conn.executemany("DELETE FROM perceptual WHERE rel_path = ?", [(rp,) for rp in stale])

    jobs = []
    for rp, tn, w, h in rows:
        if not args.force and rp in existing:
            continue
        if not tn:
            continue
        tp = cfg.thumbs_dir / tn
        if tp.exists():
            jobs.append((rp, str(tp), w, h))

    print(f"Perceptual index: {len(rows):,} total | {len(existing) - len(stale):,} cached | {len(jobs):,} to compute | {len(stale):,} pruned", flush=True)

    computed = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=8) as ex:
            batch = []
            for res in ex.map(analyze_one, jobs, chunksize=64):
                if res is None:
                    continue
                batch.append(res)
                computed += 1
                if len(batch) >= 500:
                    conn.executemany("""
                        INSERT OR REPLACE INTO perceptual
                        (rel_path, mean_L, contrast, mean_C, p95_C, is_mono, complexity, aspect,
                         dom_L, dom_a, dom_b, dom_x, dom_y, dom_hex, palette_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, batch)
                    batch.clear()
            if batch:
                conn.executemany("""
                    INSERT OR REPLACE INTO perceptual
                    (rel_path, mean_L, contrast, mean_C, p95_C, is_mono, complexity, aspect,
                     dom_L, dom_a, dom_b, dom_x, dom_y, dom_hex, palette_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, batch)
    conn.commit()

    # Export compact vectorized NPZ for sub-millisecond OKLab Delta-E palette queries
    p_rows = conn.execute(
        "SELECT rel_path, palette_json, mean_L, contrast, mean_C, is_mono, complexity, aspect FROM perceptual ORDER BY rel_path"
    ).fetchall()
    conn.close()

    rel_paths = []
    pal_lab = np.zeros((len(p_rows), 3, 3), dtype=np.float32)
    pal_w = np.zeros((len(p_rows), 3), dtype=np.float32)
    for i, (rp, pjson, *_rest) in enumerate(p_rows):
        rel_paths.append(rp)
        try:
            pals = json.loads(pjson)
            for j, sw in enumerate(pals[:3]):
                pal_lab[i, j, 0] = sw["L"]
                pal_lab[i, j, 1] = sw["a"]
                pal_lab[i, j, 2] = sw["b"]
                pal_w[i, j] = sw["w"]
        except Exception:
            pass

    npz_path = cfg.cache_dir / "perceptual.npz"
    np.savez_compressed(
        npz_path,
        rel_paths=np.array(rel_paths, dtype=object),
        pal_lab=pal_lab,
        pal_w=pal_w,
    )
    print(f"Computed {computed:,} images in {time.time() - t0:.1f}s -> SQLite + {npz_path} ({npz_path.stat().st_size/1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
