#!/usr/bin/env python3
"""Compute CLIP visual embeddings on Apple Silicon MPS from the local WebP thumbnail cache.

Stores:
  - ~/.cache/pictures-index/embeddings.npz       (rel_paths, folders, vectors [N, D] float16)
  - ~/.cache/pictures-index/folder_centroids.npz (folders, centroids [M, D] float32, counts)

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/embed_index.py
"""
import os
import sqlite3
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import open_clip
from PIL import Image
import torch

CACHE_DIR = Path.home() / ".cache" / "pictures-index"
THUMBS_DIR = CACHE_DIR / "thumbs"
DB_PATH = CACHE_DIR / "index.sqlite"
EMB_PATH = CACHE_DIR / "embeddings.npz"
CENTROID_PATH = CACHE_DIR / "folder_centroids.npz"

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

def main():
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading CLIP {MODEL_NAME} ({PRETRAINED}) on {device}...", flush=True)
    t0 = time.time()
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED, device=device)
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s.", flush=True)

    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT rel_path, folder, thumb_name FROM images ORDER BY rel_path").fetchall()
    conn.close()

    # Load existing embeddings to avoid recomputing unchanged paths
    existing = {}
    if EMB_PATH.exists():
        d = np.load(EMB_PATH, allow_pickle=True)
        for rp, vec in zip(d["rel_paths"], d["vectors"]):
            existing[str(rp)] = vec.astype(np.float32)

    to_embed = []
    for rp, folder, thumb in rows:
        if rp not in existing and (THUMBS_DIR / thumb).exists():
            to_embed.append((rp, folder, THUMBS_DIR / thumb))

    print(f"Total indexed: {len(rows)} | Already embedded: {len(rows) - len(to_embed)} | To embed: {len(to_embed)}", flush=True)

    BATCH = 64
    t1 = time.time()
    for i in range(0, len(to_embed), BATCH):
        batch = to_embed[i : i + BATCH]
        imgs = []
        valid_rps = []
        for rp, _, tp in batch:
            try:
                with Image.open(tp) as im:
                    imgs.append(preprocess(im.convert("RGB")))
                    valid_rps.append(rp)
            except Exception:
                pass
        if not imgs:
            continue
        tensor = torch.stack(imgs).to(device)
        with torch.no_grad():
            feats = model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            vecs = feats.cpu().numpy().astype(np.float32)
        for rp, vec in zip(valid_rps, vecs):
            existing[rp] = vec

    if to_embed:
        print(f"Embedded {len(to_embed)} images in {time.time() - t1:.1f}s.", flush=True)

    # Assemble final arrays aligned with current DB
    rel_paths = []
    folders = []
    vectors = []
    for rp, folder, _ in rows:
        if rp in existing:
            rel_paths.append(rp)
            folders.append(folder)
            vectors.append(existing[rp])

    mat = np.stack(vectors).astype(np.float16) if vectors else np.zeros((0, 512), dtype=np.float16)
    np.savez_compressed(EMB_PATH, rel_paths=np.array(rel_paths, dtype=object), folders=np.array(folders, dtype=object), vectors=mat)

    # Compute normalized per-folder centroids
    by_folder = {}
    for f, v in zip(folders, vectors):
        by_folder.setdefault(f, []).append(v)

    c_folders = sorted(by_folder.keys())
    c_vecs = []
    c_counts = []
    for f in c_folders:
        mean_v = np.mean(by_folder[f], axis=0)
        norm = np.linalg.norm(mean_v)
        if norm > 0:
            mean_v = mean_v / norm
        c_vecs.append(mean_v.astype(np.float32))
        c_counts.append(len(by_folder[f]))

    np.savez_compressed(
        CENTROID_PATH,
        folders=np.array(c_folders, dtype=object),
        centroids=np.stack(c_vecs) if c_vecs else np.zeros((0, 512), dtype=np.float32),
        counts=np.array(c_counts, dtype=np.int32),
    )
    print(f"Saved {len(rel_paths)} embeddings -> {EMB_PATH} ({EMB_PATH.stat().st_size/1024:.1f} KiB)")
    print(f"Saved {len(c_folders)} folder centroids -> {CENTROID_PATH}")

if __name__ == "__main__":
    main()
