#!/usr/bin/env python3
"""Auto-Filing Assist Prototype: suggest top-3 target folders for new/unsorted images.

Combines CLIP visual kNN voting + folder centroid similarity against ~/.cache/pictures-index/.

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/auto_filer.py <image_or_folder> [--top 3] [--limit 20]
"""
import argparse
import collections
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import open_clip
from PIL import Image
import pillow_heif
from rich.console import Console
from rich.table import Table
import torch

pillow_heif.register_heif_opener()

CACHE_DIR = Path.home() / ".cache" / "pictures-index"
EMB_PATH = CACHE_DIR / "embeddings.npz"
CENTROID_PATH = CACHE_DIR / "folder_centroids.npz"
IMAGE_EXTS = {".jpg", ".png", ".gif", ".webp", ".tif", ".heic", ".avif", ".bmp"}

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", help="Single image file or directory of unsorted images")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    console = Console()
    if not EMB_PATH.exists() or not CENTROID_PATH.exists():
        console.print("[red]Embeddings not found. Run _Tools/embed_index.py first.[/red]")
        return

    emb_data = np.load(EMB_PATH, allow_pickle=True)
    lib_folders = emb_data["folders"]
    lib_vecs = emb_data["vectors"].astype(np.float32)

    cent_data = np.load(CENTROID_PATH, allow_pickle=True)
    cent_folders = cent_data["folders"]
    cent_vecs = cent_data["centroids"].astype(np.float32)

    target = Path(args.target)
    if target.is_file():
        files = [target]
    else:
        files = sorted([
            p for p in target.rglob("*")
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS and p.lstat().st_blocks > 0
        ])[: args.limit]

    if not files:
        console.print("No local images found to classify.")
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED, device=device)
    model.eval()

    table = Table(title=f"Auto-Filing Suggestions ({len(files)} images against {len(cent_folders)} folders)")
    table.add_column("Image", style="cyan", max_width=38)
    table.add_column("Top Suggested Folders (score)", style="green")

    for p in files:
        try:
            with Image.open(p) as im:
                t = preprocess(im.convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                f = model.encode_image(t)
                f = f / f.norm(dim=-1, keepdim=True)
                vec = f.cpu().numpy()[0].astype(np.float32)
        except Exception as e:
            table.add_row(p.name, f"[red]error: {e}[/red]")
            continue

        # 1. Centroid similarity
        c_sims = cent_vecs @ vec
        # 2. Top-15 kNN weighted folder votes
        i_sims = lib_vecs @ vec
        top_k_idx = np.argsort(i_sims)[-15:][::-1]
        knn_scores = collections.defaultdict(float)
        for idx in top_k_idx:
            knn_scores[str(lib_folders[idx])] += max(0.0, float(i_sims[idx])) / 15.0

        # Blend 60% centroid + 40% kNN density (skip _Misc / _Inbox catch-all folders)
        combined = []
        for f_name, cs in zip(cent_folders, c_sims):
            fn = str(f_name)
            if fn.endswith("/_Misc") or fn.startswith("_Inbox"):
                continue
            score = 0.6 * float(cs) + 0.4 * knn_scores.get(fn, 0.0)
            combined.append((score, fn))
        combined.sort(reverse=True)

        suggestions = "  |  ".join(f"{fn} ({sc:.2f})" for sc, fn in combined[: args.top])
        table.add_row(p.name, suggestions)

    console.print(table)

if __name__ == "__main__":
    main()
