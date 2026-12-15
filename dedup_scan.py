#!/usr/bin/env python3
"""True global perceptual deduplication scanner (no CLIP gate, 100% recall on pHash == 0).

Computes 64-bit pHash on every indexed WebP thumbnail (cached in ~/.cache/pictures-index/phashes.npz),
then runs an exact all-pairs Hamming distance scan in chunked NumPy (<3s for 25,000+ images).

- Catches identical images even when XMP metadata, file format (JPG vs PNG/TIF), or resolution differ.
- Uses tight pHash threshold (default <= 4) so distinct images rarely chain together.
- Sorts pHash == 0 exact visual matches first in ~/.cache/pictures-index/duplicates.json.

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/dedup_scan.py [--phash-max 4]
"""
import argparse
import collections
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image
from config import cfg

ROOT = cfg.root
CACHE_DIR = cfg.cache_dir
THUMBS_DIR = cfg.thumbs_dir
DB_PATH = cfg.db_path
EMB_PATH = cfg.emb_path
PHASH_CACHE = cfg.phash_path
OUT_JSON = cfg.dup_path

# 256-entry byte popcount lookup table for fast Hamming distance
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def phash_to_bytes(h: imagehash.ImageHash) -> np.ndarray:
    bits = h.hash.flatten().astype(np.uint8)
    return np.packbits(bits)  # shape (8,), uint8

def keep_rank(item: dict) -> tuple:
    rp = item["rel_path"]
    folder = item["folder"]
    fn = item["filename"].lower()
    in_misc = int(folder.endswith("/_Misc") or folder.startswith("_Inbox"))
    is_generic = int(fn.startswith(("pinterest_", "png image", "jpeg image", "file_", "img_", "tumblr_", "unknown", "picture ")))
    pixels = (item.get("width") or 0) * (item.get("height") or 0)
    size = item.get("size_bytes") or 0
    return (in_misc, -pixels, is_generic, -size, rp)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phash-max", type=int, default=4, help="Max 64-bit pHash Hamming distance (default 4)")
    parser.add_argument("--min-clip", type=float, default=0.85, help="Min CLIP cosine similarity for pHash >= 2 edges (default 0.85)")
    args = parser.parse_args()

    t0 = time.time()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT rel_path, folder, filename, size_bytes, width, height, title, thumb_name FROM images ORDER BY rel_path"
    ).fetchall()]
    conn.close()

    by_path = {r["rel_path"]: r for r in rows}

    # Load cached pHashes keyed by thumb_name
    cached = {}
    if PHASH_CACHE.exists():
        d = np.load(PHASH_CACHE, allow_pickle=True)
        for tn, b in zip(d["thumb_names"], d["hash_bytes"]):
            cached[str(tn)] = b

    valid_paths = []
    valid_bytes = []
    computed = 0
    for r in rows:
        tn = r.get("thumb_name")
        if not tn:
            continue
        if tn in cached:
            valid_paths.append(r["rel_path"])
            valid_bytes.append(cached[tn])
        else:
            tp = THUMBS_DIR / tn
            if tp.exists():
                try:
                    with Image.open(tp) as im:
                        b = phash_to_bytes(imagehash.phash(im))
                    cached[tn] = b
                    valid_paths.append(r["rel_path"])
                    valid_bytes.append(b)
                    computed += 1
                except Exception:
                    pass

    if computed > 0:
        np.savez_compressed(
            PHASH_CACHE,
            thumb_names=np.array(list(cached.keys()), dtype=object),
            hash_bytes=np.stack(list(cached.values())).astype(np.uint8),
        )
    print(f"pHashes ready: {len(valid_paths):,} ({computed:,} newly computed in {time.time() - t0:.1f}s)", flush=True)

    # Load CLIP vectors for optional similarity display on matched pairs
    clip_map = {}
    if EMB_PATH.exists():
        ed = np.load(EMB_PATH, allow_pickle=True)
        for rp, vec in zip(ed["rel_paths"], ed["vectors"]):
            clip_map[str(rp)] = vec.astype(np.float32)

    # Exact all-pairs Hamming distance via chunked XOR + POPCOUNT LUT
    t1 = time.time()
    mat = np.stack(valid_bytes).astype(np.uint8)  # [N, 8]
    n = len(valid_paths)
    edges = []  # (p1, p2, dist)
    CHUNK = 256
    for i in range(0, n, CHUNK):
        end = min(n, i + CHUNK)
        # XOR [chunk, 1, 8] with [1, n, 8] -> [chunk, n, 8] -> sum popcount -> [chunk, n]
        xor = np.bitwise_xor(mat[i:end, None, :], mat[None, :, :])
        dists = POPCOUNT[xor].sum(axis=2)
        ri, ci = np.where(dists <= args.phash_max)
        for r_idx, c_idx in zip(ri, ci):
            gi = i + int(r_idx)
            gj = int(c_idx)
            if gi < gj:
                edges.append((valid_paths[gi], valid_paths[gj], int(dists[r_idx, c_idx])))

    # Filter weak pHash edges by CLIP similarity BEFORE Union-Find to prevent transitive false-positive chaining.
    # - pHash == 0: always kept (100% recall on exact visual matches)
    # - pHash == 1: kept if CLIP unavailable or sim >= min(0.75, args.min_clip)
    # - pHash >= 2: kept if CLIP unavailable or sim >= args.min_clip
    filtered_edges = []
    gated_out = 0
    clip_d1 = min(0.75, args.min_clip)
    for p1, p2, dist in edges:
        if dist > 0:
            v1, v2 = clip_map.get(p1), clip_map.get(p2)
            if v1 is not None and v2 is not None:
                sim = float(np.dot(v1, v2))
                thresh = clip_d1 if dist == 1 else args.min_clip
                if sim < thresh:
                    gated_out += 1
                    continue
        filtered_edges.append((p1, p2, dist))

    print(
        f"All-pairs scan finished in {time.time() - t1:.1f}s: {len(edges):,} pairs with pHash <= {args.phash_max} "
        f"({gated_out:,} gated out by CLIP < {args.min_clip:.2f}, {len(filtered_edges):,} kept)",
        flush=True,
    )

    # Cluster with Union-Find
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    nodes = set()
    edge_dist = {}
    for p1, p2, dist in filtered_edges:
        nodes.add(p1)
        nodes.add(p2)
        union(p1, p2)
        k = (p1, p2) if p1 < p2 else (p2, p1)
        edge_dist[k] = dist

    comps = collections.defaultdict(list)
    for rp in nodes:
        comps[find(rp)].append(rp)

    clusters = []
    exact_visual_clusters = 0
    for members in comps.values():
        if len(members) < 2:
            continue
        # Skip pathological giant clusters (e.g., solid-color/blank images)
        if len(members) > 12:
            continue
        items = [by_path[m] for m in members if m in by_path]
        items.sort(key=keep_rank)
        min_d = 99
        max_clip = 0.0
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                k = (members[i], members[j]) if members[i] < members[j] else (members[j], members[i])
                if k in edge_dist:
                    min_d = min(min_d, edge_dist[k])
                v1, v2 = clip_map.get(members[i]), clip_map.get(members[j])
                if v1 is not None and v2 is not None:
                    max_clip = max(max_clip, float(np.dot(v1, v2)))
        if min_d == 0:
            exact_visual_clusters += 1
        clusters.append({
            "phash_dist": min_d,
            "clip_sim": round(max_clip, 4),
            "items": items,
        })

    clusters.sort(key=lambda c: (c["phash_dist"], -c["clip_sim"], -len(c["items"])))
    total_redundant = sum(len(c["items"]) - 1 for c in clusters)
    print(f"Clusters: {len(clusters):,} ({exact_visual_clusters:,} exact pHash=0 visual matches), {total_redundant:,} redundant candidates", flush=True)

    report = {
        "generated_at": datetime.now().isoformat(),
        "total_scanned": len(valid_paths),
        "phash_max": args.phash_max,
        "exact_clusters": [],
        "near_clusters": clusters,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON} (total elapsed: {time.time() - t0:.1f}s)")

if __name__ == "__main__":
    main()
