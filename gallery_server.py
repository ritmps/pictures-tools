#!/usr/bin/env python3
"""Lightweight local Pinterest-style masonry gallery for the Pictures library.

Reads from ~/.cache/pictures-index/index.sqlite + WebP thumbnails.
Run:
  ~/.venvs/pictures-tools/bin/python _Tools/gallery_server.py
Then open: http://127.0.0.1:8765
"""
import collections
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Ensure Homebrew / local bins are on PATH when launched from a macOS GUI .app
_extra_bins = ["/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".local" / "bin")]
_cur_path = os.environ.get("PATH", "").split(":")
os.environ["PATH"] = ":".join([b for b in _extra_bins if os.path.isdir(b) and b not in _cur_path] + _cur_path)

import numpy as np
from PIL import Image, ImageOps, ImageStat
Image.MAX_IMAGE_PIXELS = 500_000_000
import pillow_heif
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Route
import uvicorn
from config import cfg

pillow_heif.register_heif_opener()

ROOT = cfg.root
INBOX_DIR = cfg.inbox_dir
LOG_DIR = cfg.log_dir
LOG_DIR.mkdir(parents=True, exist_ok=True)
INBOX_LOG = LOG_DIR / "inbox_filed.jsonl"
VLM_QUEUE = LOG_DIR / "vlm_queue.txt"

CANONICAL_EXT = {".jpeg": ".jpg", ".tiff": ".tif", ".epsf": ".eps"}

CACHE_DIR = cfg.cache_dir
THUMBS_DIR = cfg.thumbs_dir
DB_PATH = cfg.db_path
EMB_PATH = cfg.emb_path
CENTROID_PATH = cfg.centroid_path
PERC_PATH = CACHE_DIR / "perceptual.npz"
DUP_PATH = cfg.dup_path
DUP_LOG = LOG_DIR / "dedup_resolved.jsonl"
TRAJ_DIR = LOG_DIR / "trajectories"
IMAGE_EXTS = {".jpg", ".png", ".gif", ".webp", ".tif", ".heic", ".avif", ".bmp"}

_EMB_CACHE = {"mtime": 0.0, "paths": None, "folders": None, "vecs": None, "path_to_idx": None}

def get_embeddings():
    """Fast pure-NumPy loader for precomputed CLIP embeddings (no PyTorch startup)."""
    if not EMB_PATH.exists():
        raise HTTPException(400, "CLIP embeddings not built yet. Run _Tools/embed_index.py first.")
    cur_mtime = EMB_PATH.stat().st_mtime
    if _EMB_CACHE["vecs"] is not None and _EMB_CACHE["mtime"] == cur_mtime:
        return _EMB_CACHE
    d = np.load(EMB_PATH, allow_pickle=True)
    paths = [str(p) for p in d["rel_paths"]]
    folders = [str(f) for f in d["folders"]]
    vecs = d["vectors"].astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-8)
    _EMB_CACHE.update({
        "mtime": cur_mtime,
        "paths": paths,
        "folders": folders,
        "vecs": vecs,
        "path_to_idx": {p: i for i, p in enumerate(paths)},
    })
    return _EMB_CACHE

_PERC_CACHE = {"mtime": 0.0, "paths": None, "pal_lab": None, "pal_w": None, "path_to_idx": None}
_TYP_CACHE = {"mtime": 0.0, "scores": None}

def get_perceptual():
    if not PERC_PATH.exists():
        return None
    cur_mtime = PERC_PATH.stat().st_mtime
    if _PERC_CACHE["pal_lab"] is not None and _PERC_CACHE["mtime"] == cur_mtime:
        return _PERC_CACHE
    d = np.load(PERC_PATH, allow_pickle=True)
    paths = [str(p) for p in d["rel_paths"]]
    _PERC_CACHE.update({
        "mtime": cur_mtime,
        "paths": paths,
        "pal_lab": d["pal_lab"].astype(np.float32),
        "pal_w": d["pal_w"].astype(np.float32),
        "path_to_idx": {p: i for i, p in enumerate(paths)},
    })
    return _PERC_CACHE

def _palette_similarity_scores(perc: dict, q_idx: int) -> np.ndarray:
    """Vectorized 3-swatch weighted symmetric Chamfer OKLab similarity in [0, 1]."""
    pal_lab = perc["pal_lab"]  # (N, 3, 3)
    pal_w = perc["pal_w"]      # (N, 3)
    q_lab = pal_lab[q_idx]     # (3, 3)
    q_w = pal_w[q_idx]         # (3,)
    # Pairwise OKLab Delta-E between each query swatch (3) and each candidate swatch (3)
    diff = pal_lab[:, None, :, :] - q_lab[None, :, None, :]  # (N, 3, 3, 3)
    dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))          # (N, 3, 3)
    qw_sum = float(q_w.sum()) or 1.0
    pw_sum = np.maximum(pal_w.sum(axis=1), 1e-6)
    d_fwd = (dist_mat.min(axis=2) * q_w[None, :]).sum(axis=1) / qw_sum
    d_bwd = (dist_mat.min(axis=1) * pal_w).sum(axis=1) / pw_sum
    chamfer = 0.5 * (d_fwd + d_bwd)
    return np.exp(-chamfer / 0.14).astype(np.float32)

def _hex_to_oklab(hex_str: str) -> np.ndarray | None:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        r, g, b = int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0
    except ValueError:
        return None
    def _lin(c): return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    rl, gl, bl = _lin(r), _lin(g), _lin(b)
    l_ = max(0.0, 0.4122214708 * rl + 0.5363325363 * gl + 0.0514459929 * bl) ** (1.0 / 3.0)
    m_ = max(0.0, 0.2119034982 * rl + 0.6806995451 * gl + 0.1073969566 * bl) ** (1.0 / 3.0)
    s_ = max(0.0, 0.0883024619 * rl + 0.2817188376 * gl + 0.6299787005 * bl) ** (1.0 / 3.0)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.array([L, a, b_], dtype=np.float32)

def get_typicality_map() -> dict[str, float]:
    """Cosine similarity of each embedded image to its own folder centroid (prototypicality)."""
    if not EMB_PATH.exists() or not CENTROID_PATH.exists():
        return {}
    cur_mtime = max(EMB_PATH.stat().st_mtime, CENTROID_PATH.stat().st_mtime)
    if _TYP_CACHE["scores"] is not None and _TYP_CACHE["mtime"] == cur_mtime:
        return _TYP_CACHE["scores"]
    emb = get_embeddings()
    cd = np.load(CENTROID_PATH, allow_pickle=True)
    cent_map = {str(f): v.astype(np.float32) for f, v in zip(cd["folders"], cd["centroids"])}
    scores: dict[str, float] = {}
    for rp, f, v in zip(emb["paths"], emb["folders"], emb["vecs"]):
        cv = cent_map.get(f)
        if cv is not None:
            scores[rp] = float(np.dot(v, cv))
    _TYP_CACHE.update({"mtime": cur_mtime, "scores": scores})
    return scores

_CLIP_STATE = {
    "loaded": False, "model": None, "preprocess": None, "tokenizer": None, "device": "cpu",
    "paths": None, "folders": None, "vecs": None, "cent_folders": None, "cent_vecs": None, "mtime": 0.0,
}

def get_clip():
    if not EMB_PATH.exists():
        raise HTTPException(400, "CLIP embeddings not built yet. Run _Tools/embed_index.py first.")
    cur_mtime = EMB_PATH.stat().st_mtime
    if _CLIP_STATE["loaded"] and _CLIP_STATE["mtime"] == cur_mtime:
        return _CLIP_STATE
    if not _CLIP_STATE["loaded"]:
        import open_clip
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(cfg.clip_model, pretrained=cfg.clip_pretrained, device=device)
        model.eval()
        tokenizer = open_clip.get_tokenizer(cfg.clip_model)
        _CLIP_STATE.update({"loaded": True, "model": model, "preprocess": preprocess, "tokenizer": tokenizer, "device": device})
    d = np.load(EMB_PATH, allow_pickle=True)
    cd = np.load(CENTROID_PATH, allow_pickle=True) if CENTROID_PATH.exists() else None
    _CLIP_STATE.update({
        "paths": [str(p) for p in d["rel_paths"]],
        "folders": [str(f) for f in d["folders"]],
        "vecs": d["vectors"].astype(np.float32),
        "cent_folders": [str(f) for f in cd["folders"]] if cd is not None else [],
        "cent_vecs": cd["centroids"].astype(np.float32) if cd is not None else np.zeros((0, 512), dtype=np.float32),
        "mtime": cur_mtime,
    })
    return _CLIP_STATE

_DIR_CACHE = {"ts": 0.0, "tree": {}}

def get_folder_tree() -> dict[str, list[str]]:
    """Scan actual filesystem folders (depth <= 4) grouped by top-level bucket (cached 30s)."""
    import time
    now = time.time()
    if now - _DIR_CACHE["ts"] < 30.0 and _DIR_CACHE["tree"]:
        return _DIR_CACHE["tree"]
    skip_top = cfg.skip_top
    bundle_exts = {".graffle", ".app", ".rtfd", ".key", ".pages", ".numbers", ".procreate", ".sketch", ".bundle"}
    tree: dict[str, list[str]] = {}
    for top in sorted(ROOT.iterdir()):
        if not top.is_dir() or top.name.startswith(".") or top.name in skip_top:
            continue
        subs = [top.name]
        for dp, dns, _ in os.walk(top, onerror=lambda e: None):
            rel = Path(dp).relative_to(ROOT)
            if len(rel.parts) >= 4:
                dns[:] = []
                continue
            dns[:] = sorted(
                d for d in dns
                if not d.startswith(".") and Path(d).suffix.lower() not in bundle_exts
            )
            for d in dns:
                subs.append(str(rel / d))
        tree[top.name] = sorted(subs)
    _DIR_CACHE["ts"] = now
    _DIR_CACHE["tree"] = tree
    return tree
def get_db():
    if not DB_PATH.exists():
        raise HTTPException(500, f"Index not found at {DB_PATH}. Run _Tools/build_index.py first.")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

async def api_stats(request: Request):
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    tagged = conn.execute("SELECT COUNT(*) FROM images WHERE keywords != '' OR description != ''").fetchone()[0]
    folders = [dict(r) for r in conn.execute(
        "SELECT folder, COUNT(*) as cnt FROM images GROUP BY folder ORDER BY folder"
    ).fetchall()]
    kw_counter = collections.Counter()
    for (kws,) in conn.execute("SELECT keywords FROM images WHERE keywords != ''"):
        for k in kws.split(","):
            k = k.strip()
            if k:
                kw_counter[k] += 1

    # Stateless tool health check (zero persistent dirty flags)
    emb_missing = 0
    emb_stale = 0
    if EMB_PATH.exists():
        try:
            emb_map = get_embeddings()["path_to_idx"]
            db_thumbs = {r[0]: r[1] for r in conn.execute("SELECT rel_path, thumb_name FROM images")}
            for rp, tn in db_thumbs.items():
                if rp not in emb_map and tn and (THUMBS_DIR / tn).exists():
                    emb_missing += 1
            for rp in emb_map:
                if rp not in db_thumbs:
                    emb_stale += 1
        except Exception:
            pass
    else:
        emb_missing = total

    dedup_stale = False
    if not DUP_PATH.exists():
        dedup_stale = total > 0
    elif DB_PATH.exists() and DB_PATH.stat().st_mtime > DUP_PATH.stat().st_mtime + 2.0:
        dedup_stale = True

    conn.close()
    return JSONResponse({
        "total": total,
        "tagged": tagged,
        "folders": folders,
        "folder_tree": get_folder_tree(),
        "top_tags": [{"tag": t, "count": c} for t, c in kw_counter.most_common(400) if c >= 2],
        "tool_health": {
            "emb_missing": emb_missing,
            "emb_stale": emb_stale,
            "dedup_stale": dedup_stale,
            "untagged": max(0, total - tagged),
        },
    })

async def api_images(request: Request):
    qp = request.query_params
    q = qp.get("q", "")
    mode = qp.get("mode", "fts")
    folder = qp.get("folder", "")
    include_subs = qp.get("subfolders", "0") == "1"
    tag = qp.get("tag", "")
    similar_to = qp.get("similar_to", "").strip()
    sort_mode = qp.get("sort", "").strip()
    color_hex = qp.get("color", "").strip()
    try:
        color_tol = max(0.04, min(0.45, float(qp.get("color_tol", "0.16") or 0.16)))
    except ValueError:
        color_tol = 0.16
    chroma_mode = qp.get("chroma", "").strip()
    lightness_mode = qp.get("lightness", "").strip()
    aspect_mode = qp.get("aspect", "").strip()
    try:
        min_sim = max(0.0, min(0.99, float(qp.get("min_sim", "0") or 0)))
    except ValueError:
        min_sim = 0.0
    limit = max(1, min(500, int(qp.get("limit", "120"))))
    offset = max(0, int(qp.get("offset", "0")))
    try:
        seed = max(0, int(qp.get("seed", "0") or 0))
    except ValueError:
        seed = 0
    conn = get_db()
    has_perc = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='perceptual'").fetchone() is not None

    # Precompute vectorized OKLab color distance map if a target color is active
    color_dist_map: dict[str, float] | None = None
    if color_hex:
        target_lab = _hex_to_oklab(color_hex)
        perc = get_perceptual()
        if target_lab is not None and perc is not None:
            diffs = np.linalg.norm(perc["pal_lab"] - target_lab[None, None, :], axis=2)  # [N, 3]
            diffs = np.where(perc["pal_w"] >= 0.06, diffs, 9.0)
            min_d = diffs.min(axis=1)
            ok_idx = np.where(min_d <= color_tol)[0]
            color_dist_map = {perc["paths"][int(i)]: float(min_d[int(i)]) for i in ok_idx}

    def perceptual_matches(item: dict) -> bool:
        if color_dist_map is not None and item["rel_path"] not in color_dist_map:
            return False
        if chroma_mode == "mono" and item.get("is_mono") != 1:
            return False
        if chroma_mode == "color" and item.get("is_mono") == 1:
            return False
        if chroma_mode == "vivid" and (item.get("mean_C") or 0.0) < 0.08:
            return False
        if lightness_mode == "dark" and (item.get("mean_L") or 0.5) > 0.36:
            return False
        if lightness_mode == "mid" and not (0.36 < (item.get("mean_L") or 0.5) < 0.68):
            return False
        if lightness_mode == "light" and (item.get("mean_L") or 0.5) < 0.68:
            return False
        if aspect_mode:
            asp = item.get("aspect") or ((item.get("width") or 1) / max(1, (item.get("height") or 1)))
            if aspect_mode == "landscape" and asp < 1.15:
                return False
            if aspect_mode == "portrait" and asp > 0.87:
                return False
            if aspect_mode == "square" and not (0.87 <= asp <= 1.15):
                return False
        return True

    def apply_python_sort(items_list: list[dict]):
        if seed > 0 and sort_mode == "stratified":
            import random
            rng = random.Random(seed)
            by_f: dict[str, list[dict]] = collections.defaultdict(list)
            for it in items_list:
                by_f[it["folder"]].append(it)
            f_keys = list(by_f.keys())
            rng.shuffle(f_keys)
            for fk in f_keys:
                rng.shuffle(by_f[fk])
            out = []
            while f_keys:
                nxt = []
                for fk in f_keys:
                    if by_f[fk]:
                        out.append(by_f[fk].pop())
                    if by_f[fk]:
                        nxt.append(fk)
                f_keys = nxt
            items_list[:] = out
        elif seed > 0:
            import random
            random.Random(seed).shuffle(items_list)
        elif sort_mode == "recent":
            items_list.sort(key=lambda x: -(x.get("mtime") or 0))
        elif sort_mode == "dark":
            items_list.sort(key=lambda x: x.get("mean_L") if x.get("mean_L") is not None else 0.5)
        elif sort_mode == "light":
            items_list.sort(key=lambda x: -(x.get("mean_L") if x.get("mean_L") is not None else 0.5))
        elif sort_mode == "vivid":
            items_list.sort(key=lambda x: -(x.get("mean_C") if x.get("mean_C") is not None else 0.0))
        elif sort_mode == "minimal":
            items_list.sort(key=lambda x: x.get("complexity") if x.get("complexity") is not None else 0.5)
        elif sort_mode == "dense":
            items_list.sort(key=lambda x: -(x.get("complexity") if x.get("complexity") is not None else 0.0))
        elif sort_mode in ("typical", "outlier"):
            tmap = get_typicality_map()
            if sort_mode == "typical":
                items_list.sort(key=lambda x: -tmap.get(x["rel_path"], -1.0))
            else:
                items_list.sort(key=lambda x: tmap.get(x["rel_path"], 2.0))
        elif color_dist_map is not None:
            items_list.sort(key=lambda x: color_dist_map.get(x["rel_path"], 9.0))

    select_cols = (
        """i.rel_path, i.folder, i.filename, i.width, i.height, i.mtime, i.artist, i.title,
           i.description, i.medium, i.era, i.keywords, i.thumb_name,
           p.mean_L, p.contrast, p.mean_C, p.is_mono, p.complexity, p.aspect, p.dom_hex, p.palette_json"""
        if has_perc else
        """i.rel_path, i.folder, i.filename, i.width, i.height, i.mtime, i.artist, i.title,
           i.description, i.medium, i.era, i.keywords, i.thumb_name"""
    )
    from_sql = "images i LEFT JOIN perceptual p ON p.rel_path = i.rel_path" if has_perc else "images i"

    def folder_matches(item_folder: str) -> bool:
        f = folder.strip()
        if not f:
            return True
        if include_subs:
            return item_folder == f or item_folder.startswith(f + "/")
        return item_folder == f

    # First-class "More Like This" filter:
    #   sim_mode == "chromatic" -> 3-swatch OKLab palette similarity (weighted symmetric Chamfer)
    #   sim_mode == "blend"     -> 50/50 CLIP visual + OKLab palette similarity
    #   mode == "visual"        -> CLIP cosine similarity
    #   mode == "fts"           -> Keyword / Tag metadata overlap (Jaccard over keywords + artist + medium + era)
    # Composes with min_sim slider, folder, tag, q, Brainstorm seed, and infinite scroll.
    sim_mode = (request.query_params.get("sim_mode") or "").strip().lower()
    if similar_to:
        if sim_mode in ("chromatic", "blend"):
            perc = get_perceptual()
            if perc is None:
                conn.close()
                return JSONResponse({"total": 0, "items": [], "error": "Perceptual index not built yet."})
            p_idx = perc["path_to_idx"].get(similar_to)
            if p_idx is None:
                conn.close()
                return JSONResponse({"total": 0, "items": [], "error": "Image not in perceptual color index yet."})
            c_sims = _palette_similarity_scores(perc, p_idx)
            c_sims[p_idx] = -2.0

            if sim_mode == "blend":
                emb = get_embeddings()
                e_idx = emb["path_to_idx"].get(similar_to)
                if e_idx is None:
                    conn.close()
                    return JSONResponse({"total": 0, "items": [], "error": "Image not in CLIP index yet."})
                v_sims = emb["vecs"] @ emb["vecs"][e_idx]
                v_sims[e_idx] = -2.0
                # Map perceptual scores onto CLIP index order
                c_map = {perc["paths"][i]: float(c_sims[i]) for i in range(len(c_sims))}
                c_aligned = np.array([c_map.get(rp, -2.0) for rp in emb["paths"]], dtype=np.float32)
                valid = (c_aligned >= 0.0) & (v_sims > -1.5)
                sims = np.where(valid, 0.5 * v_sims + 0.5 * c_aligned, -2.0)
                order = np.argsort(-sims)[:500]
                if min_sim > 0.0:
                    order = order[sims[order] >= min_sim]
                if len(order) == 0:
                    conn.close()
                    return JSONResponse({"total": 0, "items": []})
                ranked_paths = [emb["paths"][int(i)] for i in order]
                sim_map = {emb["paths"][int(i)]: round(float(sims[int(i)]), 3) for i in order}
            else:
                order = np.argsort(-c_sims)[:500]
                if min_sim > 0.0:
                    order = order[c_sims[order] >= min_sim]
                if len(order) == 0:
                    conn.close()
                    return JSONResponse({"total": 0, "items": []})
                ranked_paths = [perc["paths"][int(i)] for i in order]
                sim_map = {perc["paths"][int(i)]: round(float(c_sims[int(i)]), 3) for i in order}

            placeholders = ",".join("?" * len(ranked_paths))
            rows = conn.execute(
                f"""SELECT {select_cols}
                    FROM {from_sql} WHERE i.rel_path IN ({placeholders})""",
                ranked_paths,
            ).fetchall()
            conn.close()
            by_path = {r["rel_path"]: dict(r) for r in rows}
            filtered = []
            for rp in ranked_paths:
                item = by_path.get(rp)
                if not item:
                    continue
                if not folder_matches(item["folder"]):
                    continue
                if tag.strip() and tag.strip().lower() not in (item["keywords"] or "").lower():
                    continue
                if not perceptual_matches(item):
                    continue
                item["sim"] = sim_map.get(rp)
                filtered.append(item)
            if seed > 0 or sort_mode:
                apply_python_sort(filtered)
            return JSONResponse({"total": len(filtered), "items": filtered[offset : offset + limit]})

        if mode == "fts":
            src_row = conn.execute(
                "SELECT rel_path, artist, medium, era, keywords FROM images WHERE rel_path = ?",
                (similar_to,),
            ).fetchone()
            if not src_row:
                conn.close()
                return JSONResponse({"total": 0, "items": []})
            def _tok_set(r):
                s = {k.strip().lower() for k in (r["keywords"] or "").split(",") if k.strip()}
                for field in ("artist", "medium", "era"):
                    v = (r[field] or "").strip().lower()
                    if v:
                        s.add(f"{field}:{v}")
                return s
            src_toks = _tok_set(src_row)
            if not src_toks:
                conn.close()
                return JSONResponse({"total": 0, "items": []})

            where_k, params_k = ["rel_path != ?"], [similar_to]
            if q.strip():
                tokens = [t.replace('"', "") for t in q.strip().split() if t.strip()]
                if tokens:
                    where_k.append("rowid IN (SELECT rowid FROM images_fts WHERE images_fts MATCH ?)")
                    params_k.append(" AND ".join(f'"{t}"*' for t in tokens))
            if folder.strip():
                f = folder.strip()
                if include_subs:
                    where_k.append("(folder = ? OR folder LIKE ?)")
                    params_k.extend([f, f + "/%"])
                else:
                    where_k.append("folder = ?")
                    params_k.append(f)
            if tag.strip():
                where_k.append("LOWER(keywords) LIKE ?")
                params_k.append(f"%{tag.strip().lower()}%")

            rows = conn.execute(
                f"""SELECT rel_path, folder, filename, width, height, mtime, artist, title, description, medium, era, keywords, thumb_name
                    FROM images WHERE {' AND '.join(where_k)}""",
                params_k,
            ).fetchall()
            conn.close()
            scored = []
            for r in rows:
                tset = _tok_set(r)
                if not tset:
                    continue
                inter = len(src_toks & tset)
                if inter == 0:
                    continue
                sim = inter / len(src_toks | tset)
                if sim < min_sim:
                    continue
                item = dict(r)
                item["sim"] = round(sim, 3)
                scored.append((sim, item))
            scored.sort(key=lambda x: -x[0])
            filtered = [it for _, it in scored[:500]]
            if seed > 0:
                import random
                random.Random(seed).shuffle(filtered)
            elif sort_mode == "recent":
                filtered.sort(key=lambda x: -(x.get("mtime") or 0))
            return JSONResponse({"total": len(filtered), "items": filtered[offset : offset + limit]})

        emb = get_embeddings()
        idx = emb["path_to_idx"].get(similar_to)
        if idx is None:
            conn.close()
            return JSONResponse({"total": 0, "items": [], "error": "Image not in CLIP index yet."})
        sims = emb["vecs"] @ emb["vecs"][idx]
        sims[idx] = -2.0
        order = np.argsort(-sims)[:500]
        if min_sim > 0.0:
            order = order[sims[order] >= min_sim]
        if len(order) == 0:
            conn.close()
            return JSONResponse({"total": 0, "items": []})
        ranked_paths = [emb["paths"][int(i)] for i in order]
        sim_map = {emb["paths"][int(i)]: round(float(sims[int(i)]), 3) for i in order}

        if q.strip():
            import torch
            clip = get_clip()
            tokens = clip["tokenizer"]([q.strip()]).to(clip["device"])
            with torch.no_grad():
                tfeat = clip["model"].encode_text(tokens)
                tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
                tvec = tfeat.cpu().numpy()[0].astype(np.float32)
            text_sims = emb["vecs"][order] @ tvec
            blended = 0.55 * sims[order] + 0.45 * text_sims
            reord = np.argsort(-blended)
            ranked_paths = [ranked_paths[int(i)] for i in reord]

        placeholders = ",".join("?" * len(ranked_paths))
        rows = conn.execute(
            f"""SELECT {select_cols}
                FROM {from_sql} WHERE i.rel_path IN ({placeholders})""",
            ranked_paths,
        ).fetchall()
        conn.close()
        by_path = {r["rel_path"]: dict(r) for r in rows}
        filtered = []
        for rp in ranked_paths:
            item = by_path.get(rp)
            if not item:
                continue
            if not folder_matches(item["folder"]):
                continue
            if tag.strip() and tag.strip().lower() not in (item["keywords"] or "").lower():
                continue
            if not perceptual_matches(item):
                continue
            item["sim"] = sim_map.get(rp)
            filtered.append(item)
        if seed > 0 or sort_mode:
            apply_python_sort(filtered)
        return JSONResponse({"total": len(filtered), "items": filtered[offset : offset + limit]})

    # Visual semantic search via CLIP text-to-image cosine similarity
    if mode == "visual" and q.strip():
        import torch
        clip = get_clip()
        tokens = clip["tokenizer"]([q.strip()]).to(clip["device"])
        with torch.no_grad():
            tfeat = clip["model"].encode_text(tokens)
            tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
            tvec = tfeat.cpu().numpy()[0].astype(np.float32)
        sims = clip["vecs"] @ tvec
        order = np.argsort(sims)[::-1]
        ranked_paths = [clip["paths"][i] for i in order[:400]]
        if not ranked_paths:
            conn.close()
            return JSONResponse({"total": 0, "items": []})
        placeholders = ",".join("?" * len(ranked_paths))
        rows = conn.execute(
            f"""SELECT {select_cols}
                FROM {from_sql} WHERE i.rel_path IN ({placeholders})""",
            ranked_paths,
        ).fetchall()
        conn.close()
        by_path = {r["rel_path"]: dict(r) for r in rows}
        filtered = []
        for rp in ranked_paths:
            item = by_path.get(rp)
            if not item:
                continue
            if not folder_matches(item["folder"]):
                continue
            if tag.strip() and tag.strip().lower() not in (item["keywords"] or "").lower():
                continue
            if not perceptual_matches(item):
                continue
            filtered.append(item)
        if seed > 0 or sort_mode:
            apply_python_sort(filtered)
        return JSONResponse({"total": len(filtered), "items": filtered[offset : offset + limit]})

    where = []
    params = []

    if q.strip():
        tokens = [t.replace('"', "") for t in q.strip().split() if t.strip()]
        fts_q = " AND ".join(f'"{t}"*' for t in tokens)
        where.append("i.rowid IN (SELECT rowid FROM images_fts WHERE images_fts MATCH ?)")
        params.append(fts_q)
    if folder.strip():
        f = folder.strip()
        if include_subs:
            where.append("(i.folder = ? OR i.folder LIKE ?)")
            params.extend([f, f + "/%"])
        else:
            where.append("i.folder = ?")
            params.append(f)
    if tag.strip():
        where.append("LOWER(i.keywords) LIKE ?")
        params.append(f"%{tag.strip().lower()}%")
    if has_perc:
        if chroma_mode == "mono":
            where.append("p.is_mono = 1")
        elif chroma_mode == "color":
            where.append("p.is_mono = 0")
        elif chroma_mode == "vivid":
            where.append("p.mean_C >= 0.08")
        if lightness_mode == "dark":
            where.append("p.mean_L <= 0.36")
        elif lightness_mode == "mid":
            where.append("p.mean_L > 0.36 AND p.mean_L < 0.68")
        elif lightness_mode == "light":
            where.append("p.mean_L >= 0.68")
        if aspect_mode == "landscape":
            where.append("p.aspect >= 1.15")
        elif aspect_mode == "portrait":
            where.append("p.aspect <= 0.87")
        elif aspect_mode == "square":
            where.append("p.aspect >= 0.87 AND p.aspect <= 1.15")

    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    # Use Python-side ranking when OKLab color match, CLIP typicality, or stratified shuffle is active
    if color_dist_map is not None or sort_mode in ("typical", "outlier", "stratified"):
        rows = conn.execute(f"SELECT {select_cols} FROM {from_sql} {where_sql}", params).fetchall()
        conn.close()
        items_list = [dict(r) for r in rows]
        if color_dist_map is not None:
            items_list = [it for it in items_list if it["rel_path"] in color_dist_map]
            for it in items_list:
                it["color_d"] = round(color_dist_map[it["rel_path"]], 3)
        apply_python_sort(items_list)
        return JSONResponse({"total": len(items_list), "items": items_list[offset : offset + limit]})

    total = conn.execute(f"SELECT COUNT(*) FROM {from_sql} {where_sql}", params).fetchone()[0]
    if seed > 0:
        order_sql = "ORDER BY ((((i.rowid * 2654435761 + ?) & 2147483647) * 2246822519) & 2147483647)"
        query_params = params + [seed, limit, offset]
    elif sort_mode == "recent":
        order_sql = "ORDER BY i.mtime DESC, i.rel_path"
        query_params = params + [limit, offset]
    elif sort_mode == "dark" and has_perc:
        order_sql = "ORDER BY p.mean_L ASC NULLS LAST, i.rel_path"
        query_params = params + [limit, offset]
    elif sort_mode == "light" and has_perc:
        order_sql = "ORDER BY p.mean_L DESC NULLS LAST, i.rel_path"
        query_params = params + [limit, offset]
    elif sort_mode == "vivid" and has_perc:
        order_sql = "ORDER BY p.mean_C DESC NULLS LAST, i.rel_path"
        query_params = params + [limit, offset]
    elif sort_mode == "minimal" and has_perc:
        order_sql = "ORDER BY p.complexity ASC NULLS LAST, i.rel_path"
        query_params = params + [limit, offset]
    elif sort_mode == "dense" and has_perc:
        order_sql = "ORDER BY p.complexity DESC NULLS LAST, i.rel_path"
        query_params = params + [limit, offset]
    else:
        order_sql = "ORDER BY (i.keywords != '') DESC, i.folder, i.filename"
        query_params = params + [limit, offset]
    rows = conn.execute(
        f"""SELECT {select_cols}
            FROM {from_sql} {where_sql}
            {order_sql}
            LIMIT ? OFFSET ?""",
        query_params,
    ).fetchall()
    conn.close()
    return JSONResponse({"total": total, "items": [dict(r) for r in rows]})

async def serve_thumb(request: Request):
    thumb_name = request.path_params["thumb_name"]
    p = (THUMBS_DIR / thumb_name).resolve()
    if not p.is_file() or p.parent != THUMBS_DIR.resolve():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/webp", headers={"Cache-Control": "no-cache"})

def to_display_rgb(im: Image.Image) -> Image.Image:
    """Safely convert 16-bit (I;16/I;16B/I;16L), float (F), or CMYK images to 8-bit sRGB."""
    if im.mode.startswith("I;16") or im.mode in ("I", "F"):
        arr = np.asarray(im, dtype=np.float32)
        lo, hi = float(np.percentile(arr, 0.5)), float(np.percentile(arr, 99.5))
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max())
        if hi > lo:
            arr = np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.zeros_like(arr, dtype=np.uint8)
        return Image.fromarray(arr).convert("RGB")
    return im.convert("RGB")

async def serve_raw(request: Request):
    rel_path = request.path_params["rel_path"]
    p = (ROOT / rel_path).resolve()
    if not str(p).startswith(str(ROOT)) or not os.path.lexists(p):
        raise HTTPException(404)
    # Auto-hydrate on demand if cloud-only so full-res lightbox never hits EDEADLK
    try:
        st = p.lstat()
        if st.st_size > 0 and st.st_blocks == 0:
            hydrate = cfg.hydrate_bin
            if hydrate.exists():
                subprocess.run([str(hydrate), "--timeout", "15", str(p)], capture_output=True)
        # Re-check readability after hydration attempt
        st2 = p.lstat()
        if st2.st_size > 0 and st2.st_blocks == 0:
            raise HTTPException(503, "File is cloud-only and could not be hydrated")
    except HTTPException:
        raise
    except OSError:
        raise HTTPException(503, "File temporarily unavailable (Google Drive EDEADLK)")
    # Transcode browser-unfriendly formats (TIFF, HEIC, 16-bit) on-the-fly to clean 8-bit JPEG
    if p.suffix.lower() in (".tif", ".tiff", ".heic", ".avif"):
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im)
                rgb = to_display_rgb(im)
                rgb.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                rgb.save(buf, "JPEG", quality=90)
                return Response(content=buf.getvalue(), media_type="image/jpeg")
        except Exception:
            pass
    try:
        with p.open("rb") as _chk:
            _chk.read(1)
    except OSError:
        raise HTTPException(503, "File temporarily unavailable")
    return FileResponse(p)

async def api_similar(request: Request):
    """Return top visually similar images to a given rel_path using CLIP cosine similarity."""
    rel_path = request.query_params.get("rel_path", "")
    limit = max(1, min(200, int(request.query_params.get("limit", "80"))))
    if not rel_path:
        raise HTTPException(400, "rel_path required")

    clip = get_clip()
    try:
        idx = clip["paths"].index(rel_path)
    except ValueError:
        raise HTTPException(404, "Image not found in CLIP index")

    qvec = clip["vecs"][idx]
    sims = clip["vecs"] @ qvec
    order = np.argsort(sims)[::-1]
    ranked = [(clip["paths"][int(i)], float(sims[int(i)])) for i in order[: limit + 1] if int(i) != idx][:limit]
    ranked_paths = [p for p, _ in ranked]
    sim_by_path = dict(ranked)

    conn = get_db()
    placeholders = ",".join("?" * len(ranked_paths))
    rows = conn.execute(
        f"""SELECT rel_path, folder, filename, width, height, artist, title, description, medium, era, keywords, thumb_name
            FROM images WHERE rel_path IN ({placeholders})""",
        ranked_paths,
    ).fetchall()
    conn.close()
    by_path = {r["rel_path"]: dict(r) for r in rows}
    items = []
    for rp in ranked_paths:
        it = by_path.get(rp)
        if it:
            it["sim"] = round(sim_by_path[rp], 3)
            items.append(it)
    return JSONResponse({"total": len(items), "source": rel_path, "items": items})

async def api_reveal(request: Request):
    rel_path = request.query_params.get("rel_path", "")
    p = (ROOT / rel_path).resolve()
    if not str(p).startswith(str(ROOT)):
        raise HTTPException(404, "Invalid path")
    target = p if os.path.lexists(p) else (p.parent if os.path.lexists(p.parent) else None)
    if target is None:
        raise HTTPException(404, f"Not found on disk: {rel_path}")
    if sys.platform == "darwin":
        if target == p:
            subprocess.run(["open", "-R", str(p)], check=False)
        else:
            subprocess.run(["open", str(target)], check=False)
        subprocess.Popen(["open", "-a", "Finder"])
    return JSONResponse({"ok": True, "revealed": str(target.relative_to(ROOT)), "fallback_parent": target != p})

def _render_clipboard_png_bytes(rel_path: str, thumb_name: str) -> tuple[bytes, bool]:
    """Render full-res image (or cached thumb fallback) as EXIF-transposed <=2048px PNG bytes."""
    import io
    p = (ROOT / rel_path).resolve()
    src = None
    used_thumb = False

    if rel_path and str(p).startswith(str(ROOT)) and os.path.lexists(p):
        try:
            st = p.lstat()
            if st.st_size > 0 and st.st_blocks == 0 and cfg.hydrate_bin.exists():
                subprocess.run([str(cfg.hydrate_bin), "--timeout", "15", str(p)], capture_output=True)
            with Image.open(p) as _chk:
                _chk.load()
            src = p
        except Exception:
            src = None

    if src is None and thumb_name:
        tp = (THUMBS_DIR / thumb_name).resolve()
        if tp.is_file() and tp.parent == THUMBS_DIR.resolve():
            src = tp
            used_thumb = True

    if src is None:
        raise HTTPException(404, "Image not available locally or in thumbnail cache")

    buf = io.BytesIO()
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        rgb = to_display_rgb(im)
        rgb.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        rgb.save(buf, "PNG")
    return buf.getvalue(), used_thumb

async def api_image_png(request: Request):
    """Stream EXIF-transposed PNG bytes directly to the client browser (for ClipboardItem / Web Share)."""
    rel_path = request.query_params.get("rel_path", "")
    thumb_name = request.query_params.get("thumb_name", "")
    png_bytes, used_thumb = _render_clipboard_png_bytes(rel_path, thumb_name)
    fname = (Path(rel_path).stem if rel_path else "image") + ".png"
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Used-Thumb": "1" if used_thumb else "0",
            "Content-Disposition": f'inline; filename="{fname}"',
            "Cache-Control": "no-store",
        },
    )

async def api_copy_image(request: Request):
    """Copy full-res image (or cached thumb fallback) to the macOS clipboard as PNG for ⌘V pasting."""
    body = await request.json()
    rel_path = body.get("rel_path", "")
    thumb_name = body.get("thumb_name", "")
    png_bytes, used_thumb = _render_clipboard_png_bytes(rel_path, thumb_name)

    tmp_png = Path("/tmp/pictures_gallery_clipboard.png")
    tmp_png.write_bytes(png_bytes)

    if sys.platform == "darwin":
        subprocess.run(
            ["osascript", "-e", f'set the clipboard to (read (POSIX file "{tmp_png}") as «class PNGf»)'],
            check=True,
            capture_output=True,
        )
    else:
        raise HTTPException(501, "System image clipboard copy is currently implemented for macOS")
    return JSONResponse({"ok": True, "used_thumb": used_thumb})

async def api_inbox(request: Request):
    """Return a batch of _Inbox images with top-3 CLIP suggested folders & nearest visual neighbors."""
    import torch
    limit = max(1, min(40, int(request.query_params.get("limit", "12"))))
    offset = max(0, int(request.query_params.get("offset", "0")))
    try:
        seed = max(0, int(request.query_params.get("seed", "0") or 0))
    except ValueError:
        seed = 0

    if not INBOX_DIR.exists():
        return JSONResponse({"total": 0, "items": [], "all_folders": []})

    all_files = []
    non_image_counts: collections.Counter[str] = collections.Counter()
    inbox_exts = IMAGE_EXTS | {".jpeg", ".jpe", ".tiff"}
    for dp, dns, fns in os.walk(INBOX_DIR):
        dns[:] = sorted(d for d in dns if not d.startswith(".") and d not in ("_Trash", "_Duplicates", "_Broken"))
        for fn in sorted(fns):
            if fn.startswith("."):
                continue
            fp = Path(dp) / fn
            ext = fp.suffix.lower()
            if ext in inbox_exts:
                all_files.append(fp)
            else:
                non_image_counts[ext or "(no ext)"] += 1

    if seed:
        all_files.sort(key=lambda fp: hashlib.blake2b(f"{seed}:{fp.relative_to(ROOT)}".encode("utf-8"), digest_size=8).digest())

    total = len(all_files)
    batch = all_files[offset : offset + limit]

    # Auto-hydrate any cloud-only files in this small batch
    cloud = [str(f) for f in batch if f.lstat().st_size > 0 and f.lstat().st_blocks == 0]
    if cloud:
        hydrate = Path.home() / ".venvs" / "pictures-tools" / "bin" / "gdrive-hydrate"
        if hydrate.exists():
            subprocess.run([str(hydrate), "--timeout", "30"], input="\n".join(cloud) + "\n", capture_output=True, text=True)

    clip = get_clip()
    conn = get_db()
    thumb_lookup = dict(conn.execute("SELECT rel_path, thumb_name FROM images").fetchall())
    conn.close()
    folder_tree = get_folder_tree()

    folder_to_indices: dict[str, list[int]] = collections.defaultdict(list)
    for idx, f_name in enumerate(clip["folders"]):
        folder_to_indices[f_name].append(idx)

    items = []
    for fp in batch:
        rel = str(fp.relative_to(ROOT))
        try:
            with Image.open(fp) as im:
                im = ImageOps.exif_transpose(im)
                w, h = im.size
                t = clip["preprocess"](im.convert("RGB")).unsqueeze(0).to(clip["device"])
            with torch.no_grad():
                feat = clip["model"].encode_image(t)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                vec = feat.cpu().numpy()[0].astype(np.float32)
        except Exception as e:
            items.append({"rel_path": rel, "filename": fp.name, "error": str(e), "suggestions": []})
            continue

        c_sims = clip["cent_vecs"] @ vec
        i_sims = clip["vecs"] @ vec
        top_k_idx = np.argsort(i_sims)[-15:][::-1]
        knn_scores = collections.defaultdict(float)
        for idx in top_k_idx:
            knn_scores[clip["folders"][idx]] += max(0.0, float(i_sims[idx])) / 15.0

        combined = []
        score_by_folder = {}
        for f_name, cs in zip(clip["cent_folders"], c_sims):
            if f_name.endswith("/_Misc") or f_name.startswith("_Inbox"):
                continue
            score = 0.6 * float(cs) + 0.4 * knn_scores.get(f_name, 0.0)
            score_by_folder[f_name] = score
            combined.append({"folder": f_name, "score": round(score, 3), "via": ""})
        combined.sort(key=lambda x: -x["score"])
        top_sugs = combined[:4]

        # If the #1 global visual match lives in a valid folder not in top 4, promote it into slot 4
        if len(top_k_idx) > 0:
            best_idx = int(top_k_idx[0])
            best_folder = clip["folders"][best_idx]
            if (
                best_folder
                and not best_folder.endswith("/_Misc")
                and not best_folder.startswith("_Inbox")
                and all(s["folder"] != best_folder for s in top_sugs)
            ):
                promoted = {
                    "folder": best_folder,
                    "score": round(score_by_folder.get(best_folder, float(i_sims[best_idx])), 3),
                    "via": "closest match",
                }
                if len(top_sugs) >= 4:
                    top_sugs[3] = promoted
                else:
                    top_sugs.append(promoted)

        # Attach top 2 closest visual examples FROM EACH SUGGESTED FOLDER so suggestions & visuals always align
        for s in top_sugs:
            f_idxs = folder_to_indices.get(s["folder"], [])
            if f_idxs:
                f_arr = np.array(f_idxs, dtype=np.int64)
                f_sims = i_sims[f_arr]
                order = np.argsort(f_sims)[-2:][::-1]
                examples = []
                for o in order:
                    gi = int(f_arr[o])
                    np_rel = clip["paths"][gi]
                    examples.append({
                        "rel_path": np_rel,
                        "thumb_name": thumb_lookup.get(np_rel, ""),
                        "sim": round(float(f_sims[o]), 3),
                    })
                s["examples"] = examples
                s["best_sim"] = examples[0]["sim"] if examples else 0.0
            else:
                s["examples"] = []
                s["best_sim"] = 0.0

        items.append({
            "rel_path": rel,
            "filename": fp.name,
            "width": w,
            "height": h,
            "suggestions": top_sugs,
        })

    return JSONResponse({
        "total": total,
        "items": items,
        "folder_tree": folder_tree,
        "non_image_total": sum(non_image_counts.values()),
        "non_image_counts": [[k, v] for k, v in non_image_counts.most_common(12)],
    })

def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def _conform_before_move(src: Path) -> Path:
    """Conform extension & convert non-XMP .bmp -> lossless .png BEFORE moving into mainline."""
    ext = src.suffix.lower()
    if ext == ".bmp":
        dst_png = src.with_suffix(".png")
        if dst_png.exists():
            dst_png = src.with_name(f"{src.stem}_frombmp.png")
        with Image.open(src) as im:
            im.save(dst_png, "PNG")
        with Image.open(dst_png) as im:
            st = ImageStat.Stat(im.convert("RGB"))
            if max(st.stddev) > 0.5:
                src.unlink()
                return dst_png
            dst_png.unlink(missing_ok=True)
    target_ext = CANONICAL_EXT.get(ext, ext)
    if src.suffix != target_ext:
        dst_ext = src.with_suffix(target_ext)
        if not dst_ext.exists() or src.name.lower() == dst_ext.name.lower():
            if src.name.lower() == dst_ext.name.lower():
                tmp = src.with_name(f".__tmp_{os.getpid()}_{src.name}")
                os.rename(src, tmp)
                os.rename(tmp, dst_ext)
            else:
                os.rename(src, dst_ext)
            return dst_ext
    return src

SKIP_LEAF_TAGS = {
    "_misc", "misc", "_trash", "_duplicates", "to sort", "_inbox", "_tools",
    "_panels",
    "art", "world", "media", "personal", "archives",
    "animation", "comics", "graphic design", "humor", "scitech", "taxa",
}

def _sync_folder_xmp(p: Path):
    """Stamp XMP:HierarchicalSubject from folder path and merge leaf folder name into XMP:Subject/IPTC:Keywords."""
    rel_parts = list(p.parent.relative_to(ROOT).parts)
    if not rel_parts or rel_parts[0] in ("_Inbox", "_Tools"):
        return
    hier = "|".join(rel_parts)
    leaf = rel_parts[-1].strip().lower()
    cmd = ["exiftool", "-overwrite_original", "-q", f"-XMP:HierarchicalSubject={hier}"]
    if leaf and leaf not in SKIP_LEAF_TAGS:
        # Remove-then-add prevents duplicate keyword entries
        cmd.extend([
            f"-XMP:Subject-={leaf}", f"-XMP:Subject+={leaf}",
            f"-IPTC:Keywords-={leaf}", f"-IPTC:Keywords+={leaf}",
        ])
    cmd.append(str(p))
    try:
        subprocess.run(cmd, capture_output=True, text=True)
    except Exception:
        pass

def _index_single_file(p: Path, old_rel: str | None = None):
    """Generate WebP thumb and upsert into index.sqlite immediately after move."""
    rel = str(p.relative_to(ROOT))
    folder = str(p.parent.relative_to(ROOT))
    top_bucket = p.relative_to(ROOT).parts[0]
    thumb_name = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16] + ".webp"
    thumb_path = THUMBS_DIR / thumb_name
    w = h = None
    try:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            if not thumb_path.exists():
                rgb = im.convert("RGB")
                if w > 480:
                    rgb = rgb.resize((480, max(1, int(h * (480 / w)))), Image.Resampling.LANCZOS)
                rgb.save(thumb_path, "WEBP", quality=80)
    except Exception:
        pass

    st = p.lstat()
    # Read existing XMP if present
    ex = {}
    try:
        proc = subprocess.run(
            ["exiftool", "-json", "-q", "-q", "-XMP:Creator", "-XMP:Title", "-XMP:Description", "-XMP:Subject", "-IPTC:Keywords", str(p)],
            capture_output=True, text=True,
        )
        if proc.stdout.strip():
            ex = json.loads(proc.stdout)[0]
    except Exception:
        pass

    kws = []
    for kf in ("Subject", "Keywords"):
        v = ex.get(kf)
        if isinstance(v, list): kws.extend(str(x) for x in v)
        elif isinstance(v, str) and v.strip(): kws.append(v)
    kw_str = ", ".join(dict.fromkeys(k.strip().lower() for k in kws if k and str(k).strip()))

    conn = get_db()
    if old_rel:
        conn.execute("DELETE FROM images WHERE rel_path = ?", (old_rel,))
    conn.execute("""
        INSERT INTO images (rel_path, folder, top_bucket, filename, ext, size_bytes, mtime,
                            width, height, artist, title, description, medium, era, keywords, thumb_name)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(rel_path) DO UPDATE SET
            folder=excluded.folder, top_bucket=excluded.top_bucket, filename=excluded.filename,
            ext=excluded.ext, size_bytes=excluded.size_bytes, mtime=excluded.mtime,
            width=excluded.width, height=excluded.height, artist=excluded.artist,
            title=excluded.title, description=excluded.description, keywords=excluded.keywords,
            thumb_name=excluded.thumb_name
    """, (rel, folder, top_bucket, p.name, p.suffix.lower(), st.st_size, st.st_mtime,
          w, h, str(ex.get("Creator") or ""), str(ex.get("Title") or ""),
          str(ex.get("Description") or ""), "", "", kw_str, thumb_name))
    conn.commit()
    conn.close()
    return bool(ex.get("Description") or kw_str)

async def api_inbox_move(request: Request):
    body = await request.json()
    rel_path = body.get("rel_path", "")
    dest_folder = body.get("dest_folder", "")
    if not rel_path or not dest_folder:
        raise HTTPException(400, "rel_path and dest_folder required")

    src = (ROOT / rel_path).resolve()
    dst_dir = (ROOT / dest_folder).resolve()
    if not str(src).startswith(str(INBOX_DIR.resolve())) or not src.is_file():
        raise HTTPException(400, "Source must be an existing file inside _Inbox")
    if not str(dst_dir).startswith(str(ROOT)):
        raise HTTPException(400, "Invalid destination folder")

    # 1. Trash shortcut (no conform/index)
    if dest_folder == "_Inbox/_Trash":
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        shutil.move(str(src), str(dst))
        with INBOX_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(), "action": "trash", "src": rel_path, "dst": str(dst.relative_to(ROOT))}) + "\n")
        return JSONResponse({"ok": True, "dst": str(dst.relative_to(ROOT)), "status": "trashed"})

    # 2. Conform BEFORE moving (canonical ext + BMP -> PNG)
    src = _conform_before_move(src)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # 3. Exact SHA-256 duplicate check against local files in destination
    src_hash = _sha256(src)
    for ef in dst_dir.iterdir():
        if ef.is_file() and not ef.name.startswith(".") and ef.lstat().st_blocks > 0:
            if ef.lstat().st_size == src.lstat().st_size and _sha256(ef) == src_hash:
                dup_dir = INBOX_DIR / "_Duplicates"
                dup_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dup_dir / src.name))
                with INBOX_LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"ts": datetime.now().isoformat(), "action": "dup_skipped", "src": rel_path, "dup_of": str(ef.relative_to(ROOT))}) + "\n")
                return JSONResponse({"ok": True, "dst": f"_Inbox/_Duplicates/{src.name}", "status": f"duplicate of {ef.name}"})

    # 4. Move into destination (collision-safe)
    dst = dst_dir / src.name
    if dst.exists():
        n = 2
        while (dst_dir / f"{src.stem}-{n}{src.suffix}").exists():
            n += 1
        dst = dst_dir / f"{src.stem}-{n}{src.suffix}"

    shutil.move(str(src), str(dst))
    dst_rel = str(dst.relative_to(ROOT))

    # 5. Stamp folder hierarchy + leaf tag into XMP, live-index into SQLite, queue VLM if untagged
    _sync_folder_xmp(dst)
    has_xmp = _index_single_file(dst)
    if not has_xmp:
        with VLM_QUEUE.open("a", encoding="utf-8") as qf:
            qf.write(dst_rel + "\n")

    with INBOX_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now().isoformat(), "action": "filed", "src": rel_path, "dst": dst_rel, "queued_vlm": not has_xmp}) + "\n")
    return JSONResponse({"ok": True, "dst": dst_rel, "status": "filed + indexed" + ("" if has_xmp else " + queued for VLM")})

async def api_relocate(request: Request):
    """Move an item between two library folders and update index.sqlite immediately."""
    body = await request.json()
    rel_path = body.get("rel_path", "")
    dest_folder = body.get("dest_folder", "")
    if not rel_path or not dest_folder:
        raise HTTPException(400, "rel_path and dest_folder required")

    src = (ROOT / rel_path).resolve()
    dst_dir = (ROOT / dest_folder).resolve()
    if not str(src).startswith(str(ROOT)) or not src.is_file():
        raise HTTPException(404, "Source file not found")
    if not str(dst_dir).startswith(str(ROOT)):
        raise HTTPException(400, "Invalid destination folder")

    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.exists():
        n = 2
        while (dst_dir / f"{src.stem}-{n}{src.suffix}").exists():
            n += 1
        dst = dst_dir / f"{src.stem}-{n}{src.suffix}"

    shutil.move(str(src), str(dst))
    dst_rel = str(dst.relative_to(ROOT))
    _sync_folder_xmp(dst)
    _index_single_file(dst, old_rel=rel_path)

    with INBOX_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now().isoformat(), "action": "relocate", "src": rel_path, "dst": dst_rel}) + "\n")
    return JSONResponse({"ok": True, "dst": dst_rel})

async def api_item_tags(request: Request):
    """Add or remove XMP/IPTC keywords on a single image and update index.sqlite immediately."""
    body = await request.json()
    rel_path = (body.get("rel_path") or "").strip()
    add_raw = (body.get("add_tag") or "").strip()
    remove_raw = (body.get("remove_tag") or "").strip()
    if not rel_path or (not add_raw and not remove_raw):
        raise HTTPException(400, "rel_path and add_tag or remove_tag required")

    p = (ROOT / rel_path).resolve()
    if not str(p).startswith(str(ROOT)) or not p.is_file():
        raise HTTPException(404, "Image not found")

    conn = get_db()
    row = conn.execute("SELECT keywords FROM images WHERE rel_path = ?", (rel_path,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "Image not in index")
    cur_kws = [k.strip().lower() for k in (row[0] or "").split(",") if k.strip()]

    if add_raw:
        for tok in add_raw.split(","):
            t = tok.strip().lower()
            if t and t not in cur_kws:
                cur_kws.append(t)
    if remove_raw:
        rem = remove_raw.strip().lower()
        cur_kws = [k for k in cur_kws if k != rem]

    cmd = ["exiftool", "-q", "-overwrite_original", "-XMP:Subject=", "-IPTC:Keywords="]
    for kw in cur_kws:
        cmd.extend([f"-XMP:Subject+={kw}", f"-IPTC:Keywords+={kw}"])
    cmd.append(str(p))
    subprocess.run(cmd, capture_output=True)

    kw_str = ", ".join(cur_kws)
    conn.execute("UPDATE images SET keywords = ? WHERE rel_path = ?", (kw_str, rel_path))
    conn.commit()
    conn.close()
    return JSONResponse({"ok": True, "keywords": kw_str})

async def api_item_meta(request: Request):
    """Update Title, Artist, and Description in XMP/IPTC and index.sqlite immediately."""
    body = await request.json()
    rel_path = (body.get("rel_path") or "").strip()
    if not rel_path:
        raise HTTPException(400, "rel_path required")
    p = (ROOT / rel_path).resolve()
    if not str(p).startswith(str(ROOT)) or not p.is_file():
        raise HTTPException(404, "Image not found")

    title = str(body.get("title") or "").strip()
    artist = str(body.get("artist") or "").strip()
    desc = str(body.get("description") or "").strip()

    cmd = [
        "exiftool", "-q", "-overwrite_original",
        f"-XMP:Title={title}",
        f"-XMP:Creator={artist}",
        f"-IPTC:By-line={artist}",
        f"-XMP:Description={desc}",
        f"-IPTC:Caption-Abstract={desc}",
        str(p),
    ]
    subprocess.run(cmd, capture_output=True)

    conn = get_db()
    conn.execute(
        "UPDATE images SET title = ?, artist = ?, description = ? WHERE rel_path = ?",
        (title, artist, desc, rel_path),
    )
    conn.commit()
    conn.close()
    return JSONResponse({"ok": True, "title": title, "artist": artist, "description": desc})

async def api_batch_tags(request: Request):
    """Add comma-separated XMP/IPTC tags to multiple images in one batch."""
    body = await request.json()
    paths = [p for p in (body.get("rel_paths") or []) if isinstance(p, str) and p]
    add_raw = (body.get("add_tag") or "").strip()
    if not paths or not add_raw:
        raise HTTPException(400, "rel_paths and add_tag required")
    new_tags = list(dict.fromkeys(t.strip().lower() for t in add_raw.split(",") if t.strip()))
    if not new_tags:
        raise HTTPException(400, "No valid tags provided")

    disk_paths = []
    valid_rels = []
    for rp in paths:
        p = (ROOT / rp).resolve()
        if str(p).startswith(str(ROOT)) and p.is_file():
            disk_paths.append(str(p))
            valid_rels.append(rp)
    if not disk_paths:
        raise HTTPException(404, "No valid local files found")

    cmd = ["exiftool", "-q", "-overwrite_original"]
    for t in new_tags:
        cmd.extend([f"-XMP:Subject-={t}", f"-XMP:Subject+={t}", f"-IPTC:Keywords-={t}", f"-IPTC:Keywords+={t}"])
    cmd.extend(disk_paths)
    subprocess.run(cmd, capture_output=True)

    conn = get_db()
    updated = 0
    for rp in valid_rels:
        row = conn.execute("SELECT keywords FROM images WHERE rel_path = ?", (rp,)).fetchone()
        if not row:
            continue
        cur = [k.strip().lower() for k in (row[0] or "").split(",") if k.strip()]
        for t in new_tags:
            if t not in cur:
                cur.append(t)
        conn.execute("UPDATE images SET keywords = ? WHERE rel_path = ?", (", ".join(cur), rp))
        updated += 1
    conn.commit()
    conn.close()
    return JSONResponse({"ok": True, "updated": updated, "tags": new_tags})

async def api_batch_relocate(request: Request):
    """Move multiple images to a destination folder and update XMP + SQLite + perceptual."""
    body = await request.json()
    paths = [p for p in (body.get("rel_paths") or []) if isinstance(p, str) and p]
    dest_folder = (body.get("dest_folder") or "").strip()
    if not paths or not dest_folder:
        raise HTTPException(400, "rel_paths and dest_folder required")
    dst_dir = (ROOT / dest_folder).resolve()
    if not str(dst_dir).startswith(str(ROOT)):
        raise HTTPException(400, "Invalid destination folder")
    dst_dir.mkdir(parents=True, exist_ok=True)

    moved = []
    conn = get_db()
    has_perc = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='perceptual'").fetchone() is not None
    with INBOX_LOG.open("a", encoding="utf-8") as lf:
        for rp in paths:
            src = (ROOT / rp).resolve()
            if not str(src).startswith(str(ROOT)) or not src.is_file():
                continue
            dst = dst_dir / src.name
            if dst.resolve() == src.resolve():
                continue
            if dst.exists():
                n = 2
                while (dst_dir / f"{src.stem}-{n}{src.suffix}").exists():
                    n += 1
                dst = dst_dir / f"{src.stem}-{n}{src.suffix}"
            shutil.move(str(src), str(dst))
            dst_rel = str(dst.relative_to(ROOT))
            _sync_folder_xmp(dst)
            _index_single_file(dst, old_rel=rp)
            if has_perc:
                conn.execute("UPDATE perceptual SET rel_path = ? WHERE rel_path = ?", (dst_rel, rp))
            lf.write(json.dumps({"ts": datetime.now().isoformat(), "action": "batch_relocate", "src": rp, "dst": dst_rel}) + "\n")
            moved.append({"src": rp, "dst": dst_rel})
    conn.commit()
    conn.close()
    return JSONResponse({"ok": True, "moved": len(moved), "items": moved})

async def api_item_rename(request: Request):
    """Manually rename an image file (preserving extension) and update SQLite + perceptual tables."""
    body = await request.json()
    rel_path = (body.get("rel_path") or "").strip()
    new_stem = (body.get("new_stem") or "").strip()
    if not rel_path or not new_stem:
        raise HTTPException(400, "rel_path and new_stem required")

    # Sanitize path separators
    new_stem = re.sub(r"[/\\:\x00]+", "-", new_stem).strip(" .")
    if not new_stem:
        raise HTTPException(400, "Invalid filename")

    src = (ROOT / rel_path).resolve()
    if not str(src).startswith(str(ROOT)) or not src.is_file():
        raise HTTPException(404, "Image not found")

    ext = src.suffix.lower()
    # Strip extension if user typed it
    if new_stem.lower().endswith(ext):
        new_stem = new_stem[: -len(ext)].strip(" .")
    dst = src.with_name(f"{new_stem}{ext}")
    if dst == src:
        return JSONResponse({"ok": True, "rel_path": rel_path, "filename": src.name})
    if dst.exists() and dst.resolve() != src.resolve():
        n = 2
        while src.with_name(f"{new_stem}-{n}{ext}").exists():
            n += 1
        dst = src.with_name(f"{new_stem}-{n}{ext}")

    # Handle case-only rename on case-insensitive APFS
    if dst.name.lower() == src.name.lower():
        tmp = src.with_name(f".{src.name}.tmp_case")
        os.rename(src, tmp)
        os.rename(tmp, dst)
    else:
        os.rename(src, dst)

    new_rel = str(dst.relative_to(ROOT))
    _index_single_file(dst, old_rel=rel_path)
    conn = get_db()
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='perceptual'").fetchone():
        conn.execute("UPDATE perceptual SET rel_path = ? WHERE rel_path = ?", (new_rel, rel_path))
        conn.commit()
    conn.close()
    return JSONResponse({"ok": True, "rel_path": new_rel, "filename": dst.name})

async def api_item_retag(request: Request):
    """Run local Apple Silicon MLX VLM tagger on a single image in a short-lived subprocess."""
    body = await request.json()
    rel_path = (body.get("rel_path") or "").strip()
    hint = (body.get("hint") or "").strip()
    if not rel_path:
        raise HTTPException(400, "rel_path required")
    p = (ROOT / rel_path).resolve()
    if not str(p).startswith(str(ROOT)) or not p.is_file():
        raise HTTPException(404, "Image not found")

    cmd = [sys.executable, str(TOOLS_DIR / "retag_single.py"), rel_path]
    if hint:
        cmd.extend(["--hint", hint])
    import asyncio
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(ROOT),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    out_lines = [ln for ln in stdout.decode("utf-8", errors="replace").splitlines() if ln.strip().startswith("{")]
    if proc.returncode != 0 or not out_lines:
        err = (stderr.decode("utf-8", errors="replace") or stdout.decode("utf-8", errors="replace"))[-300:]
        raise HTTPException(500, f"VLM re-tag failed: {err}")
    return JSONResponse(json.loads(out_lines[-1]))

async def api_item_upscale(request: Request):
    """Run local Apple Silicon MPS tiled AI upscaler (spandrel) on a single image."""
    body = await request.json()
    rel_path = (body.get("rel_path") or "").strip()
    model = (body.get("model") or "art").strip().lower()
    scale = int(body.get("scale") or 2)
    if not rel_path:
        raise HTTPException(400, "rel_path required")
    if model not in ("art", "anime"):
        raise HTTPException(400, "model must be 'art' or 'anime'")
    if scale not in (2, 4):
        raise HTTPException(400, "scale must be 2 or 4")
    p = (ROOT / rel_path).resolve()
    if not str(p).startswith(str(ROOT)) or not p.is_file():
        raise HTTPException(404, "Image not found")

    cmd = [sys.executable, str(TOOLS_DIR / "upscale_image.py"), rel_path, "--model", model, "--scale", str(scale)]
    import asyncio
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(ROOT),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    out_lines = [ln for ln in stdout.decode("utf-8", errors="replace").splitlines() if ln.strip().startswith("{")]
    if proc.returncode != 0 or not out_lines:
        if out_lines:
            try:
                err_obj = json.loads(out_lines[-1])
                raise HTTPException(400, err_obj.get("error") or "Upscale failed")
            except json.JSONDecodeError:
                pass
        err = (stderr.decode("utf-8", errors="replace") or stdout.decode("utf-8", errors="replace"))[-300:]
        raise HTTPException(500, f"Upscale failed: {err}")
    return JSONResponse(json.loads(out_lines[-1]))

def _ensure_dup_ignored_table(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS dup_ignored (
            path_a TEXT NOT NULL,
            path_b TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (path_a, path_b)
        )
    """)

async def api_duplicates(request: Request):
    """Serve visual duplicate clusters from duplicates.json (live-filtered against index.sqlite and dup_ignored)."""
    limit = max(1, min(50, int(request.query_params.get("limit", "20"))))
    offset = max(0, int(request.query_params.get("offset", "0")))
    try:
        seed = max(0, int(request.query_params.get("seed", "0") or 0))
    except ValueError:
        seed = 0
    if not DUP_PATH.exists():
        return JSONResponse({"total": 0, "clusters": [], "generated_at": "", "ignored_pairs": 0})

    data = json.loads(DUP_PATH.read_text(encoding="utf-8"))
    conn = get_db()
    _ensure_dup_ignored_table(conn)
    live_paths = {r[0] for r in conn.execute("SELECT rel_path FROM images").fetchall()}
    ignored_pairs = {(r[0], r[1]) for r in conn.execute("SELECT path_a, path_b FROM dup_ignored").fetchall()}
    conn.close()
    active = []
    for c in data.get("near_clusters", []):
        existing = [it for it in c.get("items", []) if it["rel_path"] in live_paths]
        if len(existing) >= 2:
            # Skip cluster if every unordered pair among its live items is marked Not Duplicates
            all_ignored = True
            for i in range(len(existing)):
                for j in range(i + 1, len(existing)):
                    pa, pb = existing[i]["rel_path"], existing[j]["rel_path"]
                    k = (pa, pb) if pa < pb else (pb, pa)
                    if k not in ignored_pairs:
                        all_ignored = False
                        break
                if not all_ignored:
                    break
            if all_ignored:
                continue
            active.append({
                "clip_sim": c.get("clip_sim", 0),
                "phash_dist": c.get("phash_dist", 0),
                "items": existing,
            })
    if seed:
        active.sort(key=lambda c: hashlib.blake2b(f"{seed}:{c['items'][0]['rel_path']}".encode("utf-8"), digest_size=8).digest())
    return JSONResponse({
        "total": len(active),
        "clusters": active[offset : offset + limit],
        "generated_at": data.get("generated_at", ""),
        "ignored_pairs": len(ignored_pairs),
    })

async def api_duplicates_ignore(request: Request):
    """Persist all unordered pairs in a cluster into dup_ignored so they don't resurface."""
    body = await request.json()
    paths = [p for p in (body.get("paths") or []) if isinstance(p, str) and p]
    if len(paths) < 2:
        raise HTTPException(400, "at least 2 paths required")
    now = datetime.now().isoformat()
    conn = get_db()
    _ensure_dup_ignored_table(conn)
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            pa, pb = (paths[i], paths[j]) if paths[i] < paths[j] else (paths[j], paths[i])
            conn.execute(
                "INSERT OR REPLACE INTO dup_ignored (path_a, path_b, created_at) VALUES (?, ?, ?)",
                (pa, pb, now),
            )
    conn.commit()
    total_ignored = conn.execute("SELECT COUNT(*) FROM dup_ignored").fetchone()[0]
    conn.close()
    return JSONResponse({"ok": True, "ignored_pairs": total_ignored})

async def api_duplicates_ignore_reset(request: Request):
    """Clear all ignored non-duplicate pairs so they can be reviewed again."""
    conn = get_db()
    _ensure_dup_ignored_table(conn)
    conn.execute("DELETE FROM dup_ignored")
    conn.commit()
    conn.close()
    return JSONResponse({"ok": True, "ignored_pairs": 0})

async def api_duplicates_resolve(request: Request):
    """Move selected redundant duplicate files to _Inbox/_Duplicates/ and prune from index.sqlite."""
    body = await request.json()
    keep = body.get("keep", "")
    remove_list = body.get("remove", [])
    if not remove_list:
        raise HTTPException(400, "remove list required")

    dup_dir = INBOX_DIR / "_Duplicates"
    dup_dir.mkdir(parents=True, exist_ok=True)
    moved = []
    conn = get_db()
    with DUP_LOG.open("a", encoding="utf-8") as lf:
        for rel in remove_list:
            src = (ROOT / rel).resolve()
            if not str(src).startswith(str(ROOT)) or not os.path.lexists(src):
                continue
            dst = dup_dir / src.name
            if dst.exists():
                n = 2
                while (dup_dir / f"{src.stem}-{n}{src.suffix}").exists():
                    n += 1
                dst = dup_dir / f"{src.stem}-{n}{src.suffix}"
            shutil.move(str(src), str(dst))
            conn.execute("DELETE FROM images WHERE rel_path = ?", (rel,))
            dst_rel = str(dst.relative_to(ROOT))
            lf.write(json.dumps({
                "ts": datetime.now().isoformat(),
                "tier": "visual_near_dup",
                "kept": keep,
                "moved_src": rel,
                "moved_dst": dst_rel,
            }) + "\n")
            moved.append(rel)
    conn.commit()
    conn.close()
    return JSONResponse({"ok": True, "moved": moved})

# --- 2AFC Guided Exploration in CLIP Space ---
_EXPLORE_SESSIONS: dict[str, dict] = {}

def _norm_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else v.astype(np.float32)

def _explore_fetch_meta(paths: list[str]) -> dict[str, dict]:
    if not paths:
        return {}
    conn = get_db()
    ph = ",".join("?" for _ in paths)
    rows = conn.execute(
        f"""SELECT rel_path, folder, filename, width, height, artist, title, description, medium, era, keywords, thumb_name
            FROM images WHERE rel_path IN ({ph})""",
        paths,
    ).fetchall()
    conn.close()
    return {r["rel_path"]: dict(r) for r in rows}

def _explore_build_pool(scope: dict) -> tuple[np.ndarray, list[str]]:
    emb = get_embeddings()
    p2i = emb["path_to_idx"]
    q = (scope.get("q") or "").strip()
    mode = scope.get("mode") or "fts"
    folder = (scope.get("folder") or "").strip()
    include_subs = bool(scope.get("subfolders"))
    tag = (scope.get("tag") or "").strip()
    similar_to = (scope.get("similar_to") or "").strip()
    min_sim = float(scope.get("min_sim") or 0.0)

    if similar_to:
        s_idx = p2i.get(similar_to)
        if s_idx is None:
            return np.array([], dtype=np.int32), []
        sims = emb["vecs"] @ emb["vecs"][s_idx]
        sims[s_idx] = -2.0
        top_idx = np.argsort(-sims)[:500]
        if min_sim > 0.0:
            top_idx = top_idx[sims[top_idx] >= min_sim]
        cand_paths = [emb["paths"][int(i)] for i in top_idx]
        meta_map = _explore_fetch_meta(cand_paths)
        fts_allowed = None
        if q and mode != "visual":
            tokens = [t.replace('"', "") for t in q.split() if t.strip()]
            if tokens:
                conn = get_db()
                fts_q = " AND ".join(f'"{t}"*' for t in tokens)
                fts_allowed = {r["rel_path"] for r in conn.execute("SELECT rel_path FROM images WHERE rowid IN (SELECT rowid FROM images_fts WHERE images_fts MATCH ?)", (fts_q,)).fetchall()}
                conn.close()
        matched = []
        for rp in cand_paths:
            if fts_allowed is not None and rp not in fts_allowed:
                continue
            m = meta_map.get(rp)
            if not m:
                continue
            if folder:
                if include_subs:
                    if not (m["folder"] == folder or m["folder"].startswith(folder + "/")):
                        continue
                elif m["folder"] != folder:
                    continue
            if tag and tag.lower() not in (m["keywords"] or "").lower():
                continue
            if rp in p2i:
                matched.append(rp)
        idxs = np.array([p2i[rp] for rp in matched], dtype=np.int32)
        return idxs, matched

    if mode == "visual" and q:
        import torch
        clip = get_clip()
        tokens = clip["tokenizer"]([q]).to(clip["device"])
        with torch.no_grad():
            tf = clip["model"].encode_text(tokens)
            tf = tf / tf.norm(dim=-1, keepdim=True)
        qvec = tf.cpu().numpy()[0].astype(np.float32)
        sims = emb["vecs"] @ qvec
        top_idx = np.argsort(-sims)[:600]
        cand_paths = [emb["paths"][i] for i in top_idx]
        meta_map = _explore_fetch_meta(cand_paths)
        matched = []
        for rp in cand_paths:
            m = meta_map.get(rp)
            if not m:
                continue
            if folder:
                if include_subs:
                    if not (m["folder"] == folder or m["folder"].startswith(folder + "/")):
                        continue
                elif m["folder"] != folder:
                    continue
            if tag and tag.lower() not in (m["keywords"] or "").lower():
                continue
            if rp in p2i:
                matched.append(rp)
        idxs = np.array([p2i[rp] for rp in matched], dtype=np.int32)
        return idxs, matched

    where, params = [], []
    if q:
        tokens = [t.replace('"', "") for t in q.split() if t.strip()]
        if tokens:
            fts_q = " AND ".join(f'"{t}"*' for t in tokens)
            where.append("rowid IN (SELECT rowid FROM images_fts WHERE images_fts MATCH ?)")
            params.append(fts_q)
    if folder:
        if include_subs:
            where.append("(folder = ? OR folder LIKE ?)")
            params.extend([folder, folder + "/%"])
        else:
            where.append("folder = ?")
            params.append(folder)
    if tag:
        where.append("LOWER(keywords) LIKE ?")
        params.append(f"%{tag.lower()}%")

    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    conn = get_db()
    rows = conn.execute(f"SELECT rel_path FROM images {where_sql}", params).fetchall()
    conn.close()
    matched = [r["rel_path"] for r in rows if r["rel_path"] in p2i]
    idxs = np.array([p2i[rp] for rp in matched], dtype=np.int32)
    return idxs, matched

def _explore_pick_pair(sess: dict, mode: str = "init", repel_vecs: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[int, int]:
    rng = sess["rng"]
    vecs = sess["pool_vecs"]
    n = len(vecs)
    unvisited = [i for i in range(n) if i not in sess["visited"]]
    if len(unvisited) < 2:
        sess["visited"].clear()
        unvisited = list(range(n))
    unv_arr = np.array(unvisited, dtype=np.int32)
    unv_vecs = vecs[unv_arr]

    if mode == "init" or sess["u"] is None:
        c1_pos = int(rng.integers(0, len(unv_arr)))
        c1 = int(unv_arr[c1_pos])
        sims = unv_vecs @ vecs[c1]
        sims[c1_pos] = 2.0
        # Pick second from lower-similarity half for a meaningful opening contrast
        order = np.argsort(sims)
        k = max(1, min(len(order) - 1, max(10, len(order) // 2)))
        c2 = int(unv_arr[int(order[int(rng.integers(0, k))])])
        return (c1, c2) if rng.random() < 0.5 else (c2, c1)

    if mode == "neither" and repel_vecs is not None:
        v_l, v_r = repel_vecs
        # Escape local minimum: favor candidates far from both v_l and v_r
        repel_sim = np.maximum(unv_vecs @ v_l, unv_vecs @ v_r)
        order = np.argsort(repel_sim)
        k1 = max(1, min(len(order), max(12, len(order) // 3)))
        p1 = int(order[int(rng.integers(0, k1))])
        c1 = int(unv_arr[p1])
        # Second candidate: far from both repel pair AND c1
        comb = 0.6 * repel_sim + 0.4 * (unv_vecs @ vecs[c1])
        comb[p1] = 2.0
        order2 = np.argsort(comb)
        k2 = max(1, min(len(order2) - 1, max(8, len(order2) // 4)))
        c2 = int(unv_arr[int(order2[int(rng.integers(0, k2))])])
        return (c1, c2) if rng.random() < 0.5 else (c2, c1)

    # Guided exploitation + MMR contrast along u
    u = sess["u"]
    scores = unv_vecs @ u
    order = np.argsort(-scores)
    top_k1 = min(len(order), 12)
    p1 = int(order[int(rng.integers(0, top_k1))])
    c1 = int(unv_arr[p1])

    top_k2 = min(len(order), 60)
    cand_pos = order[:top_k2]
    cand_scores = scores[cand_pos]
    cand_sim_c1 = unv_vecs[cand_pos] @ vecs[c1]
    mmr = cand_scores - 0.55 * cand_sim_c1
    for idx_i, pos in enumerate(cand_pos):
        if pos == p1:
            mmr[idx_i] = -1e9
    best_mmr_order = np.argsort(-mmr)
    pick_k2 = min(max(1, len(best_mmr_order) - 1), 5)
    p2 = int(cand_pos[int(best_mmr_order[int(rng.integers(0, pick_k2))])])
    c2 = int(unv_arr[p2])
    if c2 == c1:
        c2 = int(unv_arr[int(order[1 if order[0] == p1 else 0])])
    return (c1, c2) if rng.random() < 0.5 else (c2, c1)

def _explore_state_payload(sess: dict) -> dict:
    l_idx, r_idx = sess["current_pair"]
    l_path = sess["pool_paths"][l_idx]
    r_path = sess["pool_paths"][r_idx]
    strip_paths = []
    for h in sess["history"][-24:]:
        if h["choice"] == "left":
            strip_paths.append(h["left_path"])
        elif h["choice"] == "right":
            strip_paths.append(h["right_path"])
    meta_map = _explore_fetch_meta(list(dict.fromkeys([l_path, r_path] + strip_paths)))
    strip = []
    for h in sess["history"][-24:]:
        chosen_p = h["left_path"] if h["choice"] == "left" else (h["right_path"] if h["choice"] == "right" else None)
        m = meta_map.get(chosen_p, {}) if chosen_p else {}
        strip.append({
            "step": h["step"],
            "choice": h["choice"],
            "rel_path": chosen_p,
            "thumb_name": m.get("thumb_name"),
            "title": m.get("title") or m.get("filename") or ("Neither" if h["choice"] == "neither" else ""),
            "folder": m.get("folder", ""),
        })
    sim_lr = float(sess["pool_vecs"][l_idx] @ sess["pool_vecs"][r_idx])
    return {
        "session_id": sess["id"],
        "pool_size": len(sess["pool_paths"]),
        "scope": sess["scope"],
        "step": len(sess["history"]),
        "can_undo": len(sess["history"]) > 0,
        "sim_lr": round(sim_lr, 3),
        "left": meta_map.get(l_path, {"rel_path": l_path, "filename": Path(l_path).name, "folder": str(Path(l_path).parent)}),
        "right": meta_map.get(r_path, {"rel_path": r_path, "filename": Path(r_path).name, "folder": str(Path(r_path).parent)}),
        "history": strip,
    }

def _explore_compute_analysis(sess: dict) -> dict:
    hist = sess["history"]
    vecs = sess["pool_vecs"]
    n_left = sum(1 for h in hist if h["choice"] == "left")
    n_right = sum(1 for h in hist if h["choice"] == "right")
    n_neither = sum(1 for h in hist if h["choice"] == "neither")

    chosen_entries = []
    for h in hist:
        if h["choice"] == "left":
            chosen_entries.append((h["step"], h["left_idx"], h["left_path"], "left"))
        elif h["choice"] == "right":
            chosen_entries.append((h["step"], h["right_idx"], h["right_path"], "right"))

    step_sims = []
    path_len = 0.0
    for i in range(1, len(chosen_entries)):
        v0 = vecs[chosen_entries[i - 1][1]]
        v1 = vecs[chosen_entries[i][1]]
        step_sims.append(round(float(v0 @ v1), 4))
        path_len += float(np.linalg.norm(v1 - v0))

    net_disp = float(np.linalg.norm(vecs[chosen_entries[-1][1]] - vecs[chosen_entries[0][1]])) if len(chosen_entries) >= 2 else 0.0
    straightness = round(net_disp / path_len, 4) if path_len > 1e-8 else 1.0
    mean_step_sim = round(float(np.mean(step_sims)), 4) if step_sims else None
    mean_u_sim = round(float(np.mean([float(vecs[e[1]] @ sess["u"]) for e in chosen_entries])), 4) if (chosen_entries and sess["u"] is not None) else None

    # 2D PCA over pool sample + trajectory vectors (+ u)
    rng_pca = np.random.default_rng(42)
    bg_n = min(len(vecs), 320)
    bg_idxs = rng_pca.choice(len(vecs), size=bg_n, replace=False) if len(vecs) > bg_n else np.arange(len(vecs))
    bg_vecs = vecs[bg_idxs]

    traj_vecs = np.array([vecs[e[1]] for e in chosen_entries], dtype=np.float32) if chosen_entries else np.zeros((0, 512), dtype=np.float32)
    extra = [bg_vecs]
    if len(traj_vecs):
        extra.append(traj_vecs)
    if sess["u"] is not None:
        extra.append(sess["u"].reshape(1, -1))
    mat = np.vstack(extra)
    mean = mat.mean(axis=0, keepdims=True)
    centered = mat - mean
    # SVD for top-2 principal components
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    comps = vt[:2]  # (2, 512)
    var = (s_vals ** 2)
    var_sum = float(var.sum()) if len(var) else 1.0
    var_exp = [round(100.0 * float(var[i]) / var_sum, 1) if i < len(var) else 0.0 for i in range(2)]

    bg_2d = ((bg_vecs - mean) @ comps.T).tolist()
    traj_2d_raw = ((traj_vecs - mean) @ comps.T).tolist() if len(traj_vecs) else []
    u_2d = ((sess["u"].reshape(1, -1) - mean) @ comps.T)[0].tolist() if sess["u"] is not None else None

    meta_map = _explore_fetch_meta([e[2] for e in chosen_entries])
    traj_points = []
    for (step_num, _, rp, ch), xy in zip(chosen_entries, traj_2d_raw):
        m = meta_map.get(rp, {})
        traj_points.append({
            "step": step_num,
            "choice": ch,
            "rel_path": rp,
            "title": m.get("title") or m.get("filename") or Path(rp).name,
            "folder": m.get("folder", ""),
            "thumb_name": m.get("thumb_name"),
            "x": round(float(xy[0]), 4),
            "y": round(float(xy[1]), 4),
        })

    return {
        "total_steps": len(hist),
        "chosen_steps": len(chosen_entries),
        "counts": {"left": n_left, "right": n_right, "neither": n_neither},
        "step_sims": step_sims,
        "mean_step_sim": mean_step_sim,
        "path_length": round(path_len, 4),
        "net_displacement": round(net_disp, 4),
        "straightness": straightness,
        "mean_u_sim": mean_u_sim,
        "variance_explained": var_exp,
        "bg_points": [[round(float(x), 4), round(float(y), 4)] for x, y in bg_2d],
        "traj_points": traj_points,
        "u_point": [round(float(u_2d[0]), 4), round(float(u_2d[1]), 4)] if u_2d else None,
    }

async def api_explore_start(request: Request):
    body = await request.json()
    scope = {
        "q": body.get("q", ""),
        "mode": body.get("mode", "fts"),
        "folder": body.get("folder", ""),
        "subfolders": bool(body.get("subfolders", False)),
        "tag": body.get("tag", ""),
        "similar_to": body.get("similar_to", ""),
        "min_sim": float(body.get("min_sim", 0.0) or 0.0),
    }
    idxs, paths = _explore_build_pool(scope)
    if len(paths) < 2:
        raise HTTPException(400, f"Current selection only has {len(paths)} embedded image(s). Widen folder/tag/search filter to explore.")
    emb = get_embeddings()
    pool_vecs = emb["vecs"][idxs]
    sid = hashlib.sha1(f"{datetime.now().isoformat()}-{os.urandom(8).hex()}".encode()).hexdigest()[:12]
    sess = {
        "id": sid,
        "scope": scope,
        "pool_paths": paths,
        "pool_vecs": pool_vecs,
        "u": None,
        "visited": set(),
        "history": [],
        "rng": np.random.default_rng(),
        "current_pair": (0, 1),
    }
    pair = _explore_pick_pair(sess, mode="init")
    sess["current_pair"] = pair
    sess["visited"].update(pair)
    _EXPLORE_SESSIONS[sid] = sess
    if len(_EXPLORE_SESSIONS) > 32:
        oldest = next(iter(_EXPLORE_SESSIONS))
        if oldest != sid:
            _EXPLORE_SESSIONS.pop(oldest, None)
    return JSONResponse(_explore_state_payload(sess))

async def api_explore_step(request: Request):
    body = await request.json()
    sid = body.get("session_id", "")
    choice = body.get("choice", "")
    sess = _EXPLORE_SESSIONS.get(sid)
    if not sess:
        raise HTTPException(404, "Explore session expired; click Restart.")
    if choice not in ("left", "right", "neither"):
        raise HTTPException(400, "choice must be left, right, or neither")

    l_idx, r_idx = sess["current_pair"]
    v_l = sess["pool_vecs"][l_idx]
    v_r = sess["pool_vecs"][r_idx]
    prev_u = sess["u"].copy() if sess["u"] is not None else None

    sess["history"].append({
        "step": len(sess["history"]) + 1,
        "left_idx": l_idx,
        "right_idx": r_idx,
        "left_path": sess["pool_paths"][l_idx],
        "right_path": sess["pool_paths"][r_idx],
        "choice": choice,
        "prev_u": prev_u,
        "sim_lr": round(float(v_l @ v_r), 4),
        "ts": datetime.now().isoformat(),
    })

    if choice in ("left", "right"):
        v_pos, v_neg = (v_l, v_r) if choice == "left" else (v_r, v_l)
        if prev_u is None:
            sess["u"] = _norm_vec(v_pos - 0.35 * v_neg)
        else:
            sess["u"] = _norm_vec(0.65 * prev_u + 0.55 * v_pos - 0.25 * v_neg)
        nxt = _explore_pick_pair(sess, mode="guide")
    else:
        if prev_u is None:
            sess["u"] = _norm_vec(-(v_l + v_r))
        else:
            sess["u"] = _norm_vec(0.35 * prev_u - 0.40 * v_l - 0.40 * v_r)
        nxt = _explore_pick_pair(sess, mode="neither", repel_vecs=(v_l, v_r))

    sess["current_pair"] = nxt
    sess["visited"].update(nxt)
    return JSONResponse(_explore_state_payload(sess))

async def api_explore_undo(request: Request):
    body = await request.json()
    sid = body.get("session_id", "")
    sess = _EXPLORE_SESSIONS.get(sid)
    if not sess:
        raise HTTPException(404, "Explore session expired.")
    if not sess["history"]:
        return JSONResponse(_explore_state_payload(sess))
    cur_l, cur_r = sess["current_pair"]
    sess["visited"].discard(cur_l)
    sess["visited"].discard(cur_r)
    last = sess["history"].pop()
    sess["u"] = last["prev_u"]
    sess["current_pair"] = (last["left_idx"], last["right_idx"])
    return JSONResponse(_explore_state_payload(sess))

async def api_explore_gallery(request: Request):
    body = await request.json()
    sid = body.get("session_id", "")
    limit = max(1, min(200, int(body.get("limit", 80))))
    sess = _EXPLORE_SESSIONS.get(sid)
    if not sess:
        raise HTTPException(404, "Explore session expired.")
    if sess["u"] is None:
        raise HTTPException(400, "Make at least one choice before viewing matches.")
    sims = sess["pool_vecs"] @ sess["u"]
    top_idx = np.argsort(-sims)[:limit]
    ranked_paths = [sess["pool_paths"][int(i)] for i in top_idx]
    meta_map = _explore_fetch_meta(ranked_paths)
    items = []
    for i in top_idx:
        rp = sess["pool_paths"][int(i)]
        m = meta_map.get(rp)
        if m:
            m["sim"] = round(float(sims[int(i)]), 3)
            items.append(m)
    return JSONResponse({"total": len(items), "items": items, "scope": sess["scope"], "steps": len(sess["history"])})

async def api_explore_analyze(request: Request):
    body = await request.json()
    sid = body.get("session_id", "")
    sess = _EXPLORE_SESSIONS.get(sid)
    if not sess:
        raise HTTPException(404, "Explore session expired.")
    return JSONResponse(_explore_compute_analysis(sess))

async def api_explore_save(request: Request):
    body = await request.json()
    sid = body.get("session_id", "")
    sess = _EXPLORE_SESSIONS.get(sid)
    if not sess:
        raise HTTPException(404, "Explore session expired.")
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = TRAJ_DIR / f"traj_{ts}_{sid}.json"
    analysis = _explore_compute_analysis(sess)
    record = {
        "session_id": sid,
        "saved_at": datetime.now().isoformat(),
        "scope": sess["scope"],
        "pool_size": len(sess["pool_paths"]),
        "steps": [
            {k: v for k, v in h.items() if k != "prev_u"}
            for h in sess["history"]
        ],
        "analysis": {k: v for k, v in analysis.items() if k != "bg_points"},
    }
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return JSONResponse({"saved": str(out_path.relative_to(ROOT))})

# --- Background Maintenance Tools Runner ---
TOOLS_DIR = Path(__file__).resolve().parent
_TOOL_LOCK = threading.Lock()
_TOOL_JOB: dict = {
    "running": False,
    "id": "",
    "label": "",
    "started_at": "",
    "finished_at": "",
    "rc": None,
    "lines": collections.deque(maxlen=400),
}

def _tool_log(msg: str):
    with _TOOL_LOCK:
        _TOOL_JOB["lines"].append(msg)

def _run_validate_db() -> int:
    _tool_log("Validating index.sqlite against disk (cloud-safe, skips EDEADLK folders)...")
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT rel_path, folder FROM images").fetchall()
    # Test each distinct folder for Google Drive EDEADLK before trusting lexists()
    bad_folders = set()
    for folder in {f for _, f in rows}:
        fp = ROOT / folder
        try:
            os.listdir(fp)
        except OSError as e:
            if e.errno == 11:  # EDEADLK
                bad_folders.add(folder)
    if bad_folders:
        _tool_log(f"Skipping {len(bad_folders)} folder(s) with Google Drive EDEADLK: {', '.join(sorted(bad_folders)[:5])}")
    pruned = []
    for rp, folder in rows:
        if folder in bad_folders:
            continue
        if not os.path.lexists(ROOT / rp):
            conn.execute("DELETE FROM images WHERE rel_path = ?", (rp,))
            pruned.append(rp)
    conn.commit()
    total = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    conn.close()
    for rp in pruned[:25]:
        _tool_log(f"  Pruned missing: {rp}")
    if len(pruned) > 25:
        _tool_log(f"  ... and {len(pruned) - 25} more")
    _tool_log(f"Validation complete: pruned {len(pruned)} stale row(s); {total:,} images remain in index.")
    return 0

def _run_hydrate_folder(folder: str) -> int:
    if folder in ("", "."):
        _tool_log("[ERROR] Select a specific folder first — refusing to hydrate the entire library at once.")
        return 1
    if not cfg.hydrate_bin.exists():
        _tool_log(f"[ERROR] gdrive-hydrate not found at {cfg.hydrate_bin}")
        return 1
    target = (ROOT / folder).resolve()
    if not target.is_dir():
        _tool_log(f"[ERROR] Folder not found: {folder}")
        return 1
    to_hydrate = []
    for dp, dns, fns in os.walk(target):
        rel_dir = str(Path(dp).relative_to(ROOT))
        if any(rel_dir == ex or rel_dir.startswith(ex + "/") for ex in cfg.exclude_prefixes):
            dns[:] = []
            continue
        dns[:] = [d for d in dns if not d.startswith(".")]
        for fn in fns:
            if fn.startswith("."):
                continue
            p = Path(dp) / fn
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                st = p.lstat()
                if st.st_size > 0 and st.st_blocks == 0:
                    to_hydrate.append(str(p))
            except OSError:
                pass
    if not to_hydrate:
        _tool_log(f"All images under {folder} are already locally hydrated.")
        return 0
    _tool_log(f"Hydrating {len(to_hydrate)} cloud-only image(s) under {folder}...")
    batch_sz = 40
    total_batches = (len(to_hydrate) + batch_sz - 1) // batch_sz
    for i in range(0, len(to_hydrate), batch_sz):
        batch = to_hydrate[i : i + batch_sz]
        r = subprocess.run([str(cfg.hydrate_bin), "--timeout", "45"], input="\n".join(batch) + "\n", capture_output=True, text=True)
        _tool_log(f"  Batch {i // batch_sz + 1}/{total_batches}: {r.stdout.strip()}")
    return 0

def _run_tool_thread(cmds: list[tuple[str, object]]):
    rc = 0
    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["PYTHONUNBUFFERED"] = "1"
    env["PICTURES_ROOT"] = str(ROOT)
    try:
        for step_label, cmd in cmds:
            _tool_log(f"==> {step_label}")
            if callable(cmd):
                rc = cmd()
                if rc != 0:
                    break
                continue
            if cmd is None:
                rc = _run_validate_db()
                if rc != 0:
                    break
                continue
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                _tool_log(line.rstrip("\r\n"))
            rc = proc.wait()
            if rc != 0:
                _tool_log(f"[ERROR] Step exited with code {rc}")
                break
    except Exception as e:
        _tool_log(f"[ERROR] {e}")
        rc = 1
    finally:
        with _TOOL_LOCK:
            _TOOL_JOB["running"] = False
            _TOOL_JOB["rc"] = rc
            _TOOL_JOB["finished_at"] = datetime.now().strftime("%H:%M:%S")

async def api_tools_run(request: Request):
    body = await request.json()
    action = body.get("action", "")
    folder = (body.get("folder") or "").strip() or "."
    force_thumbs = bool(body.get("force_thumbs", False))
    py = sys.executable

    if action == "ingest_inbox":
        label = "Ingest & Preflight _Inbox"
        cmds = [("Ingest & preflight _Inbox (hygiene + tag + rename)", [py, str(TOOLS_DIR / "ingest_pipeline.py"), "_Inbox"])]
    elif action == "index_folder":
        label = f"Index {folder}" + (" (force thumbs)" if force_thumbs else "")
        cmd = [py, str(TOOLS_DIR / "build_index.py"), folder]
        if force_thumbs:
            cmd.append("--force-thumbs")
        cmds = [(label, cmd)]
    elif action == "hydrate_index":
        if folder in ("", "."):
            raise HTTPException(400, "Select a specific folder in the dropdown before running Hydrate & Index.")
        label = f"Hydrate & Index {folder}"
        cmds = [
            (f"1/2 Hydrate cloud-only files in {folder}", lambda f=folder: _run_hydrate_folder(f)),
            (f"2/2 Index {folder}", [py, str(TOOLS_DIR / "build_index.py"), folder]),
        ]
    elif action == "embed":
        label = "Update CLIP Embeddings"
        cmds = [(label, [py, str(TOOLS_DIR / "embed_index.py")])]
    elif action == "perceptual":
        label = "Update Perceptual & Color Index"
        cmds = [(label, [py, str(TOOLS_DIR / "perceptual_index.py")])]
    elif action == "wl_artifacts":
        label = "Generate CLIP Atlas & WL Graph"
        cmds = [
            ("1/2 Render 2D UMAP CLIP Atlases", [py, str(TOOLS_DIR / "clip_atlas.py")]),
            ("2/2 Export Mathematica (.wl) & GraphML Network", [py, str(TOOLS_DIR / "export_centroid_graph.py")]),
        ]
    elif action == "backup_curation":
        label = "Backup Curation Snapshot"
        cmds = [(label, [py, str(TOOLS_DIR / "backup_curation.py")])]
    elif action == "dedup":
        label = "Rescan Duplicates (pHash)"
        cmds = [(label, [py, str(TOOLS_DIR / "dedup_scan.py")])]
    elif action == "validate":
        label = "Validate & Prune Stale DB"
        cmds = [(label, None)]
    elif action == "stamp_xmp":
        scope = "All" if folder in ("", ".") else folder
        label = f"Stamp Folder XMP ({scope})"
        cmd = [py, str(TOOLS_DIR / "stamp_folder_xmp.py"), "--apply"]
        if folder not in ("", "."):
            cmd.extend(["--prefix", folder.rstrip("/") + "/"])
        cmds = [(label, cmd)]
    elif action == "repair_vlm":
        label = "VLM Tag Untagged (Qwen2.5-VL)"
        def _rebuild_fts():
            c = sqlite3.connect(DB_PATH)
            c.execute("INSERT INTO images_fts(images_fts) VALUES('rebuild')")
            c.commit()
            c.close()
            _tool_log("Rebuilt SQLite FTS5 index.")
            return 0
        cmds = [
            ("1/2 Run local MLX VLM tagger on untagged images", [py, str(TOOLS_DIR / "repair_untagged.py")]),
            ("2/2 Rebuild FTS5 search index", _rebuild_fts),
        ]
    elif action == "rename_xmp":
        scope = "All" if folder in ("", ".") else folder
        label = f"Rename Generic from XMP ({scope})"
        cmd = [py, str(TOOLS_DIR / "rename_from_xmp.py"), "--apply"]
        if folder not in ("", "."):
            cmd.extend(["--prefix", folder.rstrip("/") + "/"])
        cmds = [(label, cmd)]
    elif action == "sync_cache":
        host = cfg.sync_host
        label = f"Pull Cache from {host} (rsync)"
        def _run_sync_cache(sync_host=host):
            import socket
            local_full = socket.gethostname().lower()
            local_short = local_full.split(".")[0]
            resolved_host = sync_host.split("@")[-1].lower()
            try:
                g = subprocess.run(["ssh", "-G", sync_host], capture_output=True, text=True, timeout=5)
                for line in g.stdout.splitlines():
                    if line.lower().startswith("hostname "):
                        resolved_host = line.split(None, 1)[1].strip().lower()
                        break
            except Exception:
                pass
            if resolved_host.split(".")[0] in (local_short, local_full) or sync_host.lower() in (local_short, local_full):
                _tool_log(f"Already running on {sync_host} ({local_full}) — nothing to pull.")
                return 0
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cmd = [
                "rsync", "-avh", "--delete",
                "--exclude", "gallery_server.out",
                "--exclude", "gallery_server.err",
                "--exclude", "*.sqlite-wal",
                "--exclude", "*.sqlite-shm",
                "-e", "ssh -o BatchMode=yes -o ConnectTimeout=8",
                f"{sync_host}:~/.cache/pictures-index/",
                f"{CACHE_DIR}/",
            ]
            _tool_log(f"Running: {' '.join(cmd)}")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                _tool_log(line.rstrip("\r\n"))
            rc_sync = proc.wait()
            if rc_sync == 0:
                _EMB_CACHE["mtime"] = 0.0
                _CLIP_STATE["mtime"] = 0.0
                _tool_log("Cache sync complete — in-memory CLIP/index caches invalidated.")
            return rc_sync
        cmds = [(label, _run_sync_cache)]
    elif action == "full_pass":
        label = f"Full Pass ({folder}: Index → Embed → Dedup)"
        idx_cmd = [py, str(TOOLS_DIR / "build_index.py"), folder]
        if force_thumbs:
            idx_cmd.append("--force-thumbs")
        cmds = [
            (f"1/3 Index {folder}", idx_cmd),
            ("2/3 Update CLIP Embeddings", [py, str(TOOLS_DIR / "embed_index.py")]),
            ("3/3 Rescan Duplicates", [py, str(TOOLS_DIR / "dedup_scan.py")]),
        ]
    else:
        raise HTTPException(400, f"Unknown tool action: {action}")

    with _TOOL_LOCK:
        if _TOOL_JOB["running"]:
            raise HTTPException(409, f"Another job is already running: {_TOOL_JOB['label']}")
        jid = hashlib.sha1(f"{datetime.now().isoformat()}-{action}".encode()).hexdigest()[:8]
        _TOOL_JOB.update({
            "running": True,
            "id": jid,
            "label": label,
            "started_at": datetime.now().strftime("%H:%M:%S"),
            "finished_at": "",
            "rc": None,
        })
        _TOOL_JOB["lines"].clear()

    threading.Thread(target=_run_tool_thread, args=(cmds,), daemon=True).start()
    return JSONResponse({"ok": True, "id": jid, "label": label})

_UVICORN_SERVER = None
_RESTART_REQUESTED = False

async def api_tools_restart(request: Request):
    global _RESTART_REQUESTED
    with _TOOL_LOCK:
        if _TOOL_JOB["running"]:
            raise HTTPException(409, f"Cannot restart while job is running: {_TOOL_JOB['label']}")
    _RESTART_REQUESTED = True
    def _trigger_exit():
        import time
        time.sleep(0.15)
        if _UVICORN_SERVER is not None:
            _UVICORN_SERVER.should_exit = True
        else:
            os.execv(sys.executable, [sys.executable, *sys.argv])
    threading.Thread(target=_trigger_exit, daemon=True).start()
    return JSONResponse({"ok": True})

async def api_tools_status(request: Request):
    with _TOOL_LOCK:
        return JSONResponse({
            "running": _TOOL_JOB["running"],
            "id": _TOOL_JOB["id"],
            "label": _TOOL_JOB["label"],
            "started_at": _TOOL_JOB["started_at"],
            "finished_at": _TOOL_JOB["finished_at"],
            "rc": _TOOL_JOB["rc"],
            "log": "\n".join(_TOOL_JOB["lines"]),
        })

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Pictures — Visual Reference</title>
<link rel="icon" type="image/png" href="/favicon.png" />
<style>
  :root { --bg:#111317; --card:#1a1d24; --border:#2a2f3a; --text:#e8ecf1; --muted:#8f99a8; --accent:#6ca8ff; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; background:var(--bg); color:var(--text); }
  header { position:sticky; top:0; z-index:25; background:rgba(17,19,23,.94); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); padding:8px 14px; display:flex; gap:8px; align-items:center; flex-wrap:nowrap; }
  header h1 { margin:0; font-size:14.5px; font-weight:600; letter-spacing:.02em; margin-right:2px; white-space:nowrap; }
  input[type=search], select { background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:7px; padding:6px 10px; font-size:12.5px; outline:none; }
  input[type=search] { flex:1; min-width:140px; }
  input[type=search]:focus, select:focus { border-color:var(--accent); }
  .stat { font-size:11.5px; color:var(--muted); white-space:nowrap; }
  .app-shell { display:flex; align-items:flex-start; min-height:calc(100vh - 48px); }
  .sidebar { width:268px; flex:0 0 268px; position:sticky; top:48px; height:calc(100vh - 48px); overflow-y:auto; background:#14171d; border-right:1px solid var(--border); padding:12px; display:flex; flex-direction:column; gap:12px; }
  .sidebar.collapsed { display:none; }
  .app-main { flex:1; min-width:0; }
  @media (max-width:860px){ .sidebar { position:fixed; left:0; top:48px; z-index:30; box-shadow:8px 0 28px rgba(0,0,0,.6); } }
  .sb-sec { display:flex; flex-direction:column; gap:7px; padding-bottom:10px; border-bottom:1px solid #202530; }
  .sb-sec:last-child { border-bottom:none; padding-bottom:0; }
  .sb-head { font-size:10.5px; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); display:flex; justify-content:space-between; align-items:center; }
  .pill-row { display:flex; gap:4px; flex-wrap:wrap; }
  .pill-btn { flex:1; min-width:48px; background:#1a1e26; color:var(--muted); border:1px solid var(--border); border-radius:6px; padding:4px 6px; font-size:11px; font-weight:500; cursor:pointer; text-align:center; transition:.12s; }
  .pill-btn:hover { color:var(--text); border-color:#424c5e; }
  .pill-btn.active { background:var(--accent); color:#0b1220; border-color:var(--accent); font-weight:600; }
  .color-canvas-wrap { position:relative; border-radius:8px; overflow:hidden; border:1px solid var(--border); cursor:crosshair; }
  #colorCanvas { display:block; width:100%; height:84px; }
  .color-crosshair { position:absolute; width:12px; height:12px; border-radius:50%; border:2px solid #fff; box-shadow:0 0 4px rgba(0,0,0,.9); transform:translate(-50%,-50%); pointer-events:none; display:none; }
  .swatch-row { display:flex; gap:5px; align-items:center; flex-wrap:wrap; }
  .swatch-dot { width:18px; height:18px; border-radius:50%; border:1.5px solid rgba(255,255,255,.22); cursor:pointer; padding:0; transition:transform .1s; }
  .swatch-dot:hover { transform:scale(1.18); border-color:#fff; }
  .swatch-dot.active { outline:2px solid #fff; outline-offset:1px; }
  .modal-swatch { width:26px; height:18px; border-radius:5px; border:1px solid rgba(255,255,255,.22); cursor:pointer; display:inline-block; vertical-align:middle; transition:transform .1s; }
  .modal-swatch:hover { transform:scale(1.15); border-color:#fff; }
  .tags-wrap { display:flex; flex-direction:column; gap:6px; }
  .tags-ctrl { display:flex; gap:5px; align-items:center; }
  .tags-ctrl input { width:100%; min-width:0; padding:4px 8px; font-size:11.5px; border-radius:6px; flex:1; }
  .tags-ctrl select { padding:4px 6px; font-size:11.5px; border-radius:6px; }
  .tags-bar { display:flex; gap:5px; flex-wrap:wrap; max-height:220px; overflow-y:auto; padding-right:2px; scrollbar-width:thin; scrollbar-color:#3a4150 transparent; }
  .chip { background:var(--card); border:1px solid var(--border); color:var(--muted); border-radius:999px; padding:3px 10px; font-size:11.5px; cursor:pointer; transition:.12s; white-space:nowrap; flex-shrink:0; }
  .chip:hover, .chip.active { background:var(--accent); color:#0b1220; border-color:var(--accent); font-weight:500; }
  main { padding:16px 18px; }
  .masonry { display:flex; gap:14px; align-items:flex-start; }
  .masonry-col { flex:1; min-width:0; display:flex; flex-direction:column; gap:14px; }
  .card { position:relative; background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; cursor:pointer; transition:transform .12s, border-color .12s, box-shadow .12s; }
  .card:hover { transform:translateY(-2px); border-color:var(--accent); }
  .card.selected { border-color:var(--accent); box-shadow:0 0 0 2px var(--accent), 0 6px 20px rgba(108,168,255,.25); }
  .card.selected::after { content:"✓"; position:absolute; top:8px; left:8px; width:22px; height:22px; border-radius:50%; background:var(--accent); color:#0b1220; font-size:13px; font-weight:800; display:flex; align-items:center; justify-content:center; box-shadow:0 2px 8px rgba(0,0,0,.6); pointer-events:none; }
  .batch-bar { position:fixed; bottom:18px; left:50%; transform:translateX(-50%); z-index:45; background:rgba(20,24,32,.96); backdrop-filter:blur(12px); border:1px solid var(--accent); border-radius:12px; padding:8px 12px; display:none; align-items:center; gap:8px; box-shadow:0 12px 36px rgba(0,0,0,.7); flex-wrap:wrap; max-width:94vw; }
  .card img { width:100%; display:block; background:#0b0d10; object-fit:cover; }
  .meta { padding:8px 10px; }
  .title { font-size:12.5px; font-weight:600; line-height:1.3; margin-bottom:2px; }
  .sub { font-size:11px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .load-more { display:block; margin:20px auto; padding:10px 24px; background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:8px; cursor:pointer; font-size:13px; }
  .modal { position:fixed; inset:0; background:rgba(0,0,0,.85); z-index:50; display:none; align-items:center; justify-content:center; padding:24px; }
  .modal.open { display:flex; }
  .modal-inner { background:#14171e; border:1px solid var(--border); border-radius:14px; max-width:1180px; max-height:90vh; width:100%; display:grid; grid-template-columns:1.45fr 1fr; overflow:hidden; box-shadow:0 24px 64px rgba(0,0,0,.75); }
  @media (max-width:860px){ .modal-inner { grid-template-columns:1fr; max-height:94vh; overflow-y:auto; } }
  .modal-img { background:#080a0d; display:flex; align-items:center; justify-content:center; max-height:90vh; overflow:hidden; padding:10px; }
  .modal-img img { max-width:100%; max-height:86vh; object-fit:contain; border-radius:6px; cursor:zoom-in; }
  .lightbox { position:fixed; inset:0; background:rgba(4,6,10,.96); z-index:75; display:none; align-items:center; justify-content:center; overflow:auto; padding:16px; }
  .lightbox.open { display:flex; }
  .lightbox.actual { align-items:flex-start; justify-content:flex-start; }
  .lightbox img { max-width:96vw; max-height:94vh; object-fit:contain; border-radius:4px; cursor:zoom-in; box-shadow:0 16px 48px rgba(0,0,0,.85); }
  .lightbox.actual img { max-width:none; max-height:none; cursor:zoom-out; margin:auto; }
  .lightbox-bar { position:fixed; top:12px; right:16px; z-index:76; display:flex; gap:8px; align-items:center; }
  .lightbox-bar .btn { background:rgba(20,24,32,.88); backdrop-filter:blur(8px); }
  .modal-info { padding:20px 22px 16px; overflow-y:auto; display:flex; flex-direction:column; gap:14px; border-left:1px solid #202531; }
  .modal-head { display:flex; align-items:flex-start; justify-content:space-between; gap:10px; }
  .modal-info h2 { margin:0; font-size:18px; font-weight:650; line-height:1.25; letter-spacing:-.01em; }
  .modal-meta-line { font-size:12px; color:#9aa4b4; margin-top:4px; line-height:1.35; }
  .modal-desc { margin:0; font-size:13px; line-height:1.58; color:#d3dae4; background:#101319; border:1px solid #202632; border-left:2px solid #3c4d68; border-radius:8px; padding:10px 12px; cursor:pointer; transition:border-color .12s; }
  .modal-desc:hover { border-color:#445878; }
  .modal-sec { display:flex; flex-direction:column; gap:7px; }
  .modal-sec-lbl { font-size:10px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:#7e899b; display:flex; justify-content:space-between; align-items:center; }
  .modal-palette-bar { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:7px 10px; background:#101319; border:1px solid #202632; border-radius:8px; flex-wrap:wrap; }
  .modal-dock { margin-top:auto; padding-top:12px; border-top:1px solid #232936; display:flex; flex-direction:column; gap:10px; }
  .modal-act-row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  .modal-act-row .btn { padding:6px 10px; font-size:12px; }
  .modal-path { font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:10.5px; color:#7c8698; word-break:break-all; line-height:1.4; }
  .kbd-mini { display:inline-block; font-size:9.5px; font-weight:700; padding:0 4px; margin-left:4px; border-radius:3px; background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.12); color:#9fb0c8; font-family:ui-monospace, monospace; vertical-align:1px; }
  .btn:not(.sec) .kbd-mini { background:rgba(0,0,0,.18); border-color:rgba(0,0,0,.22); color:#0b1220; }
  .btn { background:var(--accent); color:#0b1220; border:none; border-radius:7px; padding:8px 12px; font-size:12.5px; font-weight:600; cursor:pointer; }
  .btn.sec { background:transparent; color:var(--text); border:1px solid var(--border); }
  .explore-head { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:14px; }
  .explore-stage { display:grid; grid-template-columns:1fr 140px 1fr; gap:16px; align-items:stretch; }
  @media (max-width:900px){ .explore-stage { grid-template-columns:1fr; } }
  .explore-card { background:var(--card); border:2px solid var(--border); border-radius:12px; overflow:hidden; display:flex; flex-direction:column; cursor:pointer; transition:border-color .12s, transform .12s; }
  .explore-card:hover { border-color:var(--accent); transform:translateY(-2px); }
  .explore-img-wrap { flex:1; background:#090b0e; display:flex; align-items:center; justify-content:center; min-height:360px; max-height:60vh; padding:8px; }
  .explore-img-wrap img { max-width:100%; max-height:58vh; object-fit:contain; border-radius:6px; }
  .explore-foot { padding:10px 12px; display:flex; align-items:center; justify-content:space-between; gap:8px; border-top:1px solid var(--border); }
  .explore-mid { display:flex; flex-direction:column; justify-content:center; align-items:stretch; gap:10px; }
  .kbd { display:inline-block; padding:1px 6px; font-size:11px; font-weight:700; border-radius:4px; background:#0b0d10; border:1px solid var(--border); color:var(--accent); font-family:ui-monospace, monospace; }
  .traj-strip { display:flex; gap:8px; overflow-x:auto; padding:10px 0 4px; margin-top:12px; border-top:1px solid var(--border); align-items:center; }
  .traj-node { flex:0 0 auto; width:72px; text-align:center; cursor:pointer; }
  .traj-node img { width:72px; height:54px; object-fit:cover; border-radius:6px; border:1px solid var(--border); display:block; }
  .traj-node.neither { width:56px; padding:14px 4px; border-radius:6px; border:1px dashed var(--border); color:var(--muted); font-size:11px; }
  .analysis-panel { margin-top:14px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; display:none; }
  .analysis-grid { display:grid; grid-template-columns:280px 1fr; gap:16px; align-items:start; }
  @media (max-width:900px){ .analysis-grid { grid-template-columns:1fr; } }
  .metric-row { display:flex; justify-content:space-between; padding:4px 0; border-bottom:1px solid #1e242c; font-size:12.5px; }
  .tools-wrap { position:relative; display:inline-block; }
  .tools-menu { position:absolute; right:0; top:calc(100% + 6px); min-width:255px; max-width:92vw; max-height:calc(100dvh - 84px); overflow-y:auto; -webkit-overflow-scrolling:touch; overscroll-behavior:contain; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:6px; box-shadow:0 12px 32px rgba(0,0,0,.55); display:none; z-index:40; }
  .tools-menu.open { display:flex; flex-direction:column; gap:3px; }
  .tools-item { background:transparent; color:var(--text); border:none; border-radius:7px; padding:8px 10px; text-align:left; font-size:12.5px; cursor:pointer; display:flex; justify-content:space-between; align-items:center; gap:8px; }
  .tools-item:hover { background:#1e242c; color:var(--accent); }
  .tools-item.needs-run { background:rgba(255,184,108,.10); border-left:2px solid #ffb86c; padding-left:8px; }
  .tools-item.needs-run:hover { background:rgba(255,184,108,.18); }
  .tool-badge-warn { font-size:10.5px; font-weight:600; color:#ffb86c; background:rgba(255,184,108,.16); padding:1px 6px; border-radius:4px; white-space:nowrap; }
  .tool-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#ffb86c; margin-left:5px; vertical-align:middle; box-shadow:0 0 6px rgba(255,184,108,.8); }
  .tools-sep { height:1px; background:var(--border); margin:4px 2px; }
  .tool-log { background:#090b0e; border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-family:ui-monospace, monospace; font-size:11.5px; line-height:1.45; color:#cfd6e0; max-height:55vh; overflow:auto; white-space:pre-wrap; word-break:break-word; }
  .inbox-card { display:grid; grid-template-columns:230px 1fr; gap:16px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; align-items:start; }
  @media (max-width:760px){ .inbox-card { grid-template-columns:1fr; } }
  .inbox-sug { width:100%; display:grid; grid-template-columns:114px 1fr auto; gap:12px; align-items:center; background:#12161c; border:1px solid var(--border); border-radius:8px; padding:6px 10px 6px 6px; color:var(--text); text-align:left; cursor:pointer; transition:border-color .12s, background .12s; }
  .inbox-sug:hover { border-color:var(--accent); background:#18202c; }
  .inbox-sug:hover .inbox-move-pill { background:var(--accent); color:#0b1220; border-color:var(--accent); }
  .inbox-ex-pair { display:flex; gap:4px; }
  .inbox-ex-thumb { width:54px; height:54px; object-fit:cover; border-radius:5px; border:1px solid var(--border); background:#090b0e; display:block; }
  .inbox-move-pill { font-size:11.5px; font-weight:600; padding:4px 9px; border-radius:6px; border:1px solid var(--border); color:var(--accent); white-space:nowrap; }
  .inbox-badge { display:inline-block; font-size:10px; font-weight:600; padding:1px 6px; border-radius:4px; background:#233044; color:#8ec5ff; margin-left:6px; vertical-align:middle; }
  .chroma-layout { display:grid; grid-template-columns:minmax(360px, 640px) 1fr; gap:16px; align-items:start; }
  @media (max-width:1100px){ .chroma-layout { grid-template-columns:1fr; } }
  .chroma-stage { position:relative; background:#0d1016; border:1px solid var(--border); border-radius:10px; overflow:hidden; }
  .chroma-stage canvas { display:block; width:100%; height:540px; cursor:crosshair; }
  .chroma-tip { position:fixed; pointer-events:none; z-index:45; display:none; background:rgba(15,18,24,.96); border:1px solid var(--border); border-radius:8px; padding:8px; width:210px; box-shadow:0 8px 24px rgba(0,0,0,.6); font-size:11.5px; }
  .chroma-tip img { width:100%; height:130px; object-fit:contain; background:#090b0e; border-radius:5px; margin-bottom:6px; display:block; }
  .chroma-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(128px, 1fr)); gap:8px; max-height:540px; overflow-y:auto; padding-right:2px; }
  .chroma-card { background:var(--card); border:1px solid var(--border); border-radius:7px; overflow:hidden; cursor:pointer; transition:border-color .12s, transform .1s; }
  .chroma-card:hover { border-color:var(--accent); transform:translateY(-1px); }
  .chroma-card img { width:100%; height:104px; object-fit:cover; display:block; background:#090b0e; }
  .chroma-card .cm { padding:4px 6px; font-size:10.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; display:flex; align-items:center; gap:5px; }
  .chroma-dot { width:9px; height:9px; border-radius:2px; flex-shrink:0; border:1px solid rgba(255,255,255,.3); }
</style>
</head>
<body>
<header>
  <button class="btn sec" id="sidebarToggleBtn" onclick="toggleSidebar()" title="Toggle sidebar ([)" style="padding:5px 9px;font-size:13px;">☰</button>
  <h1>Pictures</h1>
  <button class="btn" id="tabGallery" onclick="switchTab('gallery')" style="padding:6px 10px;">Gallery</button>
  <button class="btn sec" id="tabExplore" onclick="switchTab('explore')" style="padding:6px 10px;">Explore</button>
  <button class="btn sec" id="tabChromatic" onclick="switchTab('chromatic')" style="padding:6px 10px;">Chromatic</button>
  <button class="btn sec" id="tabInbox" onclick="switchTab('inbox')" style="padding:6px 10px;">Inbox</button>
  <button class="btn sec" id="tabDups" onclick="switchTab('dups')" style="padding:6px 10px;">Dups</button>
  <input id="q" type="search" placeholder="Search titles, tags, or Visual (CLIP)..." />
  <select id="mode">
    <option value="fts">Keyword / Tag</option>
    <option value="visual">Visual (CLIP)</option>
  </select>
  <span class="stat" id="stat">Loading...</span>
  <button class="btn sec" id="helpBtn" onclick="toggleHelp()" title="Keyboard shortcuts (?)" style="padding:6px 9px;">?</button>
  <div class="tools-wrap">
    <button class="btn sec" id="toolsBtn" onclick="toggleToolsMenu(event)" style="padding:6px 10px;">Tools ▾</button>
    <div class="tools-menu" id="toolsMenu">
      <button class="tools-item" onclick="runTool('ingest_inbox')"><span>Ingest &amp; Preflight _Inbox</span><span class="sub">hygiene + tag + rename</span></button>
      <button class="tools-item" onclick="runTool('index_folder')"><span id="toolIndexLbl">Index Current Folder</span><span class="sub">SQLite</span></button>
      <button class="tools-item" onclick="runTool('hydrate_index')"><span id="toolHydrateLbl">Hydrate &amp; Index Folder</span><span class="sub">GDrive</span></button>
      <button class="tools-item" onclick="runTool('index_folder', true)"><span id="toolThumbsLbl">Force Rebuild Thumbs</span><span class="sub">EXIF/alpha</span></button>
      <button class="tools-item" id="toolEmbedBtn" onclick="runTool('embed')"><span>Update CLIP Embeddings</span><span class="sub" id="toolEmbedSub">MPS</span></button>
      <button class="tools-item" onclick="runTool('perceptual')"><span>Update Perceptual &amp; Color</span><span class="sub">OKLab</span></button>
      <button class="tools-item" onclick="runTool('wl_artifacts')"><span>Generate WL &amp; Atlas Artifacts</span><span class="sub">UMAP/.wl</span></button>
      <button class="tools-item" onclick="runTool('backup_curation')"><span>Backup Curation Snapshot</span><span class="sub">JSON.gz</span></button>
      <button class="tools-item" id="toolDedupBtn" onclick="runTool('dedup')"><span>Rescan Duplicates</span><span class="sub" id="toolDedupSub">pHash</span></button>
      <button class="tools-item" onclick="runTool('validate')"><span>Validate &amp; Prune Stale DB</span><span class="sub">cloud-safe</span></button>
      <div class="tools-sep"></div>
      <button class="tools-item" onclick="runTool('stamp_xmp')"><span id="toolStampXmpLbl">Stamp Folder XMP</span><span class="sub">XMP/IPTC</span></button>
      <button class="tools-item" id="toolVlmBtn" onclick="runTool('repair_vlm')"><span>VLM Tag Untagged</span><span class="sub" id="toolVlmSub">MLX</span></button>
      <button class="tools-item" onclick="runTool('rename_xmp')"><span id="toolRenameXmpLbl">Rename Generic from XMP</span><span class="sub">slugs</span></button>
      <div class="tools-sep"></div>
      <button class="tools-item" onclick="runTool('sync_cache')"><span>Pull Cache from __SYNC_HOST__</span><span class="sub">rsync</span></button>
      <div class="tools-sep"></div>
      <button class="tools-item" onclick="runTool('full_pass')"><span><b>Full Pass</b> (Index → Embed → Dedup)</span></button>
      <button class="tools-item" id="toolShowLogBtn" style="display:none" onclick="openToolsModal()"><span>View Last / Active Job Log</span><span class="sub">log</span></button>
      <div class="tools-sep"></div>
      <button class="tools-item" onclick="restartServer()"><span>Restart Server</span><span class="sub">reload</span></button>
    </div>
  </div>
</header>
<div class="app-shell">
<aside class="sidebar" id="sidebar">
  <div class="sb-sec">
    <div class="sb-head"><span>Order &amp; Sample</span><button class="btn sec" id="clearBtn" style="padding:2px 7px;font-size:10.5px;">Reset</button></div>
    <select id="sortMode" style="width:100%;">
      <option value="">Default (Tagged / Folder)</option>
      <option value="recent">Recent (Newest First)</option>
      <option value="dark">Lightness: Dark → Light (L*)</option>
      <option value="light">Lightness: Light → Dark (L*)</option>
      <option value="vivid">Chroma: Vivid → Muted</option>
      <option value="minimal">Complexity: Minimal → Dense</option>
      <option value="dense">Complexity: Dense → Minimal</option>
      <option value="typical">Centroid: Prototypical</option>
      <option value="outlier">Centroid: Outliers / Surprising</option>
    </select>
    <div style="display:flex;gap:5px;">
      <button class="btn sec" id="brainstormBtn" style="flex:1;padding:5px 7px;font-size:11.5px;" title="Uniform random shuffle (b)">Brainstorm</button>
      <button class="btn sec" id="stratifiedBtn" style="flex:1;padding:5px 7px;font-size:11.5px;" title="Balanced round-robin shuffle across folders">Stratified</button>
      <button class="btn sec" id="recentBtn" style="display:none">Recent</button>
    </div>
  </div>

  <div class="sb-sec">
    <div class="sb-head">
      <span>Color &amp; Perceptual (OKLab)</span>
      <span id="colorActiveBadge" style="display:none;align-items:center;gap:4px;">
        <span id="colorActiveDot" style="display:inline-block;width:11px;height:11px;border-radius:3px;border:1px solid #fff;"></span>
        <button class="btn sec" onclick="clearColorFilter()" style="padding:1px 5px;font-size:10px;">×</button>
      </span>
    </div>
    <div class="color-canvas-wrap" id="colorCanvasWrap" title="Click or drag to filter by OKLab hue & lightness">
      <canvas id="colorCanvas" width="240" height="84"></canvas>
      <div class="color-crosshair" id="colorCrosshair"></div>
    </div>
    <div class="swatch-row" id="swatchRow">
      <button class="swatch-dot" style="background:#d93829" onclick="setColorFilter('#d93829')" title="Crimson"></button>
      <button class="swatch-dot" style="background:#e87a24" onclick="setColorFilter('#e87a24')" title="Orange"></button>
      <button class="swatch-dot" style="background:#e8c538" onclick="setColorFilter('#e8c538')" title="Ochre / Yellow"></button>
      <button class="swatch-dot" style="background:#3da35d" onclick="setColorFilter('#3da35d')" title="Green"></button>
      <button class="swatch-dot" style="background:#26a69a" onclick="setColorFilter('#26a69a')" title="Teal"></button>
      <button class="swatch-dot" style="background:#2e6fd9" onclick="setColorFilter('#2e6fd9')" title="Cobalt Blue"></button>
      <button class="swatch-dot" style="background:#7e4dd2" onclick="setColorFilter('#7e4dd2')" title="Violet"></button>
      <button class="swatch-dot" style="background:#d64f92" onclick="setColorFilter('#d64f92')" title="Magenta"></button>
      <input id="colorNative" type="color" value="#2e6fd9" title="Custom color" style="width:22px;height:20px;border:none;background:transparent;padding:0;cursor:pointer;" onchange="setColorFilter(this.value)" />
    </div>
    <div id="colorTolRow" style="display:none;align-items:center;gap:6px;font-size:11px;color:var(--muted);">
      <span>ΔE tol:</span>
      <input id="colorTolSlider" type="range" min="0.06" max="0.34" step="0.01" value="0.16" style="flex:1;accent-color:var(--accent);" />
      <span id="colorTolVal" style="font-family:ui-monospace,monospace;color:var(--text);">0.16</span>
    </div>
    <div class="pill-row" id="chromaPills">
      <button class="pill-btn active" data-val="" onclick="setPerceptualPill('chroma','')">Any</button>
      <button class="pill-btn" data-val="mono" onclick="setPerceptualPill('chroma','mono')">B&amp;W</button>
      <button class="pill-btn" data-val="color" onclick="setPerceptualPill('chroma','color')">Color</button>
      <button class="pill-btn" data-val="vivid" onclick="setPerceptualPill('chroma','vivid')">Vivid</button>
    </div>
    <div class="pill-row" id="lightnessPills">
      <button class="pill-btn active" data-val="" onclick="setPerceptualPill('lightness','')">Key: Any</button>
      <button class="pill-btn" data-val="dark" onclick="setPerceptualPill('lightness','dark')">Dark</button>
      <button class="pill-btn" data-val="mid" onclick="setPerceptualPill('lightness','mid')">Mid</button>
      <button class="pill-btn" data-val="light" onclick="setPerceptualPill('lightness','light')">Light</button>
    </div>
    <div class="pill-row" id="aspectPills">
      <button class="pill-btn active" data-val="" onclick="setPerceptualPill('aspect','')">Any</button>
      <button class="pill-btn" data-val="landscape" onclick="setPerceptualPill('aspect','landscape')">Wide</button>
      <button class="pill-btn" data-val="square" onclick="setPerceptualPill('aspect','square')">Square</button>
      <button class="pill-btn" data-val="portrait" onclick="setPerceptualPill('aspect','portrait')">Tall</button>
    </div>
  </div>

  <div class="sb-sec">
    <div class="sb-head"><span>Organization</span></div>
    <div id="fPicker" style="display:flex;flex-direction:column;gap:5px;">
      <select id="fBucket" style="width:100%;" onchange="onNavBucketChange()"><option value="">All folders</option></select>
      <select id="fGroup" style="width:100%;display:none;" onchange="onNavGroupChange()"><option value="">All groups</option></select>
      <select id="fSubfolder" style="width:100%;display:none;" onchange="onNavSubChange()"><option value="">All subgroups</option></select>
    </div>
    <label style="font-size:11.5px;color:var(--muted);display:flex;align-items:center;gap:5px;cursor:pointer;">
      <input id="subfolders" type="checkbox" checked /> Include subfolders
    </label>
  </div>

  <div class="sb-sec" id="simBar" style="display:none;">
    <div class="sb-head"><span>Similarity Anchor</span></div>
    <span class="chip active" id="simChip" style="cursor:pointer;white-space:normal;" onclick="clearSimilar()" title="Clear More Like This filter"></span>
    <div class="pill-row" id="simModePills">
      <button class="pill-btn active" data-val="clip" onclick="setSimMode('clip')">CLIP</button>
      <button class="pill-btn" data-val="chromatic" onclick="setSimMode('chromatic')">Palette</button>
      <button class="pill-btn" data-val="blend" onclick="setSimMode('blend')">Blend</button>
    </div>
    <label style="display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted);">
      <span>Min sim:</span>
      <input id="simSlider" type="range" min="0" max="0.90" step="0.02" value="0.20" style="flex:1;accent-color:var(--accent);" />
      <span id="simVal" style="min-width:28px;color:var(--text);font-family:ui-monospace,monospace;">0.20</span>
    </label>
  </div>

  <div class="sb-sec tags-wrap" id="tagsWrap">
    <div class="sb-head"><span>Semantic Tags</span></div>
    <div class="tags-ctrl">
      <input id="tagFilter" type="search" placeholder="Filter tags..." />
      <select id="tagSort">
        <option value="count">Count ↓</option>
        <option value="alpha">A–Z</option>
      </select>
    </div>
    <div class="tags-bar" id="tagsBar"></div>
  </div>
</aside>
<div class="app-main">
<main id="galleryView">
  <div class="masonry" id="grid"></div>
  <button class="load-more" id="moreBtn" style="display:none">Load more</button>
</main>
<main id="exploreView" style="display:none">
  <div class="explore-head">
    <h2 style="margin:0;font-size:16px;">2AFC Guided Explore</h2>
    <span class="sub" id="exploreScope" style="font-size:12px;">Initializing...</span>
    <span class="sub" id="exploreStepInfo" style="margin-left:auto;font-size:12px;"></span>
    <button class="btn sec" id="exploreUndoBtn" onclick="exploreUndo()" disabled title="Back up one step (Z / Backspace)"><span class="kbd">Z</span> Undo</button>
    <button class="btn sec" onclick="exploreStart()" title="Start fresh trajectory (R)"><span class="kbd">R</span> Restart</button>
    <button class="btn" id="exploreGalleryBtn" onclick="exploreToGallery()" disabled title="Show top matching images in Gallery (G)"><span class="kbd">G</span> Show Matches</button>
    <button class="btn sec" id="exploreAnalyzeBtn" onclick="exploreAnalyze()" disabled>Analyze</button>
    <button class="btn sec" id="exploreSaveBtn" onclick="exploreSave()" disabled>Save JSON</button>
  </div>
  <div id="exploreError" style="display:none;padding:16px;background:var(--card);border:1px solid #5c2a2a;border-radius:10px;color:#ff9e9e;margin-bottom:12px;"></div>
  <div class="explore-stage" id="exploreStage">
    <div class="explore-card" id="expLeftCard" onclick="exploreStep('left')">
      <div class="explore-img-wrap"><img id="expLeftImg" src="" alt="" /></div>
      <div class="explore-foot">
        <div style="min-width:0;">
          <div class="title" id="expLeftTitle"></div>
          <div class="sub" id="expLeftSub"></div>
        </div>
        <div style="display:flex;gap:6px;align-items:center;flex-shrink:0;">
          <button class="btn sec" style="padding:4px 8px;font-size:11px;" onclick="event.stopPropagation(); if(exploreState.left) openModal(exploreState.left);">Inspect</button>
          <span class="kbd">A</span>
        </div>
      </div>
    </div>
    <div class="explore-mid">
      <button class="btn sec" style="padding:18px 10px;display:flex;flex-direction:column;align-items:center;gap:6px;" onclick="exploreStep('neither')" title="Jump away from both images (S / Down)">
        <span class="kbd">S</span>
        <span>Neither</span>
        <span class="sub" style="font-size:10px;">Escape bind</span>
      </button>
      <div class="sub" id="expSimLr" style="text-align:center;font-size:11px;"></div>
      <div class="sub" style="text-align:center;font-size:10.5px;line-height:1.5;">
        <span class="kbd">A</span> Left<br/>
        <span class="kbd">S</span> Neither<br/>
        <span class="kbd">D</span> Right<br/>
        <span class="kbd">Z</span> Back up
      </div>
    </div>
    <div class="explore-card" id="expRightCard" onclick="exploreStep('right')">
      <div class="explore-img-wrap"><img id="expRightImg" src="" alt="" /></div>
      <div class="explore-foot">
        <div style="min-width:0;">
          <div class="title" id="expRightTitle"></div>
          <div class="sub" id="expRightSub"></div>
        </div>
        <div style="display:flex;gap:6px;align-items:center;flex-shrink:0;">
          <button class="btn sec" style="padding:4px 8px;font-size:11px;" onclick="event.stopPropagation(); if(exploreState.right) openModal(exploreState.right);">Inspect</button>
          <span class="kbd">D</span>
        </div>
      </div>
    </div>
  </div>
  <div class="traj-strip" id="exploreStrip"></div>
  <div class="analysis-panel" id="exploreAnalysis"></div>
</main>
<main id="chromaticView" style="display:none">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap;">
    <h2 style="margin:0;font-size:16px;">Chromaticity Plot</h2>
    <div class="pill-row" id="chromaProjPills" style="gap:4px;">
      <button class="pill-btn active" data-val="cie_xy" onclick="setChromaProj('cie_xy')">CIE 1931 xy</button>
      <button class="pill-btn" data-val="oklab_ab" onclick="setChromaProj('oklab_ab')">OKLab (a, b)</button>
      <button class="pill-btn" data-val="oklch_hl" onclick="setChromaProj('oklch_hl')">OKLCH Hue × L</button>
    </div>
    <label style="display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--muted);cursor:pointer;">
      <input id="chromaExclMono" type="checkbox" checked onchange="loadChromatic()" /> Hide B&amp;W
    </label>
    <label style="display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--muted);">
      <span>Dot:</span>
      <input id="chromaDotSize" type="range" min="1.5" max="6" step="0.5" value="2.5" style="width:68px;accent-color:var(--accent);" oninput="renderChromaticCanvas()" />
    </label>
    <span class="sub" id="chromaStat" style="margin-left:auto;">Click anywhere on the plot to find nearest images chromatically</span>
  </div>
  <div class="chroma-layout">
    <div class="chroma-stage">
      <canvas id="chromaCanvas"></canvas>
    </div>
    <div>
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;gap:8px;">
        <span id="chromaPickHdr" style="font-size:12.5px;color:var(--muted);">Click a point or region in the plot to list the closest images chromatically.</span>
        <button class="btn sec" id="chromaToGalleryBtn" style="display:none;padding:3px 9px;font-size:11.5px;" onclick="filterGalleryFromChromaPick()">Open in Gallery</button>
      </div>
      <div class="chroma-grid" id="chromaNearestGrid"></div>
    </div>
  </div>
  <div class="chroma-tip" id="chromaTip"></div>
</main>
<main id="inboxView" style="display:none">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:14px;">
    <h2 style="margin:0;font-size:16px;">_Inbox Auto-Filing Assist (conforms, dedups &amp; live-indexes on Move)</h2>
    <span class="sub" id="inboxStat">Loading _Inbox...</span>
    <button class="btn sec" style="margin-left:auto" onclick="runTool('ingest_inbox')" title="Run hygiene, dedup, VLM tagging/description &amp; generic rename on _Inbox">Preflight _Inbox</button>
    <button class="btn sec" onclick="loadInbox(true)">Refresh Batch</button>
  </div>
  <div id="inboxNonImgBar" style="display:none;align-items:center;gap:10px;margin-bottom:12px;padding:8px 12px;border-radius:8px;background:#141820;border:1px solid var(--border);font-size:12px;color:var(--muted);flex-wrap:wrap;"></div>
  <div id="inboxList" style="display:flex;flex-direction:column;gap:14px;"></div>
  <button class="load-more" id="inboxMoreBtn" style="display:none" onclick="loadInbox(false)">Load next 12 from _Inbox</button>
</main>
<main id="dupsView" style="display:none">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;flex-wrap:wrap;">
    <h2 style="margin:0;font-size:16px;">Visual Near-Duplicates (moves losers to _Inbox/_Duplicates)</h2>
    <span class="sub" id="dupsStat">Loading...</span>
    <button class="btn sec" id="dupsResetIgnoredBtn" style="margin-left:auto;display:none" onclick="resetIgnoredDups()" title="Clear all 'Not Duplicates' marks so they show up again">Reset Ignored (0)</button>
    <button class="btn sec" id="dupsRefreshBtn" style="margin-left:auto" onclick="loadDups(true)">Refresh</button>
  </div>
  <div id="dupsList" style="display:flex;flex-direction:column;gap:14px;"></div>
  <button class="load-more" id="dupsMoreBtn" style="display:none" onclick="loadDups(false)">Load next 20 clusters</button>
</main>
</div>
</div>
<div class="batch-bar" id="batchBar">
  <span style="font-size:12.5px;font-weight:700;color:var(--accent);white-space:nowrap;" id="batchCount">0 selected</span>
  <input id="batchTagInput" type="search" placeholder="+ tag(s) for all (Enter)..." style="width:185px;min-width:130px;padding:5px 8px;font-size:12px;" onkeydown="if(event.key==='Enter'){event.preventDefault();batchAddTag();}" />
  <button class="btn" style="padding:5px 10px;font-size:12px;" id="batchTagBtn" onclick="batchAddTag()">+ Tag All</button>
  <span style="width:1px;height:20px;background:var(--border);"></span>
  <div id="batchPicker" style="display:flex;gap:4px;align-items:center;">
    <select id="bBucket" style="width:110px;padding:5px 6px;font-size:11.5px;" onchange="onPickerL1(this, state.folderTree)"></select>
    <select id="bGroup" style="width:115px;padding:5px 6px;font-size:11.5px;" onchange="onPickerL2(this, state.folderTree)" disabled><option value="">Group...</option></select>
    <select id="bSubfolder" style="width:110px;padding:5px 6px;font-size:11.5px;" disabled><option value="">Subgroup...</option></select>
    <button class="btn sec" style="padding:5px 9px;font-size:12px;" id="batchMoveBtn" onclick="batchMoveAll()">Move All</button>
  </div>
  <button class="btn sec" style="padding:5px 9px;font-size:12px;" onclick="clearSelection()">Clear</button>
</div>
<div class="modal" id="modal">
  <div class="modal-inner" onclick="event.stopPropagation()">
    <div class="modal-img"><img id="mImg" title="Click to view full size (Z)" onclick="openLightbox()" /></div>
    <div class="modal-info">
      <div class="modal-head">
        <div style="min-width:0;">
          <h2 id="mTitle" title="Click or press E to edit info" style="cursor:pointer;" onclick="openMetaEditor()"></h2>
          <div class="modal-meta-line" id="mArtist" style="cursor:pointer;" onclick="openMetaEditor()"></div>
        </div>
        <button class="btn sec" id="mEditMetaBtn" onclick="openMetaEditor()" style="padding:4px 8px;font-size:11px;flex-shrink:0;" title="Edit title, artist & description (E)">Edit<span class="kbd-mini">E</span></button>
      </div>

      <p class="modal-desc" id="mDesc" title="Click or press E to edit" onclick="openMetaEditor()"></p>

      <div id="mEditBox" style="display:none;flex-direction:column;gap:7px;background:#101319;border:1px solid var(--accent);border-radius:10px;padding:10px;">
        <div class="modal-sec-lbl"><span>Edit Metadata (XMP + SQLite)</span><span style="font-weight:400;text-transform:none;">⌘↵ save · Esc cancel</span></div>
        <input id="mEditTitle" type="text" placeholder="Title..." style="background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 9px;font-size:12.5px;" onkeydown="if((event.metaKey||event.ctrlKey)&&event.key==='Enter') saveMetaEditor();" />
        <input id="mEditArtist" type="text" placeholder="Artist / Credit..." style="background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 9px;font-size:12px;" onkeydown="if((event.metaKey||event.ctrlKey)&&event.key==='Enter') saveMetaEditor();" />
        <textarea id="mEditDesc" rows="3" placeholder="Description / lede..." style="background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 9px;font-size:12px;font-family:inherit;resize:vertical;" onkeydown="if((event.metaKey||event.ctrlKey)&&event.key==='Enter') saveMetaEditor();"></textarea>
        <div style="display:flex;gap:6px;justify-content:flex-end;">
          <button class="btn sec" style="padding:4px 10px;font-size:11.5px;" onclick="closeMetaEditor()">Cancel</button>
          <button class="btn" id="mSaveMetaBtn" style="padding:4px 12px;font-size:11.5px;" onclick="saveMetaEditor()">Save Info</button>
        </div>
      </div>

      <div class="modal-palette-bar" id="mPalette" style="display:none;"></div>

      <div class="modal-sec">
        <div class="modal-sec-lbl"><span>Tags</span><span style="font-weight:400;text-transform:none;">press <span class="kbd-mini">T</span> to add</span></div>
        <div id="mTags" style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;"></div>
        <div style="display:flex;gap:6px;align-items:center;margin-top:2px;">
          <input id="mAddTagInput" type="search" placeholder="+ add tag(s), comma-separated (Enter)..." style="flex:1;padding:5px 9px;font-size:11.5px;min-width:0;" onkeydown="if(event.key==='Enter'){event.preventDefault();addTagToCurrent();}" />
          <button class="btn sec" style="padding:5px 10px;font-size:11.5px;" onclick="addTagToCurrent()">+ Tag</button>
        </div>
      </div>

      <div class="modal-dock">
        <div class="modal-sec">
          <div class="modal-sec-lbl"><span>Refile to Folder</span></div>
          <div style="display:flex;gap:5px;flex-wrap:wrap;" id="mPicker">
            <select id="mBucket" style="flex:1;min-width:100px;padding:5px 8px;font-size:12px;" onchange="onPickerL1(this, state.folderTree); if(!this.value) clearLastRefileDest();"></select>
            <select id="mGroup" style="flex:1;min-width:110px;padding:5px 8px;font-size:12px;" onchange="onPickerL2(this, state.folderTree)" disabled><option value="">Group...</option></select>
            <select id="mSubfolder" style="flex:1;min-width:110px;padding:5px 8px;font-size:12px;" disabled><option value="">Subgroup...</option></select>
            <button class="btn" id="mMoveBtn" style="padding:5px 12px;font-size:12px;" onclick="refileFromModal()">Move</button>
          </div>
        </div>

        <div class="modal-act-row">
          <button class="btn" id="mSimilar" onclick="moreLikeThis('clip')">More Like This<span class="kbd-mini">M</span></button>
          <button class="btn sec" id="mMatchPalette" onclick="moreLikeThis('chromatic')" title="Find images with matching 3-color OKLab palette">Match Palette</button>
          <div class="tools-wrap">
            <button class="btn sec" id="mPostBtn" onclick="togglePostMenu(event)">Post to ▾</button>
            <div class="tools-menu" id="postMenu" style="bottom:calc(100% + 6px);top:auto;left:0;right:auto;min-width:215px;">
              <button class="tools-item" onclick="postCurrentTo('bluesky')"><span>Bluesky</span><span class="sub">copy + compose</span></button>
              <button class="tools-item" onclick="postCurrentTo('tumblr')"><span>Tumblr</span><span class="sub">copy + compose</span></button>
              <div class="tools-sep"></div>
              <button class="tools-item" onclick="postCurrentTo('share')"><span>Share / Save Image</span><span class="sub">iPad / download</span></button>
              <button class="tools-item" onclick="postCurrentTo('copy_img')"><span>Copy Image</span><span class="sub">⌘V anywhere</span></button>
              <button class="tools-item" onclick="postCurrentTo('copy_txt')"><span>Copy Caption &amp; Tags</span><span class="sub">text</span></button>
            </div>
          </div>
          <button class="btn sec" id="mCopyPath" onclick="copyCurrentPath()">Copy Path<span class="kbd-mini">C</span></button>
          <button class="btn sec" id="mReveal">Finder<span class="kbd-mini">F</span></button>
        </div>

        <div class="modal-act-row">
          <button class="btn sec" id="mRenameBtn" onclick="renameCurrentItem()">Rename<span class="kbd-mini">R</span></button>
          <button class="btn sec" id="mAutoRenameBtn" onclick="autoRenameCurrentItem()" title="Auto-rename file from Title / Artist / Description (A)">Auto-Rename<span class="kbd-mini">A</span></button>
          <button class="btn sec" id="mRetagBtn" onclick="retagCurrentItem()" title="Re-run local Qwen2.5-VL tagger on this image (V)">Re-tag VLM<span class="kbd-mini">V</span></button>
          <div class="tools-wrap">
            <button class="btn sec" id="mUpscaleBtn" onclick="toggleUpscaleMenu(event)" title="AI Super-Resolution (spandrel on Apple Silicon MPS)">Upscale ▾</button>
            <div class="tools-menu" id="upscaleMenu" style="bottom:calc(100% + 6px);top:auto;left:0;right:auto;min-width:225px;">
              <button class="tools-item" onclick="upscaleCurrentItem('art', 2)"><span>2× Art / Photo</span><span class="sub">NMKD-Siax</span></button>
              <button class="tools-item" onclick="upscaleCurrentItem('art', 4)"><span>4× Art / Photo</span><span class="sub">NMKD-Siax</span></button>
              <div class="tools-sep"></div>
              <button class="tools-item" onclick="upscaleCurrentItem('anime', 2)"><span>2× Illustration / Cel</span><span class="sub">RealESRGAN</span></button>
              <button class="tools-item" onclick="upscaleCurrentItem('anime', 4)"><span>4× Illustration / Cel</span><span class="sub">RealESRGAN</span></button>
            </div>
          </div>
          <button class="btn sec" style="margin-left:auto;" onclick="closeModal()">Close<span class="kbd-mini">Esc</span></button>
        </div>

        <div class="modal-path" id="mPath"></div>
        <div class="sub" id="mPostHint" style="font-size:11px;color:#7ee787;min-height:14px;"></div>
      </div>
    </div>
  </div>
</div>
<div class="lightbox" id="lightbox" onclick="closeLightbox()">
  <div class="lightbox-bar" onclick="event.stopPropagation()">
    <span id="lbDim" style="font-size:11.5px;color:#b8c2d1;font-family:ui-monospace,monospace;background:rgba(20,24,32,.82);padding:4px 8px;border-radius:6px;"></span>
    <button class="btn sec" id="lbZoomBtn" style="padding:5px 10px;font-size:12px;" onclick="toggleLightboxZoom()">1:1 Actual</button>
    <a class="btn sec" id="lbRawLink" target="_blank" rel="noopener" style="padding:5px 10px;font-size:12px;text-decoration:none;">Raw ↗</a>
    <button class="btn sec" style="padding:5px 10px;font-size:12px;" onclick="closeLightbox()">Close (Esc)</button>
  </div>
  <img id="lbImg" onclick="event.stopPropagation(); toggleLightboxZoom();" title="Click to toggle Fit / 1:1 Actual Size" />
</div>
<div class="modal" id="helpModal" onclick="toggleHelp(false)">
  <div class="modal-inner" onclick="event.stopPropagation()" style="max-width:680px;display:block;padding:20px 22px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
      <h2 style="margin:0;font-size:16px;">Keyboard Shortcuts</h2>
      <button class="btn sec" style="padding:4px 10px;font-size:12px;" onclick="toggleHelp(false)">Close <span class="kbd">Esc</span></button>
    </div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;">
      <div>
        <div class="sub" style="font-weight:600;margin-bottom:6px;color:var(--text);">Global &amp; Tabs</div>
        <div class="metric-row"><span>Toggle this help</span><span class="kbd">?</span></div>
        <div class="metric-row"><span>Focus search box</span><span class="kbd">/</span></div>
        <div class="metric-row"><span>Close overlay / blur input</span><span class="kbd">Esc</span></div>
        <div class="metric-row"><span>Switch tabs (Gallery → Dups)</span><span><span class="kbd">1</span>–<span class="kbd">4</span></span></div>
        <div class="sub" style="font-weight:600;margin:14px 0 6px;color:var(--text);">Gallery Mode</div>
        <div class="metric-row"><span>Brainstorm (shuffle / reshuffle)</span><span class="kbd">b</span></div>
        <div class="metric-row"><span>Recent / newly added first</span><span class="kbd">n</span></div>
        <div class="metric-row"><span>Toggle Keyword / Visual (CLIP)</span><span class="kbd">v</span></div>
        <div class="metric-row"><span>Expand / collapse tag bar</span><span class="kbd">t</span></div>
        <div class="metric-row"><span>Reset filters &amp; shuffle</span><span class="kbd">r</span></div>
        <div class="metric-row"><span>Page down / up</span><span><span class="kbd">Space</span> / <span class="kbd">⇧Space</span></span></div>
      </div>
      <div>
        <div class="sub" style="font-weight:600;margin-bottom:6px;color:var(--text);">Detail Lightbox Modal</div>
        <div class="metric-row"><span>Previous / Next image</span><span><span class="kbd">←</span> <span class="kbd">→</span></span></div>
        <div class="metric-row"><span>Edit Title / Artist / Description</span><span class="kbd">e</span></div>
        <div class="metric-row"><span>Add Tag (focus tag input)</span><span class="kbd">t</span></div>
        <div class="metric-row"><span>Rename / Auto-Rename from XMP</span><span><span class="kbd">r</span> / <span class="kbd">a</span></span></div>
        <div class="metric-row"><span>Re-tag with VLM</span><span class="kbd">v</span></div>
        <div class="metric-row"><span>More Like This (CLIP)</span><span class="kbd">m</span></div>
        <div class="metric-row"><span>Copy Path / Reveal in Finder</span><span><span class="kbd">c</span> / <span class="kbd">f</span></span></div>
        <div class="sub" style="font-weight:600;margin:14px 0 6px;color:var(--text);">Explore (2AFC) Mode</div>
        <div class="metric-row"><span>Pick Left / Right</span><span><span class="kbd">a</span> / <span class="kbd">d</span></span></div>
        <div class="metric-row"><span>Neither (escape bind)</span><span class="kbd">s</span></div>
        <div class="metric-row"><span>Undo / back up one step</span><span class="kbd">z</span></div>
        <div class="metric-row"><span>Show matches in Gallery</span><span class="kbd">g</span></div>
        <div class="metric-row"><span>Restart trajectory</span><span class="kbd">r</span></div>
      </div>
    </div>
  </div>
</div>
<div class="modal" id="toolsModal" onclick="closeToolsModal()">
  <div class="modal-inner" onclick="event.stopPropagation()" style="max-width:740px;display:block;padding:18px 20px;">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px;">
      <div style="display:flex;align-items:center;gap:10px;">
        <h2 style="margin:0;font-size:15.5px;" id="toolModalTitle">Maintenance Job</h2>
        <span class="chip" id="toolModalBadge">Idle</span>
      </div>
      <button class="btn sec" style="padding:4px 10px;font-size:12px;" onclick="closeToolsModal()">Close <span class="kbd">Esc</span></button>
    </div>
    <pre class="tool-log" id="toolLogPre">Waiting for output...</pre>
  </div>
</div>
<script>
let state = { q:"", mode:"fts", folder:"", subfolders:true, tag:"", similarTo:"", similarLabel:"", simMode:"clip", minSim:0.20, color:"", colorTol:0.16, chroma:"", lightness:"", aspect:"", sort:"", seed:0, offset:0, limit:100, total:0, loading:false, reqId:0, items:[], currentIdx:-1, currentItem:null, allTags:[], tagSort:"count", tagFilter:"", folderTree:{}, folderCounts:{}, folderDirectCounts:{} };
const grid = document.getElementById("grid");
const stat = document.getElementById("stat");
const moreBtn = document.getElementById("moreBtn");

function renderTags() {
  const bar = document.getElementById("tagsBar");
  bar.innerHTML = "";
  let list = state.allTags.slice();
  if (state.tagFilter) {
    const f = state.tagFilter.toLowerCase();
    list = list.filter(t => t.tag.toLowerCase().includes(f));
  }
  if (state.tagSort === "alpha") {
    list.sort((a, b) => a.tag.localeCompare(b.tag));
  } else {
    list.sort((a, b) => b.count - a.count || a.tag.localeCompare(b.tag));
  }
  for (const t of list) {
    const b = document.createElement("button");
    b.className = "chip" + (state.tag === t.tag ? " active" : "");
    b.textContent = `${t.tag} (${t.count})`;
    b.onclick = () => { state.tag = (state.tag === t.tag ? "" : t.tag); renderTags(); onFilterChange(); };
    bar.appendChild(b);
  }
}

function toggleTagExpand() {
  const bar = document.getElementById("tagsBar");
  const btn = document.getElementById("tagExpand");
  const exp = bar.classList.toggle("expanded");
  btn.textContent = exp ? "Collapse" : "Expand";
}

function _computeFolderCounts(foldersArr) {
  const rec = {};
  const direct = {};
  for (const f of (foldersArr || [])) {
    const folder = (f.folder || "").trim();
    const parts = folder.split("/").filter(Boolean);
    const c = f.cnt || 0;
    if (parts.length) direct[parts.join("/")] = (direct[parts.join("/")] || 0) + c;
    for (let i = 1; i <= parts.length; i++) {
      const pref = parts.slice(0, i).join("/");
      rec[pref] = (rec[pref] || 0) + c;
    }
  }
  return { rec, direct };
}
function renderNavFolderPicker(totalCount, fromLevel=1) {
  const bSel = document.getElementById("fBucket");
  const gSel = document.getElementById("fGroup");
  const sSel = document.getElementById("fSubfolder");
  if (!bSel) return;
  const tree = state.folderTree || {};
  const incSubs = !!state.subfolders;
  const counts = incSubs ? (state.folderCounts || {}) : (state.folderDirectCounts || {});
  const curParts = (state.folder || "").split("/").filter(Boolean);
  const curB = curParts[0] || "";
  const curG = curParts.length >= 2 ? (curParts[0] + "/" + curParts[1]) : "";
  const curS = curParts.length >= 3 ? (curParts[0] + "/" + curParts[1] + "/" + curParts[2]) : "";

  if (fromLevel <= 1) {
    const buckets = Object.keys(tree).sort();
    bSel.innerHTML = `<option value="">All folders (${(totalCount || 0).toLocaleString()})</option>` +
      buckets.map(b => {
        const cnt = counts[b] || 0;
        const lbl = incSubs ? `${b} (${cnt.toLocaleString()})` : `${b} (${cnt.toLocaleString()} loose)`;
        return `<option value="${b}">${lbl}</option>`;
      }).join("");
    bSel.value = curB;
  }

  if (fromLevel <= 2) {
    if (curB && tree[curB]) {
      const l2Set = new Set();
      for (const full of tree[curB]) {
        const p = full.split("/");
        if (p.length >= 2) l2Set.add(p[0] + "/" + p[1]);
      }
      const l2List = [...l2Set].sort();
      if (l2List.length) {
        gSel.style.display = "";
        const topLbl = incSubs
          ? `All in ${curB} (${(counts[curB] || 0).toLocaleString()})`
          : `Loose in ${curB} (${(counts[curB] || 0).toLocaleString()})`;
        gSel.innerHTML = `<option value="">${topLbl}</option>` +
          l2List.map(g => `<option value="${g}">${g.split("/")[1]} (${(counts[g] || 0).toLocaleString()})</option>`).join("");
        gSel.value = curG;
      } else {
        gSel.style.display = "none"; gSel.value = "";
      }
    } else {
      gSel.style.display = "none"; gSel.value = "";
    }
  }

  if (fromLevel <= 3) {
    if (curG && tree[curB]) {
      const pref = curG + "/";
      const l3Set = new Set();
      for (const full of tree[curB]) {
        if (full.startsWith(pref)) {
          const rest = full.slice(pref.length).split("/")[0];
          if (rest) l3Set.add(pref + rest);
        }
      }
      const l3List = [...l3Set].sort();
      if (l3List.length) {
        sSel.style.display = "";
        const topLbl = incSubs
          ? `All in ${curG.split("/")[1]} (${(counts[curG] || 0).toLocaleString()})`
          : `Loose in ${curG.split("/")[1]} (${(counts[curG] || 0).toLocaleString()})`;
        sSel.innerHTML = `<option value="">${topLbl}</option>` +
          l3List.map(s => `<option value="${s}">${s.split("/")[2]} (${(counts[s] || 0).toLocaleString()})</option>`).join("");
        sSel.value = curS;
      } else {
        sSel.style.display = "none"; sSel.value = "";
      }
    } else {
      sSel.style.display = "none"; sSel.value = "";
    }
  }
}
function onNavBucketChange() {
  state.folder = document.getElementById("fBucket").value || "";
  renderNavFolderPicker(state.totalIndexed || 0, 2);
  onFilterChange();
}
function onNavGroupChange() {
  const b = document.getElementById("fBucket").value || "";
  const g = document.getElementById("fGroup").value || "";
  state.folder = g || b;
  renderNavFolderPicker(state.totalIndexed || 0, 3);
  onFilterChange();
}
function onNavSubChange() {
  const b = document.getElementById("fBucket").value || "";
  const g = document.getElementById("fGroup").value || "";
  const s = document.getElementById("fSubfolder").value || "";
  state.folder = s || g || b;
  onFilterChange();
}

async function loadStats() {
  const s = await (await fetch("/api/stats")).json();
  state.totalIndexed = s.total || 0;
  state.allTags = s.top_tags || [];
  state.folderTree = s.folder_tree || {};
  const fc = _computeFolderCounts(s.folders || []);
  state.folderCounts = fc.rec;
  state.folderDirectCounts = fc.direct;
  renderNavFolderPicker(state.totalIndexed, 1);
  const mModalOpen = document.getElementById("modal").classList.contains("open");
  const mBucketEl = document.getElementById("mBucket");
  if (!mModalOpen || mBucketEl.options.length <= 1) {
    mBucketEl.innerHTML = buildBucketOptions(state.folderTree);
    const saved = getLastRefileDest();
    if (saved) applyPickerDest(document.getElementById("mPicker"), saved, state.folderTree);
  }
  const bBucketEl = document.getElementById("bBucket");
  if (bBucketEl && bBucketEl.options.length <= 1) {
    bBucketEl.innerHTML = buildBucketOptions(state.folderTree);
  }
  updateToolHealthUI(s.tool_health || {});
  renderTags();
}

function updateToolHealthUI(h) {
  state.toolHealth = h || {};
  const embMiss = h.emb_missing || 0;
  const embStale = h.emb_stale || 0;
  const embDiff = embMiss + embStale;
  const embedBtn = document.getElementById("toolEmbedBtn");
  const embedSub = document.getElementById("toolEmbedSub");
  if (embedBtn && embedSub) {
    if (embDiff > 0) {
      embedBtn.classList.add("needs-run");
      embedBtn.title = `${embMiss} new/moved to embed, ${embStale} stale path(s) to prune`;
      embedSub.className = "tool-badge-warn";
      embedSub.textContent = `${embDiff} out of sync`;
    } else {
      embedBtn.classList.remove("needs-run");
      embedBtn.title = "CLIP embeddings are in sync with SQLite";
      embedSub.className = "sub";
      embedSub.textContent = "MPS";
    }
  }
  const dedupBtn = document.getElementById("toolDedupBtn");
  const dedupSub = document.getElementById("toolDedupSub");
  if (dedupBtn && dedupSub) {
    if (h.dedup_stale) {
      dedupBtn.classList.add("needs-run");
      dedupBtn.title = "Library changed since last duplicate scan";
      dedupSub.className = "tool-badge-warn";
      dedupSub.textContent = "stale";
    } else {
      dedupBtn.classList.remove("needs-run");
      dedupBtn.title = "Duplicate scan is up to date";
      dedupSub.className = "sub";
      dedupSub.textContent = "pHash";
    }
  }
  const vlmSub = document.getElementById("toolVlmSub");
  if (vlmSub) {
    const u = h.untagged || 0;
    vlmSub.textContent = u > 0 ? `${u.toLocaleString()} untagged` : "MLX";
  }
  const tBtn = document.getElementById("toolsBtn");
  if (tBtn && !tBtn.classList.contains("running-job")) {
    if (embDiff > 0) {
      tBtn.innerHTML = 'Tools <span class="tool-dot"></span>▾';
      tBtn.title = `CLIP embeddings out of sync (${embDiff} item${embDiff === 1 ? "" : "s"})`;
    } else {
      tBtn.textContent = "Tools ▾";
      tBtn.title = "";
    }
  }
}

const masonryState = { cols: [], heights: [], cards: [] };
function getMasonryColCount() {
  const w = (grid && grid.clientWidth) ? grid.clientWidth : window.innerWidth;
  if (w <= 560) return 2;
  if (w <= 880) return 3;
  if (w <= 1220) return 4;
  return 5;
}
function relayoutMasonryIfNeeded() {
  const n = getMasonryColCount();
  if (n === masonryState.cols.length || !masonryState.cards.length) return;
  const saved = masonryState.cards.slice();
  resetMasonry();
  for (const entry of saved) {
    let best = 0;
    for (let i = 1; i < masonryState.heights.length; i++) {
      if (masonryState.heights[i] < masonryState.heights[best]) best = i;
    }
    masonryState.cols[best].appendChild(entry.card);
    masonryState.heights[best] += entry.weight;
    masonryState.cards.push(entry);
  }
}
function toggleSidebar(force) {
  const sb = document.getElementById("sidebar");
  if (!sb) return;
  if (typeof force === "boolean") sb.classList.toggle("collapsed", !force);
  else sb.classList.toggle("collapsed");
  requestAnimationFrame(relayoutMasonryIfNeeded);
}
function resetMasonry() {
  const n = getMasonryColCount();
  grid.innerHTML = "";
  masonryState.cols = [];
  masonryState.heights = [];
  masonryState.cards = [];
  for (let i = 0; i < n; i++) {
    const col = document.createElement("div");
    col.className = "masonry-col";
    grid.appendChild(col);
    masonryState.cols.push(col);
    masonryState.heights.push(0);
  }
}
function appendToMasonry(card, item) {
  if (!masonryState.cols.length) resetMasonry();
  const ratio = (item && item.width && item.height) ? Math.min(2.5, Math.max(0.35, item.height / item.width)) : 1.0;
  const weight = ratio + 0.28;
  let best = 0;
  for (let i = 1; i < masonryState.heights.length; i++) {
    if (masonryState.heights[i] < masonryState.heights[best]) best = i;
  }
  masonryState.cols[best].appendChild(card);
  masonryState.heights[best] += weight;
  masonryState.cards.push({ card, weight });
}
let _masonryResizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(_masonryResizeTimer);
  _masonryResizeTimer = setTimeout(() => {
    const n = getMasonryColCount();
    if (n === masonryState.cols.length || !masonryState.cards.length) return;
    const saved = masonryState.cards.slice();
    resetMasonry();
    for (const entry of saved) {
      let best = 0;
      for (let i = 1; i < masonryState.heights.length; i++) {
        if (masonryState.heights[i] < masonryState.heights[best]) best = i;
      }
      masonryState.cols[best].appendChild(entry.card);
      masonryState.heights[best] += entry.weight;
      masonryState.cards.push(entry);
    }
  }, 150);
});

async function loadImages(reset=false) {
  if (!reset && (state.loading || (state.total > 0 && state.offset >= state.total))) return;
  const reqId = ++state.reqId;
  state.loading = true;
  if (reset) { state.offset = 0; state.total = 0; state.items = []; resetMasonry(); }
  moreBtn.textContent = "Loading...";
  try {
    const params = new URLSearchParams({
      q:state.q, mode:state.mode, folder:state.folder, subfolders:state.subfolders ? "1" : "0",
      tag:state.tag, similar_to:state.similarTo, sim_mode:state.similarTo ? state.simMode : "",
      min_sim:state.similarTo ? String(state.minSim) : "0",
      color:state.color, color_tol:state.color ? String(state.colorTol) : "0.16",
      chroma:state.chroma, lightness:state.lightness, aspect:state.aspect,
      sort:state.sort, seed:state.seed ? String(state.seed) : "0", limit:state.limit, offset:state.offset
    });
    const data = await (await fetch("/api/images?" + params)).json();
    if (reqId !== state.reqId) return;
    state.total = data.total;
    stat.textContent = `${Math.min(state.offset + data.items.length, data.total)} / ${data.total} shown`;
    updateSimBar();
    for (const item of data.items) {
      const idx = state.items.length;
      state.items.push(item);
      const c = document.createElement("div");
      c.className = "card";
      let subText = item.sim != null ? `${item.folder} · sim ${item.sim}` : (item.artist || item.folder);
      if (state.sort === "recent" && item.mtime) {
        const dt = new Date(item.mtime * 1000).toLocaleDateString(undefined, { month:"short", day:"numeric" });
        subText = `${dt} · ${item.folder}`;
      }
      const arStyle = (item.width && item.height) ? `style="aspect-ratio:${item.width}/${item.height};"` : "";
      c.innerHTML = `<img loading="lazy" ${arStyle} src="/thumbs/${item.thumb_name}" alt="" />
        <div class="meta">
          <div class="title">${item.title || item.filename}</div>
          <div class="sub">${subText}</div>
        </div>`;
      c.dataset.relPath = item.rel_path;
      c.dataset.idx = String(idx);
      if (selectedPaths.has(item.rel_path)) c.classList.add("selected");
      c.onclick = (e) => {
        if (e.altKey || e.metaKey || e.ctrlKey || e.shiftKey) {
          e.preventDefault();
          toggleCardSelect(c, item.rel_path, idx, e.shiftKey);
        } else {
          openModal(item, idx);
        }
      };
      appendToMasonry(c, item);
    }
    state.offset += data.items.length;
    const hasMore = data.items.length > 0 && state.offset < state.total;
    moreBtn.textContent = "Load more";
    moreBtn.style.display = hasMore ? "block" : "none";
    if (hasMore && moreBtn.getBoundingClientRect().top < window.innerHeight + 800) {
      queueMicrotask(() => loadImages(false));
    }
  } finally {
    if (reqId === state.reqId) state.loading = false;
  }
}

function encodeRelPath(rel) {
  return (rel || "").split("/").map(encodeURIComponent).join("/");
}
let _modalSeq = 0;
function openModal(item, idx = -1) {
  state.currentItem = item;
  state.currentIdx = idx >= 0 ? idx : state.items.findIndex(x => x.rel_path === item.rel_path);
  const seq = ++_modalSeq;
  const imgEl = document.getElementById("mImg");
  const pathEl = document.getElementById("mPath");
  const thumbUrl = item.thumb_name ? ("/thumbs/" + item.thumb_name) : "";
  const rawUrl = "/raw/" + encodeRelPath(item.rel_path);
  if (thumbUrl) imgEl.src = thumbUrl;
  pathEl.textContent = item.rel_path;
  const loader = new Image();
  loader.onload = () => { if (seq === _modalSeq) imgEl.src = rawUrl; };
  loader.onerror = () => {
    if (seq === _modalSeq) {
      if (thumbUrl) imgEl.src = thumbUrl;
      pathEl.textContent = item.rel_path + " (cached preview — full-res cloud-only)";
    }
  };
  loader.src = rawUrl;
  document.getElementById("mTitle").textContent = item.title || item.filename;
  document.getElementById("mArtist").textContent = [item.artist, item.medium, item.era, item.width ? `${item.width}×${item.height}` : ""].filter(Boolean).join(" · ");
  document.getElementById("mDesc").textContent = item.description || "(not yet tagged)";
  closeMetaEditor();
  const mp = document.getElementById("mPalette");
  if (mp) {
    mp.innerHTML = "";
    mp.style.display = "none";
    try {
      const pals = item.palette_json ? JSON.parse(item.palette_json) : [];
      if (pals.length) {
        mp.style.display = "flex";
        const left = document.createElement("div");
        left.style.cssText = "display:flex;align-items:center;gap:6px;";
        const lbl = document.createElement("span");
        lbl.className = "sub";
        lbl.textContent = "Palette";
        left.appendChild(lbl);
        for (const sw of pals) {
          const b = document.createElement("button");
          b.className = "modal-swatch";
          b.style.background = sw.hex;
          b.title = `Filter by ${sw.hex} (OKLab L=${sw.L}, CIE xy=${sw.x},${sw.y}, ${Math.round(sw.w*100)}%)`;
          b.onclick = () => { closeModal(); setColorFilter(sw.hex); };
          left.appendChild(b);
        }
        mp.appendChild(left);
        if (item.mean_L != null) {
          const statEl = document.createElement("span");
          statEl.className = "sub";
          statEl.style.fontFamily = "ui-monospace, monospace";
          statEl.style.fontSize = "10.5px";
          statEl.textContent = `L* ${Math.round(item.mean_L * 100)} · C ${(item.mean_C||0).toFixed(2)} · edge ${(item.complexity||0).toFixed(2)}`;
          mp.appendChild(statEl);
        }
      }
    } catch (e) {}
  }
  renderModalTags(item);
  const addInp = document.getElementById("mAddTagInput");
  if (addInp) addInp.value = "";
  const mPickerEl = document.getElementById("mPicker");
  const lastDest = getLastRefileDest();
  if (lastDest && state.folderTree) {
    applyPickerDest(mPickerEl, lastDest, state.folderTree);
  } else {
    document.getElementById("mBucket").value = "";
    const mg = document.getElementById("mGroup");
    mg.innerHTML = '<option value="">Group...</option>'; mg.disabled = true;
    const ms = document.getElementById("mSubfolder");
    ms.innerHTML = '<option value="">Subgroup...</option>'; ms.disabled = true;
  }
  document.getElementById("mPostHint").textContent = "";
  document.getElementById("postMenu").classList.remove("open");
  document.getElementById("modal").classList.add("open");
}
function updateSimBar() {
  const bar = document.getElementById("simBar");
  if (!state.similarTo) { bar.style.display = "none"; return; }
  bar.style.display = "inline-flex";
  const lbl = state.similarLabel || state.similarTo.split("/").pop();
  const modeLbl = state.simMode === "chromatic" ? "Palette"
    : (state.simMode === "blend" ? "Blend"
    : (state.mode === "visual" ? "CLIP" : "Tags"));
  document.getElementById("simChip").textContent = `More like (${modeLbl}): ${lbl} ×`;
  document.getElementById("simVal").textContent = state.minSim.toFixed(2);
  document.querySelectorAll("#simModePills .pill-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.val === state.simMode);
  });
}
function setSimMode(m) {
  state.simMode = m || "clip";
  if (state.simMode === "clip") {
    state.mode = "visual";
    document.getElementById("mode").value = "visual";
    state.minSim = 0.28;
  } else if (state.simMode === "chromatic") {
    state.minSim = 0.40;
  } else if (state.simMode === "blend") {
    state.minSim = 0.35;
  }
  document.getElementById("simSlider").value = String(state.minSim);
  updateSimBar();
  onFilterChange();
}
function clearSimilar() {
  state.similarTo = "";
  state.similarLabel = "";
  state.simMode = "clip";
  updateSimBar();
  onFilterChange();
}
async function moreLikeThis(simMode="clip") {
  if (!state.currentItem) return;
  state.similarTo = state.currentItem.rel_path;
  state.similarLabel = state.currentItem.title || state.currentItem.filename;
  state.simMode = simMode || "clip";
  state.mode = "visual";
  document.getElementById("mode").value = "visual";
  state.minSim = state.simMode === "chromatic" ? 0.40 : (state.simMode === "blend" ? 0.35 : 0.28);
  document.getElementById("simSlider").value = String(state.minSim);
  updateSimBar();
  closeModal();
  switchTab("gallery");
  window.scrollTo({ top: 0, behavior: "smooth" });
  loadImages(true);
}

async function refileFromModal() {
  const dest = resolvePickerDest(document.getElementById("mPicker"));
  if (!dest || !state.currentItem) return;
  const btn = document.getElementById("mMoveBtn");
  btn.disabled = true; btn.textContent = "Moving...";
  const r = await fetch("/api/relocate", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_path: state.currentItem.rel_path, dest_folder: dest }),
  });
  btn.disabled = false; btn.textContent = "Move";
  if (r.ok) {
    const res = await r.json();
    setLastRefileDest(dest);
    state.currentItem.rel_path = res.dst;
    document.getElementById("mPath").textContent = "Moved → " + res.dst;
    loadStats();
  } else {
    alert("Move failed: " + await r.text());
  }
}
function closeModal() { document.getElementById("modal").classList.remove("open"); }
function toggleHelp(force) {
  const hm = document.getElementById("helpModal");
  if (typeof force === "boolean") hm.classList.toggle("open", force);
  else hm.classList.toggle("open");
}
let _toolPollTimer = null;
function toggleToolsMenu(e) {
  if (e) e.stopPropagation();
  const m = document.getElementById("toolsMenu");
  const scopeLbl = state.folder ? `"${state.folder.split('/').pop()}"` : "All (.)";
  document.getElementById("toolIndexLbl").textContent = `Index ${scopeLbl}`;
  document.getElementById("toolHydrateLbl").textContent = state.folder ? `Hydrate & Index ${scopeLbl}` : "Hydrate & Index (pick folder)";
  document.getElementById("toolThumbsLbl").textContent = `Force Rebuild Thumbs (${scopeLbl})`;
  document.getElementById("toolStampXmpLbl").textContent = `Stamp Folder XMP (${scopeLbl})`;
  document.getElementById("toolRenameXmpLbl").textContent = `Rename Generic from XMP (${scopeLbl})`;
  if (!m.classList.contains("open")) loadStats();
  m.classList.toggle("open");
}
document.addEventListener("click", () => {
  const m = document.getElementById("toolsMenu");
  if (m) m.classList.remove("open");
  const pm = document.getElementById("postMenu");
  if (pm) pm.classList.remove("open");
});
function togglePostMenu(e) {
  if (e) e.stopPropagation();
  document.getElementById("postMenu").classList.toggle("open");
}
function buildPostDraft(item) {
  const title = (item.title || "").trim();
  const artist = (item.artist || "").trim();
  const era = (item.era || "").trim();
  let line = title || item.filename || "";
  if (artist && !line.toLowerCase().includes(artist.toLowerCase())) {
    line = line ? `${line} — ${artist}` : artist;
  }
  if (era) line += ` (${era})`;
  const tags = (item.keywords || "").split(",").map(x => x.trim()).filter(Boolean).slice(0, 6);
  const hashTags = tags.map(t => "#" + t.replace(/[^a-zA-Z0-9]+/g, "")).filter(t => t.length > 1).join(" ");
  return { caption: line, tags, hashTags };
}
async function postCurrentTo(target) {
  document.getElementById("postMenu").classList.remove("open");
  const item = state.currentItem;
  if (!item) return;
  const hint = document.getElementById("mPostHint");
  const { caption, tags, hashTags } = buildPostDraft(item);

  if (target === "copy_txt") {
    const full = hashTags ? `${caption}\n\n${hashTags}` : caption;
    await navigator.clipboard.writeText(full);
    hint.textContent = "Copied caption & tags to clipboard ✓";
    return;
  }

  const pngUrl = "/api/image_png?" + new URLSearchParams({
    rel_path: item.rel_path,
    thumb_name: item.thumb_name || "",
  });

  if (target === "share") {
    hint.textContent = "Preparing PNG...";
    const resp = await fetch(pngUrl);
    if (!resp.ok) { hint.textContent = ""; alert("Could not load image: " + await resp.text()); return; }
    const blob = await resp.blob();
    const baseName = (item.filename || "image").replace(/\\.[^.]+$/, "") + ".png";
    const file = new File([blob], baseName, { type: "image/png" });
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      try {
        await navigator.share({ files: [file], title: caption || baseName, text: caption });
        hint.textContent = "Shared ✓";
        return;
      } catch (e) {
        if (e && e.name === "AbortError") { hint.textContent = ""; return; }
      }
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = baseName;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    hint.textContent = "Downloaded PNG ✓";
    return;
  }

  let composeUrl = "";
  let composeName = "";
  if (target === "bluesky") {
    composeUrl = "https://bsky.app/intent/compose?text=" + encodeURIComponent(caption);
    composeName = "Bluesky";
  } else if (target === "tumblr") {
    const qp = new URLSearchParams();
    if (caption) qp.set("caption", caption);
    if (tags.length) qp.set("tags", tags.join(","));
    composeUrl = "https://www.tumblr.com/new/photo?" + qp.toString();
    composeName = "Tumblr";
  }

  hint.textContent = "Copying image to clipboard...";
  let copiedLocal = false;
  let usedThumb = false;
  let clipPromise = null;
  if (navigator.clipboard && window.ClipboardItem) {
    // Initiate ClipboardItem synchronously inside the click gesture
    const blobPromise = fetch(pngUrl).then(async r => {
      if (!r.ok) throw new Error(await r.text());
      usedThumb = r.headers.get("X-Used-Thumb") === "1";
      return r.blob();
    });
    clipPromise = navigator.clipboard.write([new ClipboardItem({ "image/png": blobPromise })]);
  }

  // Open compose tab synchronously inside the click gesture (before any await) so remote-latency fetches never trip popup blockers
  let popup = null;
  if (composeUrl) {
    popup = window.open(composeUrl, "_blank", "noopener");
  }

  if (clipPromise) {
    try {
      await clipPromise;
      copiedLocal = true;
    } catch (e) {
      copiedLocal = false;
    }
  }

  if (!copiedLocal) {
    // Fallback to server-side macOS clipboard copy (when running locally on Mac)
    const r = await fetch("/api/copy_image", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ rel_path: item.rel_path, thumb_name: item.thumb_name || "" }),
    });
    if (!r.ok) {
      hint.textContent = "";
      alert("Could not copy image: " + await r.text());
      return;
    }
    const res = await r.json();
    usedThumb = !!res.used_thumb;
  }
  const note = usedThumb ? " (cached preview)" : "";

  if (target === "copy_img") {
    hint.textContent = `Image copied to clipboard${note} — press ⌘V anywhere ✓`;
    return;
  }
  if (composeUrl) {
    const linkHtml = `<a href="${composeUrl}" target="_blank" rel="noopener" style="color:var(--accent);text-decoration:underline;margin-left:6px;">Open ${composeName} →</a>`;
    hint.innerHTML = `Image copied${note} — press ⌘V in ${composeName} to attach ✓` + (popup ? "" : linkHtml);
  }
}
function openToolsModal() {
  document.getElementById("toolsMenu").classList.remove("open");
  document.getElementById("toolsModal").classList.add("open");
  pollToolStatus();
}
function closeToolsModal() {
  document.getElementById("toolsModal").classList.remove("open");
}
async function runTool(action, forceThumbs=false) {
  document.getElementById("toolsMenu").classList.remove("open");
  const r = await fetch("/api/tools/run", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ action, folder: state.folder || ".", force_thumbs: forceThumbs }),
  });
  if (!r.ok) {
    alert(await r.text());
    openToolsModal();
    return;
  }
  document.getElementById("toolShowLogBtn").style.display = "flex";
  openToolsModal();
}
async function restartServer() {
  document.getElementById("toolsMenu").classList.remove("open");
  const btn = document.getElementById("toolsBtn");
  const r = await fetch("/api/tools/restart", { method: "POST" });
  if (!r.ok) {
    alert("Cannot restart: " + await r.text());
    return;
  }
  btn.textContent = "Restarting...";
  btn.className = "btn running-job";
  // Wait briefly for shutdown, then poll until new server is up and reload
  await new Promise(res => setTimeout(res, 600));
  for (let i = 0; i < 40; i++) {
    try {
      const ping = await fetch("/api/stats", { cache: "no-store" });
      if (ping.ok) { location.reload(); return; }
    } catch (e) {}
    await new Promise(res => setTimeout(res, 400));
  }
  btn.textContent = "Tools ▾";
  btn.className = "btn sec";
  alert("Server took too long to come back — try reloading manually.");
}

async function pollToolStatus() {
  clearTimeout(_toolPollTimer);
  const r = await fetch("/api/tools/status");
  if (!r.ok) return;
  const s = await r.json();
  const btn = document.getElementById("toolsBtn");
  const badge = document.getElementById("toolModalBadge");
  const pre = document.getElementById("toolLogPre");
  if (s.label) {
    document.getElementById("toolShowLogBtn").style.display = "flex";
    document.getElementById("toolModalTitle").textContent = s.label;
  }
  pre.textContent = s.log || "(starting...)";
  pre.scrollTop = pre.scrollHeight;
  if (s.running) {
    btn.textContent = "Tools ●";
    btn.className = "btn running-job";
    badge.textContent = `Running (since ${s.started_at})`;
    badge.style.color = "#6ea8fe";
    _toolPollTimer = setTimeout(pollToolStatus, 700);
  } else {
    btn.className = "btn sec";
    updateToolHealthUI(state.toolHealth || {});
    if (s.rc === 0) {
      badge.textContent = `Done ✓ (${s.finished_at})`;
      badge.style.color = "#7ee787";
      loadStats();
      if (activeTab === "dups") loadDups(true);
    } else if (s.rc != null) {
      badge.textContent = `Failed (rc=${s.rc})`;
      badge.style.color = "#ff8080";
    }
  }
}
function stepModal(delta) {
  if (!state.items.length || state.currentIdx < 0) return;
  const next = state.currentIdx + delta;
  if (next >= 0 && next < state.items.length) {
    openModal(state.items[next], next);
  }
}
function openLightbox() {
  if (!state.currentItem) return;
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lbImg");
  const rawUrl = "/raw/" + encodeRelPath(state.currentItem.rel_path);
  lb.classList.remove("actual");
  lbImg.src = rawUrl;
  document.getElementById("lbRawLink").href = rawUrl;
  document.getElementById("lbZoomBtn").textContent = "1:1 Actual";
  document.getElementById("lbDim").textContent = state.currentItem.width
    ? `${state.currentItem.width} × ${state.currentItem.height}`
    : "";
  lb.classList.add("open");
}
function closeLightbox() {
  const lb = document.getElementById("lightbox");
  lb.classList.remove("open", "actual");
}
function toggleLightboxZoom() {
  const lb = document.getElementById("lightbox");
  const isActual = lb.classList.toggle("actual");
  document.getElementById("lbZoomBtn").textContent = isActual ? "Fit Screen" : "1:1 Actual";
}
document.getElementById("modal").onclick = closeModal;
document.addEventListener("keydown", e => {
  const lbOpen = document.getElementById("lightbox").classList.contains("open");
  const helpOpen = document.getElementById("helpModal").classList.contains("open");
  const toolsOpen = document.getElementById("toolsModal").classList.contains("open");
  const modalOpen = document.getElementById("modal").classList.contains("open");
  const tag = (e.target && e.target.tagName) || "";
  const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

  if (e.key === "Escape") {
    e.preventDefault();
    if (lbOpen) { closeLightbox(); return; }
    const tm = document.getElementById("toolsMenu");
    const pm = document.getElementById("postMenu");
    const um = document.getElementById("upscaleMenu");
    if (tm && tm.classList.contains("open")) { tm.classList.remove("open"); return; }
    if (pm && pm.classList.contains("open")) { pm.classList.remove("open"); return; }
    if (um && um.classList.contains("open")) { um.classList.remove("open"); return; }
    if (toolsOpen) { closeToolsModal(); return; }
    if (helpOpen) { toggleHelp(false); return; }
    if (modalOpen) {
      const eb = document.getElementById("mEditBox");
      if (eb && eb.style.display !== "none") { closeMetaEditor(); return; }
      if (typing) e.target.blur();
      closeModal();
      return;
    }
    if (selectedPaths.size > 0 && !typing) { clearSelection(); return; }
    if (typing) { e.target.blur(); return; }
    return;
  }
  if (typing || e.metaKey || e.ctrlKey || e.altKey) return;

  if (e.key === "?") { e.preventDefault(); toggleHelp(); return; }
  if (helpOpen || toolsOpen) return;

  if (modalOpen) {
    const k = e.key.toLowerCase();
    if (e.key === "ArrowLeft" || k === "h") { e.preventDefault(); stepModal(-1); if (lbOpen) openLightbox(); }
    else if (e.key === "ArrowRight" || k === "l") { e.preventDefault(); stepModal(1); if (lbOpen) openLightbox(); }
    else if (k === "z" && state.currentItem) { e.preventDefault(); if (lbOpen) closeLightbox(); else openLightbox(); }
    else if (lbOpen) { return; }
    else if (k === "e" && state.currentItem) { e.preventDefault(); openMetaEditor(); }
    else if (k === "t" && state.currentItem) { e.preventDefault(); const inp = document.getElementById("mAddTagInput"); if (inp) { inp.focus(); inp.select(); } }
    else if (k === "r" && state.currentItem) { e.preventDefault(); renameCurrentItem(); }
    else if (k === "a" && state.currentItem) { e.preventDefault(); autoRenameCurrentItem(); }
    else if (k === "v" && state.currentItem) { e.preventDefault(); retagCurrentItem(); }
    else if (k === "c" && state.currentItem) { e.preventDefault(); copyCurrentPath(); }
    else if (k === "f" && state.currentItem) { e.preventDefault(); revealInFinder(state.currentItem.rel_path); }
    else if (k === "m" && state.currentItem) { e.preventDefault(); moreLikeThis(); }
    return;
  }

  if (e.key === "/") { e.preventDefault(); const qEl = document.getElementById("q"); qEl.focus(); qEl.select(); return; }
  if (e.key === "[") { e.preventDefault(); toggleSidebar(); return; }
  if (e.key === "1") { switchTab("gallery"); return; }
  if (e.key === "2") { switchTab("explore"); return; }
  if (e.key === "3") { switchTab("chromatic"); return; }
  if (e.key === "4") { switchTab("inbox"); return; }
  if (e.key === "5") { switchTab("dups"); return; }

  const k = e.key.toLowerCase();
  if (k === "b" && (activeTab === "gallery" || activeTab === "inbox" || activeTab === "dups")) {
    e.preventDefault(); brainstormBtn.click(); return;
  }
  if (k === "r" && (activeTab === "inbox" || activeTab === "dups")) {
    e.preventDefault(); document.getElementById("clearBtn").click(); return;
  }

  if (activeTab === "gallery") {
    if (k === "n") { e.preventDefault(); recentBtn.click(); }
    else if (k === "v") {
      e.preventDefault();
      const sel = document.getElementById("mode");
      sel.value = sel.value === "fts" ? "visual" : "fts";
      sel.dispatchEvent(new Event("change"));
    }
    else if (k === "t") { e.preventDefault(); toggleTagExpand(); }
    else if (k === "r") { e.preventDefault(); document.getElementById("clearBtn").click(); }
  }
});
async function revealInFinder(relPath) {
  const r = await fetch("/api/reveal?rel_path=" + encodeURIComponent(relPath), {method:"POST"});
  if (!r.ok) {
    alert("Show in Finder failed: " + await r.text());
  }
}
document.getElementById("mReveal").onclick = () => state.currentItem && revealInFinder(state.currentItem.rel_path);
async function copyCurrentPath() {
  if (!state.currentItem) return;
  try {
    await navigator.clipboard.writeText(state.currentItem.rel_path);
    const hint = document.getElementById("mPostHint");
    if (hint) hint.textContent = "Copied path: " + state.currentItem.rel_path + " ✓";
  } catch (e) {
    prompt("Copy relative path:", state.currentItem.rel_path);
  }
}

function renderModalTags(item) {
  const mt = document.getElementById("mTags");
  if (!mt) return;
  mt.innerHTML = "";
  for (const k of (item.keywords || "").split(",").map(x => x.trim()).filter(Boolean)) {
    const wrap = document.createElement("span");
    wrap.className = "chip";
    wrap.style.cssText = "display:inline-flex;align-items:center;gap:4px;padding:2px 6px 2px 9px;";
    const txt = document.createElement("span");
    txt.textContent = k;
    txt.style.cursor = "pointer";
    txt.onclick = () => { closeModal(); state.tag = k; loadStats(); loadImages(true); };
    const x = document.createElement("span");
    x.textContent = "×";
    x.title = `Remove tag "${k}"`;
    x.style.cssText = "cursor:pointer;opacity:.65;font-weight:700;padding:0 2px;";
    x.onclick = (e) => { e.stopPropagation(); removeTagFromCurrent(k); };
    wrap.appendChild(txt);
    wrap.appendChild(x);
    mt.appendChild(wrap);
  }
}

function openMetaEditor() {
  if (!state.currentItem) return;
  const box = document.getElementById("mEditBox");
  if (!box) return;
  document.getElementById("mEditTitle").value = state.currentItem.title || "";
  document.getElementById("mEditArtist").value = state.currentItem.artist || "";
  document.getElementById("mEditDesc").value = state.currentItem.description || "";
  box.style.display = "flex";
  document.getElementById("mEditTitle").focus();
}
function closeMetaEditor() {
  const box = document.getElementById("mEditBox");
  if (box) box.style.display = "none";
}
async function saveMetaEditor() {
  if (!state.currentItem) return;
  const title = document.getElementById("mEditTitle").value.trim();
  const artist = document.getElementById("mEditArtist").value.trim();
  const description = document.getElementById("mEditDesc").value.trim();
  const btn = document.getElementById("mSaveMetaBtn");
  btn.disabled = true; btn.textContent = "Saving...";
  const r = await fetch("/api/item/meta", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_path: state.currentItem.rel_path, title, artist, description }),
  });
  btn.disabled = false; btn.textContent = "Save Info";
  if (r.ok) {
    const res = await r.json();
    state.currentItem.title = res.title;
    state.currentItem.artist = res.artist;
    state.currentItem.description = res.description;
    document.getElementById("mTitle").textContent = res.title || state.currentItem.filename;
    document.getElementById("mArtist").textContent = [res.artist, state.currentItem.medium, state.currentItem.era, state.currentItem.width ? `${state.currentItem.width}×${state.currentItem.height}` : ""].filter(Boolean).join(" · ");
    document.getElementById("mDesc").textContent = res.description || "(not yet tagged)";
    // Also update the card title in the masonry wall if visible
    const cardEl = grid.querySelector(`.card[data-rel-path="${CSS.escape(state.currentItem.rel_path)}"]`);
    if (cardEl) {
      const tEl = cardEl.querySelector(".title");
      if (tEl) tEl.textContent = res.title || state.currentItem.filename;
    }
    closeMetaEditor();
    document.getElementById("mPostHint").textContent = "Saved title / artist / description to XMP ✓";
  } else {
    alert("Save failed: " + await r.text());
  }
}

let _addingTag = false;
async function addTagToCurrent() {
  const inp = document.getElementById("mAddTagInput");
  if (!inp || !state.currentItem || _addingTag) return;
  const val = inp.value.trim();
  if (!val) return;
  _addingTag = true;
  try {
    const r = await fetch("/api/item/tags", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ rel_path: state.currentItem.rel_path, add_tag: val }),
    });
    if (r.ok) {
      const res = await r.json();
      state.currentItem.keywords = res.keywords;
      inp.value = "";
      renderModalTags(state.currentItem);
      document.getElementById("mPostHint").textContent = `Added tag(s): ${val} ✓`;
      loadStats();
    } else {
      alert("Add tag failed: " + await r.text());
    }
  } finally {
    _addingTag = false;
    inp.focus();
  }
}

// --- Multi-select (Option / Cmd / Shift + Click) & Batch Actions ---
const selectedPaths = new Set();
let lastSelectedIdx = -1;
function updateBatchBar() {
  const bar = document.getElementById("batchBar");
  const cnt = document.getElementById("batchCount");
  if (!bar) return;
  if (selectedPaths.size > 0) {
    bar.style.display = "flex";
    cnt.textContent = `${selectedPaths.size} selected`;
  } else {
    bar.style.display = "none";
  }
}
function toggleCardSelect(cardEl, relPath, idx, isShift) {
  if (isShift && lastSelectedIdx >= 0 && idx >= 0) {
    const lo = Math.min(lastSelectedIdx, idx);
    const hi = Math.max(lastSelectedIdx, idx);
    for (let i = lo; i <= hi; i++) {
      const it = state.items[i];
      if (it) selectedPaths.add(it.rel_path);
    }
    for (const el of grid.querySelectorAll(".card")) {
      el.classList.toggle("selected", selectedPaths.has(el.dataset.relPath));
    }
  } else {
    if (selectedPaths.has(relPath)) {
      selectedPaths.delete(relPath);
      cardEl.classList.remove("selected");
    } else {
      selectedPaths.add(relPath);
      cardEl.classList.add("selected");
    }
    lastSelectedIdx = idx;
  }
  updateBatchBar();
}
function clearSelection() {
  selectedPaths.clear();
  lastSelectedIdx = -1;
  for (const el of grid.querySelectorAll(".card.selected")) el.classList.remove("selected");
  updateBatchBar();
}
async function batchAddTag() {
  const inp = document.getElementById("batchTagInput");
  const val = (inp && inp.value || "").trim();
  if (!val || selectedPaths.size === 0) return;
  const btn = document.getElementById("batchTagBtn");
  btn.disabled = true; btn.textContent = "Tagging...";
  const r = await fetch("/api/batch/tags", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_paths: [...selectedPaths], add_tag: val }),
  });
  btn.disabled = false; btn.textContent = "+ Tag All";
  if (r.ok) {
    const res = await r.json();
    // Update in-memory items so opening modal shows new tags right away
    for (const it of state.items) {
      if (selectedPaths.has(it.rel_path)) {
        const cur = (it.keywords || "").split(",").map(x => x.trim().toLowerCase()).filter(Boolean);
        for (const t of res.tags) if (!cur.includes(t)) cur.push(t);
        it.keywords = cur.join(", ");
      }
    }
    inp.value = "";
    inp.focus();
    document.getElementById("batchCount").textContent = `${selectedPaths.size} selected · tagged ✓`;
    loadStats();
  } else {
    alert("Batch tag failed: " + await r.text());
  }
}
async function batchMoveAll() {
  const dest = resolvePickerDest(document.getElementById("batchPicker"));
  if (!dest || selectedPaths.size === 0) return;
  const btn = document.getElementById("batchMoveBtn");
  btn.disabled = true; btn.textContent = "Moving...";
  const r = await fetch("/api/batch/relocate", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_paths: [...selectedPaths], dest_folder: dest }),
  });
  btn.disabled = false; btn.textContent = "Move All";
  if (r.ok) {
    const res = await r.json();
    setLastRefileDest(dest);
    clearSelection();
    loadStats();
    loadImages(true);
  } else {
    alert("Batch move failed: " + await r.text());
  }
}

async function removeTagFromCurrent(tag) {
  if (!state.currentItem) return;
  const r = await fetch("/api/item/tags", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_path: state.currentItem.rel_path, remove_tag: tag }),
  });
  if (r.ok) {
    const res = await r.json();
    state.currentItem.keywords = res.keywords;
    renderModalTags(state.currentItem);
    document.getElementById("mPostHint").textContent = `Removed tag "${tag}" ✓`;
    loadStats();
  }
}

async function renameCurrentItem() {
  if (!state.currentItem) return;
  const curName = state.currentItem.filename || state.currentItem.rel_path.split("/").pop();
  const curStem = curName.replace(/\\.[^.]+$/, "");
  const next = prompt("New filename (extension preserved automatically):", curStem);
  if (!next || !next.trim() || next.trim() === curStem) return;
  const btn = document.getElementById("mRenameBtn");
  btn.disabled = true; btn.textContent = "Renaming...";
  const r = await fetch("/api/item/rename", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_path: state.currentItem.rel_path, new_stem: next.trim() }),
  });
  btn.disabled = false; btn.textContent = "Rename";
  if (r.ok) {
    const res = await r.json();
    state.currentItem.rel_path = res.rel_path;
    state.currentItem.filename = res.filename;
    document.getElementById("mPath").textContent = res.rel_path;
    if (!state.currentItem.title) document.getElementById("mTitle").textContent = res.filename;
    document.getElementById("mPostHint").textContent = `Renamed → ${res.filename} ✓`;
    loadStats();
  } else {
    alert("Rename failed: " + await r.text());
  }
}

function makeSlugFromMeta(item) {
  const stop = new Set(["a","an","the","of","in","on","at","to","for","with","and","or","by","from","is","are","this","that"]);
  let cand = (item.title || "").trim();
  const artist = (item.artist || "").trim();
  if (cand && artist && !cand.toLowerCase().includes(artist.toLowerCase()) && (artist.length + cand.length) < 48) {
    cand = `${artist} ${cand}`;
  }
  if (!cand || cand.length < 3) {
    let d = (item.description || "").trim().split(/[.!?\\n]/)[0].trim();
    d = d.replace(/^(an?\\s+)?(image|photo|photograph|illustration|drawing|painting|picture|render|screenshot|diagram)\\s+(of|showing|depicting)\\s+/i, "");
    cand = d;
  }
  if (!cand) return "";
  const words = (cand.toLowerCase().match(/[a-z0-9]+/g) || []).slice(0, 6);
  while (words.length > 2 && stop.has(words[words.length - 1])) words.pop();
  return words.join("-").slice(0, 55).replace(/-+$/, "");
}

async function autoRenameCurrentItem() {
  if (!state.currentItem) return;
  const slug = makeSlugFromMeta(state.currentItem);
  if (!slug) {
    document.getElementById("mPostHint").textContent = "No title/description yet — press E to edit or V to tag first.";
    return;
  }
  const btn = document.getElementById("mAutoRenameBtn");
  btn.disabled = true; btn.textContent = "Renaming...";
  const r = await fetch("/api/item/rename", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_path: state.currentItem.rel_path, new_stem: slug }),
  });
  btn.disabled = false; btn.innerHTML = 'Auto-Rename<span class="kbd-mini">A</span>';
  if (r.ok) {
    const res = await r.json();
    const oldRel = state.currentItem.rel_path;
    state.currentItem.rel_path = res.rel_path;
    state.currentItem.filename = res.filename;
    document.getElementById("mPath").textContent = res.rel_path;
    const cardEl = grid.querySelector(`.card[data-rel-path="${CSS.escape(oldRel)}"]`);
    if (cardEl) cardEl.dataset.relPath = res.rel_path;
    document.getElementById("mPostHint").textContent = `Auto-renamed → ${res.filename} ✓`;
    loadStats();
  } else {
    alert("Auto-rename failed: " + await r.text());
  }
}

async function retagCurrentItem() {
  if (!state.currentItem) return;
  const hint = prompt("Optional hint for the VLM (e.g. 'Jack DeJohnette, jazz drummer') — leave blank for automatic:", "");
  if (hint === null) return;
  const btn = document.getElementById("mRetagBtn");
  btn.disabled = true; btn.textContent = "Tagging (VLM)...";
  document.getElementById("mPostHint").textContent = "Running local Qwen2.5-VL (~5–8s)...";
  const r = await fetch("/api/item/retag", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_path: state.currentItem.rel_path, hint: hint.trim() }),
  });
  btn.disabled = false; btn.textContent = "Re-tag (VLM)";
  if (r.ok) {
    const res = await r.json();
    state.currentItem.artist = res.artist;
    state.currentItem.title = res.title;
    state.currentItem.description = res.description;
    state.currentItem.medium = res.medium;
    state.currentItem.era = res.era;
    state.currentItem.keywords = res.keywords;
    document.getElementById("mTitle").textContent = res.title || state.currentItem.filename;
    document.getElementById("mArtist").textContent = [res.artist, res.medium, res.era, state.currentItem.width ? `${state.currentItem.width}×${state.currentItem.height}` : ""].filter(Boolean).join(" · ");
    document.getElementById("mDesc").textContent = res.description || "(not yet tagged)";
    renderModalTags(state.currentItem);
    document.getElementById("mPostHint").textContent = "Re-tagged with Qwen2.5-VL & written to XMP ✓";
    loadStats();
  } else {
    document.getElementById("mPostHint").textContent = "";
    alert("Re-tag failed: " + await r.text());
  }
}

function toggleUpscaleMenu(e) {
  e.stopPropagation();
  const um = document.getElementById("upscaleMenu");
  const pm = document.getElementById("postMenu");
  if (pm) pm.classList.remove("open");
  um.classList.toggle("open");
}
document.addEventListener("click", () => {
  const um = document.getElementById("upscaleMenu");
  if (um) um.classList.remove("open");
});

async function upscaleCurrentItem(model="art", scale=2) {
  if (!state.currentItem) return;
  const um = document.getElementById("upscaleMenu");
  if (um) um.classList.remove("open");
  const btn = document.getElementById("mUpscaleBtn");
  const origLbl = btn.textContent;
  btn.disabled = true; btn.textContent = `Upscaling ${scale}×...`;
  document.getElementById("mPostHint").textContent = `Running ${scale}× ${model === "anime" ? "RealESRGAN-anime" : "NMKD-Siax"} on MPS...`;
  try {
    const r = await fetch("/api/item/upscale", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ rel_path: state.currentItem.rel_path, model, scale }),
    });
    if (r.ok) {
      const res = await r.json();
      state.currentItem.width = res.new_w;
      state.currentItem.height = res.new_h;
      const bust = "?t=" + Date.now();
      document.getElementById("mImg").src = "/raw/" + encodeRelPath(state.currentItem.rel_path) + bust;
      document.getElementById("mArtist").textContent = [state.currentItem.artist, state.currentItem.medium, state.currentItem.era, `${res.new_w}×${res.new_h}`].filter(Boolean).join(" · ");
      const archNote = res.archived ? " (original archived)" : "";
      document.getElementById("mPostHint").textContent = `Upscaled ${res.old_w}×${res.old_h} → ${res.new_w}×${res.new_h} in ${res.elapsed_s}s${archNote} ✓`;
    } else {
      document.getElementById("mPostHint").textContent = "";
      alert("Upscale failed: " + await r.text());
    }
  } finally {
    btn.disabled = false; btn.textContent = origLbl;
  }
}

let activeTab = "gallery";
function onFilterChange() {
  if (activeTab === "explore") {
    exploreStart();
  } else if (activeTab === "chromatic") {
    loadChromatic();
  } else {
    loadImages(true);
  }
}

let timer;
document.getElementById("q").addEventListener("input", e => {
  clearTimeout(timer);
  timer = setTimeout(() => { state.q = e.target.value; onFilterChange(); }, 180);
});
document.getElementById("mode").addEventListener("change", e => {
  state.mode = e.target.value;
  if (state.similarTo) {
    // Adjust sensible default threshold when flipping between CLIP (~0.28) and Tag Jaccard (~0.10)
    state.minSim = state.mode === "visual" ? 0.28 : 0.10;
    document.getElementById("simSlider").value = String(state.minSim);
    updateSimBar();
    onFilterChange();
  } else if (state.q.trim()) {
    onFilterChange();
  }
});
let simTimer;
document.getElementById("simSlider").addEventListener("input", e => {
  state.minSim = parseFloat(e.target.value);
  document.getElementById("simVal").textContent = state.minSim.toFixed(2);
  clearTimeout(simTimer);
  simTimer = setTimeout(() => onFilterChange(), 120);
});
document.getElementById("subfolders").addEventListener("change", e => { state.subfolders = e.target.checked; renderNavFolderPicker(state.totalIndexed || 0, 1); onFilterChange(); });
document.getElementById("tagFilter").addEventListener("input", e => { state.tagFilter = e.target.value; renderTags(); });
document.getElementById("tagSort").addEventListener("change", e => { state.tagSort = e.target.value; renderTags(); });
const sortModeEl = document.getElementById("sortMode");
const stratifiedBtn = document.getElementById("stratifiedBtn");
if (sortModeEl) {
  sortModeEl.addEventListener("change", e => {
    state.sort = e.target.value;
    state.seed = 0;
    syncBrainstormBtn();
    switchTab("gallery");
    window.scrollTo({ top: 0, behavior: "smooth" });
    loadImages(true);
  });
}
const recentBtn = document.getElementById("recentBtn");
recentBtn.onclick = () => {
  state.sort = state.sort === "recent" ? "" : "recent";
  if (sortModeEl) sortModeEl.value = state.sort;
  if (state.sort === "recent") state.seed = 0;
  syncBrainstormBtn();
  switchTab("gallery");
  window.scrollTo({ top: 0, behavior: "smooth" });
  loadImages(true);
};
const brainstormBtn = document.getElementById("brainstormBtn");
function syncBrainstormBtn() {
  const isUniform =
    (activeTab === "gallery" && state.seed > 0 && state.sort !== "stratified") ||
    (activeTab === "inbox" && inboxState.seed > 0) ||
    (activeTab === "dups" && dupsState.seed > 0);
  const isStrat = activeTab === "gallery" && state.seed > 0 && state.sort === "stratified";
  brainstormBtn.className = isUniform ? "btn" : "btn sec";
  brainstormBtn.textContent = isUniform ? "Brainstorm ↻" : "Brainstorm";
  if (stratifiedBtn) {
    stratifiedBtn.className = isStrat ? "btn" : "btn sec";
    stratifiedBtn.textContent = isStrat ? "Stratified ↻" : "Stratified";
  }
}
if (stratifiedBtn) {
  stratifiedBtn.onclick = () => {
    state.sort = "stratified";
    if (sortModeEl) sortModeEl.value = "";
    state.seed = Math.floor(Math.random() * 2147483646) + 1;
    syncBrainstormBtn();
    switchTab("gallery");
    window.scrollTo({ top: 0, behavior: "smooth" });
    loadImages(true);
  };
}
brainstormBtn.onclick = () => {
  const newSeed = Math.floor(Math.random() * 2147483646) + 1;
  if (activeTab === "inbox") {
    inboxState.seed = newSeed;
    syncBrainstormBtn();
    window.scrollTo({ top: 0, behavior: "smooth" });
    loadInbox(true);
    return;
  }
  if (activeTab === "dups") {
    dupsState.seed = newSeed;
    syncBrainstormBtn();
    window.scrollTo({ top: 0, behavior: "smooth" });
    loadDups(true);
    return;
  }
  if (activeTab === "explore") {
    exploreStart();
    return;
  }
  state.sort = "";
  if (sortModeEl) sortModeEl.value = "";
  state.seed = newSeed;
  syncBrainstormBtn();
  window.scrollTo({ top: 0, behavior: "smooth" });
  loadImages(true);
};

// --- Perceptual & OKLab Color Controls ---
function hslToHex(h, s, l) {
  const a = s * Math.min(l, 1 - l);
  const f = n => {
    const k = (n + h / 30) % 12;
    const c = l - a * Math.max(Math.min(k - 3, 9 - k, 1), -1);
    return Math.round(255 * c).toString(16).padStart(2, "0");
  };
  return `#${f(0)}${f(8)}${f(4)}`;
}
function initColorCanvas() {
  const cv = document.getElementById("colorCanvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  for (let x = 0; x < W; x++) {
    const hue = (x / W) * 360;
    const grad = ctx.createLinearGradient(0, 0, 0, H);
    grad.addColorStop(0.0, `hsl(${hue}, 88%, 85%)`);
    grad.addColorStop(0.5, `hsl(${hue}, 88%, 50%)`);
    grad.addColorStop(1.0, `hsl(${hue}, 82%, 16%)`);
    ctx.fillStyle = grad;
    ctx.fillRect(x, 0, 1, H);
  }
  let dragging = false;
  const pickAt = (ev) => {
    const rect = cv.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
    const hue = rx * 360;
    const light = 0.85 - ry * 0.69;
    const hex = hslToHex(hue, 0.86, light);
    const ch = document.getElementById("colorCrosshair");
    if (ch) { ch.style.display = "block"; ch.style.left = (rx * 100) + "%"; ch.style.top = (ry * 100) + "%"; }
    setColorFilter(hex);
  };
  cv.addEventListener("pointerdown", e => { dragging = true; cv.setPointerCapture(e.pointerId); pickAt(e); });
  cv.addEventListener("pointermove", e => { if (dragging) pickAt(e); });
  cv.addEventListener("pointerup", () => { dragging = false; });
}
let _colorTimer = null;
function setColorFilter(hex) {
  state.color = hex;
  const badge = document.getElementById("colorActiveBadge");
  const dot = document.getElementById("colorActiveDot");
  const tolRow = document.getElementById("colorTolRow");
  const nat = document.getElementById("colorNative");
  if (badge) badge.style.display = "inline-flex";
  if (dot) dot.style.background = hex;
  if (tolRow) tolRow.style.display = "flex";
  if (nat) nat.value = hex;
  clearTimeout(_colorTimer);
  _colorTimer = setTimeout(() => { switchTab("gallery"); loadImages(true); }, 80);
}
function clearColorFilter() {
  state.color = "";
  const badge = document.getElementById("colorActiveBadge");
  const tolRow = document.getElementById("colorTolRow");
  const ch = document.getElementById("colorCrosshair");
  if (badge) badge.style.display = "none";
  if (tolRow) tolRow.style.display = "none";
  if (ch) ch.style.display = "none";
  onFilterChange();
}
const colorTolSlider = document.getElementById("colorTolSlider");
if (colorTolSlider) {
  colorTolSlider.addEventListener("input", e => {
    state.colorTol = parseFloat(e.target.value);
    document.getElementById("colorTolVal").textContent = state.colorTol.toFixed(2);
    clearTimeout(_colorTimer);
    _colorTimer = setTimeout(() => loadImages(true), 100);
  });
}
function setPerceptualPill(kind, val) {
  state[kind] = val;
  const map = { chroma: "chromaPills", lightness: "lightnessPills", aspect: "aspectPills" };
  const row = document.getElementById(map[kind]);
  if (row) {
    for (const b of row.querySelectorAll(".pill-btn")) {
      b.classList.toggle("active", b.dataset.val === val);
    }
  }
  switchTab("gallery");
  loadImages(true);
}
initColorCanvas();

document.getElementById("clearBtn").onclick = () => {
  if (activeTab === "inbox") {
    inboxState.seed = 0;
    syncBrainstormBtn();
    loadInbox(true);
    return;
  }
  if (activeTab === "dups") {
    dupsState.seed = 0;
    syncBrainstormBtn();
    loadDups(true);
    return;
  }
  state.q = ""; state.folder = ""; state.subfolders = true; state.tag = ""; state.tagFilter = "";
  state.similarTo = ""; state.similarLabel = ""; state.sort = ""; state.seed = 0;
  state.color = ""; state.chroma = ""; state.lightness = ""; state.aspect = "";
  if (sortModeEl) sortModeEl.value = "";
  const badge = document.getElementById("colorActiveBadge");
  const tolRow = document.getElementById("colorTolRow");
  const ch = document.getElementById("colorCrosshair");
  if (badge) badge.style.display = "none";
  if (tolRow) tolRow.style.display = "none";
  if (ch) ch.style.display = "none";
  for (const id of ["chromaPills", "lightnessPills", "aspectPills"]) {
    const row = document.getElementById(id);
    if (row) for (const b of row.querySelectorAll(".pill-btn")) b.classList.toggle("active", b.dataset.val === "");
  }
  updateSimBar();
  syncBrainstormBtn();
  document.getElementById("q").value = ""; document.getElementById("subfolders").checked = true; document.getElementById("tagFilter").value = "";
  renderNavFolderPicker(state.totalIndexed || 0);
  renderTags(); onFilterChange();
};
moreBtn.onclick = () => loadImages(false);
const infiniteScrollObserver = new IntersectionObserver(entries => {
  if (entries.some(e => e.isIntersecting) && moreBtn.style.display !== "none") {
    loadImages(false);
  }
}, { rootMargin: "800px 0px" });
infiniteScrollObserver.observe(moreBtn);

let inboxState = { offset: 0, limit: 12, total: 0, seed: 0, folderTree: {} };
let dupsState = { offset: 0, limit: 20, total: 0, seed: 0 };

function buildBucketOptions(tree) {
  return '<option value="">Bucket...</option>' + Object.keys(tree).sort().map(b => `<option value="${b}">${b}</option>`).join("");
}

function onPickerL1(l1Sel, tree) {
  const l2Sel = l1Sel.nextElementSibling;
  const l3Sel = l2Sel.nextElementSibling;
  const bucket = l1Sel.value;
  l3Sel.innerHTML = '<option value="">Subgroup...</option>';
  l3Sel.disabled = true;
  if (!bucket || !tree[bucket]) {
    l2Sel.innerHTML = '<option value="">Group...</option>';
    l2Sel.disabled = true;
    return;
  }
  const l2Set = new Set();
  for (const full of tree[bucket]) {
    const parts = full.split("/");
    if (parts.length >= 2) l2Set.add(parts[0] + "/" + parts[1]);
  }
  const l2List = [...l2Set].sort();
  if (!l2List.length) {
    l2Sel.innerHTML = `<option value="">(root: ${bucket})</option>`;
    l2Sel.disabled = true;
    return;
  }
  l2Sel.disabled = false;
  l2Sel.innerHTML = `<option value="">(root: ${bucket})</option>` + l2List.map(p => `<option value="${p}">${p.split("/")[1]}</option>`).join("");
}

function onPickerL2(l2Sel, tree) {
  const l1Sel = l2Sel.previousElementSibling;
  const l3Sel = l2Sel.nextElementSibling;
  const bucket = l1Sel.value;
  const group = l2Sel.value;
  if (!bucket || !group || !tree[bucket]) {
    l3Sel.innerHTML = '<option value="">Subgroup...</option>';
    l3Sel.disabled = true;
    return;
  }
  const prefix = group + "/";
  const l3Set = new Set();
  for (const full of tree[bucket]) {
    if (full.startsWith(prefix)) {
      const rest = full.slice(prefix.length).split("/")[0];
      if (rest) l3Set.add(prefix + rest);
    }
  }
  const l3List = [...l3Set].sort();
  if (!l3List.length) {
    l3Sel.innerHTML = '<option value="">(none)</option>';
    l3Sel.disabled = true;
    return;
  }
  l3Sel.disabled = false;
  l3Sel.innerHTML = `<option value="">(stay in ${group.split("/")[1]})</option>` + l3List.map(p => `<option value="${p}">${p.split("/")[2]}</option>`).join("");
}

function resolvePickerDest(container) {
  const sels = container.querySelectorAll("select");
  if (sels.length < 3) return "";
  return sels[2].value || sels[1].value || sels[0].value || "";
}
function getLastRefileDest() {
  try { return localStorage.getItem("pictures_last_refile_dest") || ""; } catch (e) { return ""; }
}
function setLastRefileDest(dest) {
  if (!dest) return;
  try { localStorage.setItem("pictures_last_refile_dest", dest); } catch (e) {}
}
function clearLastRefileDest() {
  try { localStorage.removeItem("pictures_last_refile_dest"); } catch (e) {}
}
function applyPickerDest(container, dest, tree) {
  if (!container || !dest || !tree) return;
  const sels = container.querySelectorAll("select");
  if (sels.length < 3) return;
  const parts = dest.split("/");
  if (!parts[0] || !tree[parts[0]]) return;
  sels[0].value = parts[0];
  onPickerL1(sels[0], tree);
  if (parts.length >= 2) {
    const l2 = parts[0] + "/" + parts[1];
    if ([...sels[1].options].some(o => o.value === l2)) {
      sels[1].value = l2;
      onPickerL2(sels[1], tree);
    }
  }
  if (parts.length >= 3) {
    const l3 = parts[0] + "/" + parts[1] + "/" + parts[2];
    if ([...sels[2].options].some(o => o.value === l3)) {
      sels[2].value = l3;
    }
  }
}
function switchTab(tab) {
  activeTab = tab;
  document.getElementById("galleryView").style.display = tab === "gallery" ? "block" : "none";
  document.getElementById("exploreView").style.display = tab === "explore" ? "block" : "none";
  document.getElementById("chromaticView").style.display = tab === "chromatic" ? "block" : "none";
  document.getElementById("inboxView").style.display = tab === "inbox" ? "block" : "none";
  document.getElementById("dupsView").style.display = tab === "dups" ? "block" : "none";
  const sb = document.getElementById("sidebar");
  if (sb) sb.style.display = (tab === "gallery" || tab === "explore" || tab === "chromatic") ? "" : "none";
  document.getElementById("tabGallery").className = tab === "gallery" ? "btn" : "btn sec";
  document.getElementById("tabExplore").className = tab === "explore" ? "btn" : "btn sec";
  document.getElementById("tabChromatic").className = tab === "chromatic" ? "btn" : "btn sec";
  document.getElementById("tabInbox").className = tab === "inbox" ? "btn" : "btn sec";
  document.getElementById("tabDups").className = tab === "dups" ? "btn" : "btn sec";
  if (tab === "explore") {
    const curKey = JSON.stringify({ q:state.q, mode:state.mode, folder:state.folder, subfolders:state.subfolders, tag:state.tag, similar_to:state.similarTo, min_sim:state.minSim });
    if (!exploreState.sessionId || exploreState.scopeKey !== curKey) exploreStart();
  }
  if (tab === "chromatic") {
    const curKey = JSON.stringify({ q:state.q, folder:state.folder, subfolders:state.subfolders, tag:state.tag, ex:document.getElementById("chromaExclMono")?.checked });
    if (!chromaState.loaded || chromaState.scopeKey !== curKey) loadChromatic();
    else renderChromaticCanvas();
  }
  if (tab === "inbox" && document.getElementById("inboxList").children.length === 0) loadInbox(true);
  if (tab === "dups" && document.getElementById("dupsList").children.length === 0) loadDups(true);
  syncBrainstormBtn();
}

let exploreState = { sessionId: null, scopeKey: "", busy: false, left: null, right: null, step: 0, poolSize: 0 };

function renderExplore(data) {
  exploreState.sessionId = data.session_id;
  exploreState.left = data.left;
  exploreState.right = data.right;
  exploreState.step = data.step;
  exploreState.poolSize = data.pool_size;

  document.getElementById("exploreError").style.display = "none";
  document.getElementById("exploreStage").style.display = "grid";

  const sc = data.scope || {};
  const parts = [];
  if (sc.similar_to) parts.push("More like: " + sc.similar_to.split("/").pop());
  if (sc.folder) parts.push(sc.folder + (sc.subfolders ? " (+subfolders)" : ""));
  if (sc.tag) parts.push("#" + sc.tag);
  if (sc.q) parts.push(`"${sc.q}"`);
  document.getElementById("exploreScope").textContent = `Scope: ${parts.length ? parts.join(" · ") : "All folders"} · ${data.pool_size.toLocaleString()} embedded images`;
  document.getElementById("exploreStepInfo").textContent = `Step ${data.step}`;
  document.getElementById("expSimLr").textContent = `L↔R sim: ${data.sim_lr}`;

  document.getElementById("exploreUndoBtn").disabled = !data.can_undo;
  document.getElementById("exploreGalleryBtn").disabled = data.step === 0;
  document.getElementById("exploreAnalyzeBtn").disabled = data.step === 0;
  document.getElementById("exploreSaveBtn").disabled = data.step === 0;

  document.getElementById("expLeftImg").src = data.left.thumb_name ? `/thumbs/${data.left.thumb_name}` : `/raw/${encodeURI(data.left.rel_path)}`;
  document.getElementById("expLeftTitle").textContent = data.left.title || data.left.filename;
  document.getElementById("expLeftSub").textContent = data.left.artist || data.left.folder;

  document.getElementById("expRightImg").src = data.right.thumb_name ? `/thumbs/${data.right.thumb_name}` : `/raw/${encodeURI(data.right.rel_path)}`;
  document.getElementById("expRightTitle").textContent = data.right.title || data.right.filename;
  document.getElementById("expRightSub").textContent = data.right.artist || data.right.folder;

  const strip = document.getElementById("exploreStrip");
  strip.innerHTML = data.history.length ? '<span class="sub" style="font-size:11px;flex-shrink:0;">Path:</span>' : '<span class="sub" style="font-size:11px;">Pick Left (A), Neither (S), or Right (D) to steer through CLIP space.</span>';
  for (const h of data.history) {
    const d = document.createElement("div");
    if (h.choice === "neither") {
      d.className = "traj-node neither";
      d.title = `Step ${h.step}: Neither (escape)`;
      d.textContent = `#${h.step} ↻`;
    } else {
      d.className = "traj-node";
      d.title = `Step ${h.step} (${h.choice}): ${h.title} — ${h.folder}`;
      d.innerHTML = `<img src="/thumbs/${h.thumb_name}" alt="" /><div class="sub" style="font-size:10px;">#${h.step} ${h.choice === "left" ? "L" : "R"}</div>`;
      d.onclick = () => openModal(h);
    }
    strip.appendChild(d);
  }
  strip.scrollLeft = strip.scrollWidth;
}

async function exploreStart() {
  if (exploreState.busy) return;
  exploreState.busy = true;
  const scope = { q:state.q, mode:state.mode, folder:state.folder, subfolders:state.subfolders, tag:state.tag, similar_to:state.similarTo, min_sim:state.similarTo ? state.minSim : 0 };
  exploreState.scopeKey = JSON.stringify(scope);
  document.getElementById("exploreAnalysis").style.display = "none";
  try {
    const r = await fetch("/api/explore/start", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(scope),
    });
    if (!r.ok) {
      const msg = await r.text();
      document.getElementById("exploreError").textContent = msg;
      document.getElementById("exploreError").style.display = "block";
      document.getElementById("exploreStage").style.display = "none";
      document.getElementById("exploreStrip").innerHTML = "";
      return;
    }
    renderExplore(await r.json());
  } finally {
    exploreState.busy = false;
  }
}

async function exploreStep(choice) {
  if (exploreState.busy || !exploreState.sessionId) return;
  exploreState.busy = true;
  try {
    const r = await fetch("/api/explore/step", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ session_id: exploreState.sessionId, choice }),
    });
    if (r.ok) renderExplore(await r.json());
  } finally {
    exploreState.busy = false;
  }
}

async function exploreUndo() {
  if (exploreState.busy || !exploreState.sessionId) return;
  exploreState.busy = true;
  try {
    const r = await fetch("/api/explore/undo", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ session_id: exploreState.sessionId }),
    });
    if (r.ok) renderExplore(await r.json());
  } finally {
    exploreState.busy = false;
  }
}

async function exploreToGallery() {
  if (!exploreState.sessionId || exploreState.step === 0) return;
  const r = await fetch("/api/explore/gallery", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ session_id: exploreState.sessionId, limit: 80 }),
  });
  if (!r.ok) return;
  const data = await r.json();
  switchTab("gallery");
  resetMasonry();
  stat.innerHTML = `2AFC Explore matches (${data.total} after ${data.steps} steps) — click Reset to clear`;
  for (const item of data.items) {
    const c = document.createElement("div");
    c.className = "card";
    const arStyle = (item.width && item.height) ? `style="aspect-ratio:${item.width}/${item.height};"` : "";
    c.innerHTML = `<img loading="lazy" ${arStyle} src="/thumbs/${item.thumb_name}" alt="" />
      <div class="meta">
        <div class="title">${item.title || item.filename}</div>
        <div class="sub">${item.folder} · sim ${item.sim}</div>
      </div>`;
    c.onclick = () => openModal(item);
    appendToMasonry(c, item);
  }
  state.reqId++;
  state.loading = false;
  moreBtn.style.display = "none";
}

async function exploreAnalyze() {
  if (!exploreState.sessionId) return;
  const r = await fetch("/api/explore/analyze", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ session_id: exploreState.sessionId }),
  });
  if (!r.ok) return;
  const a = await r.json();
  const panel = document.getElementById("exploreAnalysis");
  panel.style.display = "block";

  // Compute SVG bounds over bg_points + traj_points + u_point
  const allPts = (a.bg_points || []).slice();
  for (const p of (a.traj_points || [])) allPts.push([p.x, p.y]);
  if (a.u_point) allPts.push(a.u_point);
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of allPts) {
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  const padX = (maxX - minX) * 0.08 || 1, padY = (maxY - minY) * 0.08 || 1;
  minX -= padX; maxX += padX; minY -= padY; maxY += padY;
  const W = 560, H = 260;
  const sx = x => 16 + ((x - minX) / (maxX - minX)) * (W - 32);
  const sy = y => H - 16 - ((y - minY) / (maxY - minY)) * (H - 32);

  const bgCircles = (a.bg_points || []).map(([x, y]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="2" fill="#2c3543" />`).join("");
  const polyPts = (a.traj_points || []).map(p => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
  const trajNodes = (a.traj_points || []).map((p, i) => {
    const cx = sx(p.x).toFixed(1), cy = sy(p.y).toFixed(1);
    const col = i === 0 ? "#7ee787" : (i === a.traj_points.length - 1 ? "#ffb86c" : "#6ea8fe");
    return `<g><circle cx="${cx}" cy="${cy}" r="5" fill="${col}" stroke="#0b0d10" stroke-width="1.5"><title>#${p.step}: ${p.title} (${p.folder})</title></circle><text x="${(parseFloat(cx)+7).toFixed(1)}" y="${(parseFloat(cy)+3).toFixed(1)}" fill="#cfd6e0" font-size="9">${p.step}</text></g>`;
  }).join("");
  const uDot = a.u_point ? `<circle cx="${sx(a.u_point[0]).toFixed(1)}" cy="${sy(a.u_point[1]).toFixed(1)}" r="6" fill="none" stroke="#ff7b72" stroke-width="2"><title>Final preference vector u</title></circle>` : "";

  panel.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <strong style="font-size:13.5px;">Trajectory Analysis (2D PCA of CLIP Space — PC1 ${a.variance_explained[0]}%, PC2 ${a.variance_explained[1]}%)</strong>
      <button class="btn sec" style="padding:3px 8px;font-size:11px;" onclick="document.getElementById('exploreAnalysis').style.display='none'">Close</button>
    </div>
    <div class="analysis-grid">
      <div>
        <div class="metric-row"><span class="sub">Total trials</span><span>${a.total_steps}</span></div>
        <div class="metric-row"><span class="sub">Left / Right / Neither</span><span>${a.counts.left} / ${a.counts.right} / ${a.counts.neither}</span></div>
        <div class="metric-row"><span class="sub">Mean step-to-step sim</span><span>${a.mean_step_sim ?? "—"}</span></div>
        <div class="metric-row"><span class="sub">Path length (L2)</span><span>${a.path_length}</span></div>
        <div class="metric-row"><span class="sub">Net displacement</span><span>${a.net_displacement}</span></div>
        <div class="metric-row"><span class="sub">Straightness ratio</span><span>${a.straightness}</span></div>
        <div class="metric-row"><span class="sub">Mean sim to final u</span><span>${a.mean_u_sim ?? "—"}</span></div>
        <div class="sub" style="margin-top:8px;font-size:11px;">Green = start · Blue = steps · Orange = latest · Red ring = final steering vector u</div>
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:#090b0e;border-radius:8px;border:1px solid var(--border);">
        ${bgCircles}
        ${polyPts ? `<polyline points="${polyPts}" fill="none" stroke="#6ea8fe" stroke-width="1.8" stroke-opacity="0.85" />` : ""}
        ${trajNodes}
        ${uDot}
      </svg>
    </div>`;
}

async function exploreSave() {
  if (!exploreState.sessionId) return;
  const r = await fetch("/api/explore/save", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ session_id: exploreState.sessionId }),
  });
  if (r.ok) {
    const res = await r.json();
    const btn = document.getElementById("exploreSaveBtn");
    const prev = btn.textContent;
    btn.textContent = "Saved ✓";
    setTimeout(() => { btn.textContent = prev; }, 1800);
    document.getElementById("exploreStepInfo").textContent = `Step ${exploreState.step} · saved to ${res.saved}`;
  }
}

document.addEventListener("keydown", e => {
  if (activeTab !== "explore") return;
  if (document.getElementById("modal").classList.contains("open")) return;
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "a" || e.key === "ArrowLeft") { e.preventDefault(); exploreStep("left"); }
  else if (k === "s" || e.key === "ArrowDown") { e.preventDefault(); exploreStep("neither"); }
  else if (k === "d" || e.key === "ArrowRight") { e.preventDefault(); exploreStep("right"); }
  else if (k === "z" || e.key === "Backspace") { e.preventDefault(); exploreUndo(); }
  else if (k === "r") { e.preventDefault(); exploreStart(); }
  else if (k === "g") { e.preventDefault(); exploreToGallery(); }
});

function updateDupsIgnoredBtn(cnt) {
  const rb = document.getElementById("dupsResetIgnoredBtn");
  const rf = document.getElementById("dupsRefreshBtn");
  if (!rb) return;
  if (cnt > 0) {
    rb.style.display = "inline-block";
    rb.textContent = `Reset Ignored (${cnt})`;
    if (rf) rf.style.marginLeft = "0";
  } else {
    rb.style.display = "none";
    if (rf) rf.style.marginLeft = "auto";
  }
}

async function resetIgnoredDups() {
  if (!confirm("Reset all 'Not Duplicates' pairs so they can be reviewed again?")) return;
  const r = await fetch("/api/duplicates/ignore/reset", { method: "POST" });
  if (r.ok) {
    updateDupsIgnoredBtn(0);
    loadDups(true);
  }
}

async function loadDups(reset=false) {
  const list = document.getElementById("dupsList");
  const st = document.getElementById("dupsStat");
  if (reset) { dupsState.offset = 0; list.innerHTML = ""; }
  st.textContent = "Loading near-duplicate clusters...";
  const data = await (await fetch(`/api/duplicates?limit=${dupsState.limit}&offset=${dupsState.offset}&seed=${dupsState.seed || 0}`)).json();
  dupsState.total = data.total;
  updateDupsIgnoredBtn(data.ignored_pairs || 0);
  st.textContent = `${data.total} near-duplicate clusters remaining (showing ${Math.min(dupsState.offset + data.clusters.length, data.total)})`;

  for (const c of data.clusters) {
    const card = document.createElement("div");
    card.className = "dup-card";
    card.style.cssText = "background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px;";

    const hdr = document.createElement("div");
    hdr.style.cssText = "display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px;flex-wrap:wrap;";
    const info = document.createElement("span");
    info.className = "sub";
    info.innerHTML = `pHash dist: <b>${c.phash_dist}</b> · CLIP sim: <b>${c.clip_sim}</b> · ${c.items.length} images` +
      (c.items.length > 2 ? ' <span style="color:#ffb86c">(multi-item cluster — drop individual copies below)</span>' : '');
    const skipBtn = document.createElement("button");
    skipBtn.className = "btn sec";
    skipBtn.style.cssText = "padding:4px 10px;font-size:11.5px;";
    skipBtn.textContent = "Not Duplicates (Keep All)";
    skipBtn.addEventListener("click", async () => {
      const paths = [...gridEl.querySelectorAll(".dup-tile")].map(t => t.dataset.relPath).filter(Boolean);
      if (paths.length < 2) { card.remove(); return; }
      skipBtn.disabled = true;
      skipBtn.textContent = "Saving...";
      const r = await fetch("/api/duplicates/ignore", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ paths }),
      });
      if (r.ok) {
        const res = await r.json();
        updateDupsIgnoredBtn(res.ignored_pairs || 0);
        dupsState.offset = Math.max(0, dupsState.offset - 1);
        dupsState.total = Math.max(0, dupsState.total - 1);
        st.textContent = `${dupsState.total} near-duplicate clusters remaining (showing ${Math.min(dupsState.offset, dupsState.total)})`;
        card.style.opacity = "0.4";
        card.innerHTML = `<div style="font-size:12.5px;color:#8ec5ff;">Marked <b>Not Duplicates</b> (kept all ${paths.length} — won't show again)</div>`;
      } else {
        alert("Failed to ignore: " + await r.text());
        skipBtn.disabled = false;
        skipBtn.textContent = "Not Duplicates (Keep All)";
      }
    });
    hdr.appendChild(info);
    hdr.appendChild(skipBtn);
    card.appendChild(hdr);

    const gridEl = document.createElement("div");
    gridEl.style.cssText = "display:grid;grid-template-columns:repeat(auto-fill, minmax(230px, 1fr));gap:10px;";

    const isSimplePair = c.items.length === 2;
    c.items.forEach((it, idx) => {
      const tile = document.createElement("div");
      tile.className = "dup-tile";
      tile.dataset.relPath = it.rel_path;
      tile.style.cssText = `background:#14171d;border:1px solid ${idx===0?'#3b6b4b':'var(--border)'};border-radius:8px;padding:8px;display:flex;flex-direction:column;gap:5px;`;

      const img = document.createElement("img");
      img.src = "/thumbs/" + it.thumb_name;
      img.style.cssText = "width:100%;height:170px;object-fit:contain;background:#090b0e;border-radius:6px;cursor:pointer;";
      img.addEventListener("click", () => openModal(it));
      tile.appendChild(img);

      const sz = it.size_bytes >= 1048576 ? (it.size_bytes/1048576).toFixed(2) + " MiB" : Math.round((it.size_bytes||0)/1024) + " KiB";
      const meta = document.createElement("div");
      meta.style.cssText = "font-size:11.5px;display:flex;justify-content:space-between;";
      meta.innerHTML = `<span><b>${it.width||'?'}×${it.height||'?'}</b> · ${sz}</span>${idx===0?'<span style="color:#7ee787;font-weight:600;">★ Largest</span>':''}`;
      tile.appendChild(meta);

      const pathDiv = document.createElement("div");
      pathDiv.className = "sub";
      pathDiv.style.cssText = "white-space:normal;word-break:break-all;font-size:11px;";
      pathDiv.textContent = it.rel_path;
      tile.appendChild(pathDiv);

      const btnRow = document.createElement("div");
      btnRow.style.cssText = "display:flex;gap:6px;margin-top:auto;";

      // Individual drop button (safe for A, A', B, B' clusters!)
      const dropBtn = document.createElement("button");
      dropBtn.className = "btn sec";
      dropBtn.style.cssText = "flex:1;color:#ff8080;font-size:11.5px;padding:6px 8px;";
      dropBtn.textContent = "Drop This Copy";
      dropBtn.addEventListener("click", async () => {
        dropBtn.disabled = true;
        dropBtn.textContent = "Dropping...";
        const r = await fetch("/api/duplicates/resolve", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({ keep: "", remove: [it.rel_path] }),
        });
        if (r.ok) {
          tile.remove();
          if (gridEl.querySelectorAll(".dup-tile").length <= 1) {
            dupsState.offset = Math.max(0, dupsState.offset - 1);
            dupsState.total = Math.max(0, dupsState.total - 1);
            st.textContent = `${dupsState.total} near-duplicate clusters remaining (showing ${Math.min(dupsState.offset, dupsState.total)})`;
            card.style.opacity = "0.4";
            card.innerHTML = `<div style="font-size:12.5px;color:#7ee787;">Cluster resolved (moved duplicate to <b>_Inbox/_Duplicates/</b>)</div>`;
          }
        } else {
          alert("Drop failed: " + await r.text());
          dropBtn.disabled = false;
          dropBtn.textContent = "Drop This Copy";
        }
      });
      btnRow.appendChild(dropBtn);

      // Only show "Keep Only This" on clean 2-item pairs
      if (isSimplePair) {
        const otherPath = c.items[1 - idx].rel_path;
        const keepBtn = document.createElement("button");
        keepBtn.className = idx === 0 ? "btn" : "btn sec";
        keepBtn.style.cssText = "flex:1;font-size:11.5px;padding:6px 8px;";
        keepBtn.textContent = "Keep Only This";
        keepBtn.addEventListener("click", async () => {
          keepBtn.disabled = true;
          const r = await fetch("/api/duplicates/resolve", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ keep: it.rel_path, remove: [otherPath] }),
          });
          if (r.ok) {
            dupsState.offset = Math.max(0, dupsState.offset - 1);
            dupsState.total = Math.max(0, dupsState.total - 1);
            st.textContent = `${dupsState.total} near-duplicate clusters remaining (showing ${Math.min(dupsState.offset, dupsState.total)})`;
            card.style.opacity = "0.4";
            card.innerHTML = `<div style="font-size:12.5px;color:#7ee787;">Kept <b>${it.rel_path}</b> · Moved other copy to <b>_Inbox/_Duplicates/</b></div>`;
          } else {
            alert("Failed: " + await r.text());
            keepBtn.disabled = false;
          }
        });
        btnRow.appendChild(keepBtn);
      }

      tile.appendChild(btnRow);
      gridEl.appendChild(tile);
    });

    card.appendChild(gridEl);
    list.appendChild(card);
  }
  dupsState.offset += data.clusters.length;
  document.getElementById("dupsMoreBtn").style.display = dupsState.offset < dupsState.total ? "block" : "none";
}

async function loadInbox(reset=false) {
  const list = document.getElementById("inboxList");
  const st = document.getElementById("inboxStat");
  if (reset) { inboxState.offset = 0; list.innerHTML = ""; }
  st.textContent = "Hydrating & scoring _Inbox batch with CLIP...";
  const data = await (await fetch(`/api/inbox?limit=${inboxState.limit}&offset=${inboxState.offset}&seed=${inboxState.seed || 0}`)).json();
  inboxState.total = data.total;
  inboxState.folderTree = data.folder_tree || {};
  const nonBar = document.getElementById("inboxNonImgBar");
  if (nonBar) {
    const nt = data.non_image_total || 0;
    if (nt > 0) {
      const breakdown = (data.non_image_counts || []).map(([ext, cnt]) => `${ext} (${cnt})`).join(", ");
      nonBar.style.display = "flex";
      nonBar.innerHTML = `<span><b>${nt}</b> non-image file${nt === 1 ? "" : "s"} in <code>_Inbox</code> (not auto-filed): ${breakdown}</span>` +
        `<button class="btn sec" style="margin-left:auto;padding:3px 9px;font-size:11.5px;" onclick="revealInFinder('_Inbox')">Show _Inbox in Finder</button>`;
    } else {
      nonBar.style.display = "none";
    }
  }
  const bucketOpts = buildBucketOptions(inboxState.folderTree);
  for (const item of data.items) {
    const row = document.createElement("div");
    row.className = "inbox-card";
    const relJson = JSON.stringify(item.rel_path).replace(/"/g, '&quot;');
    const sugRows = (item.suggestions || []).map(s => {
      const exHtml = (s.examples || []).map(ex =>
        `<img class="inbox-ex-thumb" src="/thumbs/${ex.thumb_name}" title="${ex.rel_path} (sim ${ex.sim})" />`
      ).join("");
      const badge = s.via ? `<span class="inbox-badge">${s.via}</span>` : "";
      const simNote = s.best_sim ? `fit ${s.score.toFixed(2)} · best match ${s.best_sim.toFixed(2)}` : `fit ${s.score.toFixed(2)}`;
      return `<button class="inbox-sug" onclick="fileInboxItem(this, ${relJson}, ${JSON.stringify(s.folder).replace(/"/g,'&quot;')})">
        <div class="inbox-ex-pair">${exHtml}</div>
        <div style="min-width:0;">
          <div style="font-size:13px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${s.folder}${badge}</div>
          <div class="sub" style="margin-top:2px;">${simNote}</div>
        </div>
        <span class="inbox-move-pill">Move →</span>
      </button>`;
    }).join("");
    const parentSub = item.rel_path.split("/").slice(0, -1).join("/");
    row.innerHTML = `
      <div>
        <img src="/raw/${encodeURI(item.rel_path)}" title="Click to open full-res in new tab" onclick="window.open('/raw/${encodeURI(item.rel_path)}','_blank')" style="width:100%;max-height:220px;object-fit:contain;border-radius:8px;background:#090b0e;cursor:pointer;" />
        <div class="sub" style="margin-top:6px;white-space:normal;word-break:break-all;color:var(--text);">${item.filename}</div>
        <div class="sub">${parentSub}${item.width ? ' · ' + item.width + '×' + item.height : ''}</div>
      </div>
      <div style="display:flex;flex-direction:column;gap:6px;">
        ${sugRows || '<div class="sub">No suggestions</div>'}
        <div style="display:flex;gap:6px;margin-top:4px;flex-wrap:wrap;align-items:center;">
          <select style="width:130px;" onchange="onPickerL1(this, inboxState.folderTree)">${bucketOpts}</select>
          <select style="width:155px;" onchange="onPickerL2(this, inboxState.folderTree)" disabled><option value="">Group...</option></select>
          <select style="flex:1;min-width:140px;" disabled><option value="">Subgroup...</option></select>
          <button class="btn sec" onclick="const d=resolvePickerDest(this.parentElement); if(d) fileInboxItem(this, ${relJson}, d)">Move</button>
          <button class="btn sec" onclick="revealInFinder(${relJson})">Finder</button>
          <button class="btn sec" style="color:#ff8080" onclick="fileInboxItem(this, ${relJson}, '_Inbox/_Trash')">Trash</button>
        </div>
      </div>`;
    list.appendChild(row);
  }
  inboxState.offset += data.items.length;
  st.textContent = `${inboxState.total} images waiting in _Inbox (showing ${Math.min(inboxState.offset, inboxState.total)})`;
  document.getElementById("inboxMoreBtn").style.display = inboxState.offset < inboxState.total ? "block" : "none";
}

async function fileInboxItem(btn, relPath, destFolder) {
  const card = btn.closest(".inbox-card");
  btn.disabled = true;
  const r = await fetch("/api/inbox/move", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_path: relPath, dest_folder: destFolder }),
  });
  if (r.ok) {
    const res = await r.json();
    inboxState.offset = Math.max(0, inboxState.offset - 1);
    inboxState.total = Math.max(0, inboxState.total - 1);
    const st = document.getElementById("inboxStat");
    if (st) st.textContent = `${inboxState.total} images waiting in _Inbox (showing ${Math.min(inboxState.offset, inboxState.total)})`;
    card.style.opacity = "0.4";
    card.innerHTML = `<div style="grid-column:1/-1;font-size:13px;color:#7ee787;"><b>${res.status || 'Moved'}</b>: ${relPath} → <b>${res.dst}</b></div>`;
    if (destFolder !== "_Inbox/_Trash") loadStats();
  } else {
    alert("Move failed: " + await r.text());
    btn.disabled = false;
  }
}

// === Chromaticity Plot (CIE 1931 xy / OKLab a-b / OKLCH Hue x L) ===
const CIE_LOCUS = [
  [0.1741,0.0050],[0.1740,0.0050],[0.1738,0.0049],[0.1733,0.0048],[0.1726,0.0048],
  [0.1714,0.0051],[0.1689,0.0069],[0.1644,0.0109],[0.1566,0.0177],[0.1440,0.0297],
  [0.1241,0.0578],[0.0913,0.1327],[0.0454,0.2950],[0.0082,0.5384],[0.0139,0.7502],
  [0.0743,0.8338],[0.1547,0.8059],[0.2296,0.7543],[0.3016,0.6923],[0.3731,0.6245],
  [0.4441,0.5547],[0.5125,0.4866],[0.5752,0.4242],[0.6270,0.3725],[0.6658,0.3340],
  [0.6915,0.3083],[0.7079,0.2920],[0.7190,0.2809],[0.7260,0.2740],[0.7300,0.2700],
  [0.7347,0.2653]
];
const chromaState = {
  loaded: false,
  scopeKey: "",
  proj: "cie_xy",
  points: [],
  total: 0,
  pick: null,
  pickHex: null,
  hoverIdx: -1,
};

function setChromaProj(p) {
  chromaState.proj = p;
  chromaState.pick = null;
  document.querySelectorAll("#chromaProjPills .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.val === p));
  renderChromaticCanvas();
}

async function loadChromatic() {
  const excl = document.getElementById("chromaExclMono")?.checked ?? true;
  const st = document.getElementById("chromaStat");
  st.textContent = "Loading colorimetric coordinates...";
  const params = new URLSearchParams({
    folder: state.folder, subfolders: state.subfolders ? "1" : "0",
    tag: state.tag, q: state.q, exclude_mono: excl ? "1" : "0", max_pts: "14000"
  });
  chromaState.scopeKey = JSON.stringify({ q:state.q, folder:state.folder, subfolders:state.subfolders, tag:state.tag, ex:excl });
  try {
    const data = await (await fetch("/api/chromatic?" + params)).json();
    chromaState.points = data.points || [];
    chromaState.total = data.total || 0;
    chromaState.loaded = true;
    const scopeLbl = [state.folder || "All folders", state.tag ? "#" + state.tag : "", state.q ? `"${state.q}"` : ""].filter(Boolean).join(" · ");
    st.textContent = `${chromaState.points.length.toLocaleString()} of ${chromaState.total.toLocaleString()} plotted (${scopeLbl})`;
    renderChromaticCanvas();
    if (chromaState.pick) updateChromaNearest(chromaState.pick.u, chromaState.pick.v);
  } catch (e) {
    st.textContent = "Failed to load chromatic data: " + e;
  }
}

function _chromaBounds(proj) {
  if (proj === "cie_xy") return { uMin: 0.0, uMax: 0.78, vMin: 0.0, vMax: 0.86 };
  if (proj === "oklab_ab") return { uMin: -0.28, uMax: 0.30, vMin: -0.32, vMax: 0.26 };
  return { uMin: 0, uMax: 360, vMin: 0.0, vMax: 1.0 }; // oklch_hl
}
function _ptUV(pt, proj) {
  if (proj === "cie_xy") return [pt.x, pt.y];
  if (proj === "oklab_ab") return [pt.a, pt.b];
  return [pt.H, pt.L];
}

function renderChromaticCanvas() {
  const cv = document.getElementById("chromaCanvas");
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth || 600;
  const H = cv.clientHeight || 540;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0b0e14";
  ctx.fillRect(0, 0, W, H);

  const pad = { l: 42, r: 18, t: 18, b: 34 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const proj = chromaState.proj;
  const B = _chromaBounds(proj);
  const toX = u => pad.l + ((u - B.uMin) / (B.uMax - B.uMin)) * pw;
  const toY = v => pad.t + ph - ((v - B.vMin) / (B.vMax - B.vMin)) * ph;

  // Grid + guides
  ctx.strokeStyle = "#1c222d";
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.fillStyle = "#6c7686";

  if (proj === "cie_xy") {
    for (let g = 0.1; g <= 0.8; g += 0.1) {
      const gx = toX(g), gy = toY(g);
      ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
      ctx.fillText(g.toFixed(1), gx - 8, H - 14);
      ctx.fillText(g.toFixed(1), 10, gy + 3);
    }
    // Spectral locus horseshoe
    ctx.beginPath();
    CIE_LOCUS.forEach(([lx, ly], idx) => {
      if (idx === 0) ctx.moveTo(toX(lx), toY(ly));
      else ctx.lineTo(toX(lx), toY(ly));
    });
    ctx.closePath();
    ctx.fillStyle = "rgba(255,255,255,0.025)";
    ctx.fill();
    ctx.strokeStyle = "#3a4559";
    ctx.lineWidth = 1.4;
    ctx.stroke();

    // sRGB gamut triangle
    const srgb = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];
    ctx.beginPath();
    ctx.moveTo(toX(srgb[0][0]), toY(srgb[0][1]));
    ctx.lineTo(toX(srgb[1][0]), toY(srgb[1][1]));
    ctx.lineTo(toX(srgb[2][0]), toY(srgb[2][1]));
    ctx.closePath();
    ctx.strokeStyle = "rgba(110,168,254,0.45)";
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    // D65 whitepoint
    const wx = toX(0.3127), wy = toY(0.3290);
    ctx.strokeStyle = "rgba(255,255,255,0.5)";
    ctx.beginPath(); ctx.moveTo(wx - 5, wy); ctx.lineTo(wx + 5, wy); ctx.moveTo(wx, wy - 5); ctx.lineTo(wx, wy + 5); ctx.stroke();
    ctx.fillStyle = "#9aa4b2";
    ctx.fillText("D65", wx + 6, wy - 4);
    ctx.fillText("CIE x", W / 2 - 14, H - 4);
    ctx.fillText("y", 14, pad.t + 8);
  } else if (proj === "oklab_ab") {
    const ox = toX(0), oy = toY(0);
    ctx.strokeStyle = "#252c3a";
    ctx.beginPath(); ctx.moveTo(ox, pad.t); ctx.lineTo(ox, pad.t + ph); ctx.moveTo(pad.l, oy); ctx.lineTo(pad.l + pw, oy); ctx.stroke();
    for (const r of [0.05, 0.10, 0.15, 0.20, 0.25]) {
      const rx = (r / (B.uMax - B.uMin)) * pw;
      const ry = (r / (B.vMax - B.vMin)) * ph;
      ctx.beginPath();
      ctx.ellipse(ox, oy, rx, ry, 0, 0, Math.PI * 2);
      ctx.strokeStyle = "#1f2633";
      ctx.stroke();
      ctx.fillStyle = "#6c7686";
      ctx.fillText(`C=${r.toFixed(2)}`, ox + rx - 14, oy - 3);
    }
    ctx.fillStyle = "#9aa4b2";
    ctx.fillText("OKLab a (-green ↔ +red)", W / 2 - 60, H - 8);
    ctx.fillText("+b", ox + 5, pad.t + 12);
    ctx.fillText("-b", ox + 5, pad.t + ph - 6);
  } else {
    // OKLCH Hue x Lightness
    for (let h = 0; h <= 360; h += 60) {
      const gx = toX(h);
      ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
      ctx.fillText(h + "°", gx - 8, H - 14);
    }
    for (let lv = 0.2; lv <= 0.85; lv += 0.2) {
      const gy = toY(lv);
      ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(pad.l + pw, gy); ctx.stroke();
      ctx.fillText(lv.toFixed(1), 10, gy + 3);
    }
    // Hue rainbow bar along bottom
    for (let px = 0; px < pw; px += 2) {
      const h = (px / pw) * 360;
      ctx.fillStyle = `hsl(${h}, 75%, 52%)`;
      ctx.fillRect(pad.l + px, pad.t + ph + 2, 2, 4);
    }
    ctx.fillStyle = "#9aa4b2";
    ctx.fillText("OKLCH Hue (deg)", W / 2 - 40, H - 3);
    ctx.fillText("L", 14, pad.t + 8);
  }

  // Plot image dots
  const dotR = parseFloat(document.getElementById("chromaDotSize")?.value || "2.5");
  const pts = chromaState.points;
  ctx.globalAlpha = pts.length > 6000 ? 0.65 : 0.82;
  for (let i = 0; i < pts.length; i++) {
    const pt = pts[i];
    const [u, v] = _ptUV(pt, proj);
    const px = toX(u), py = toY(v);
    if (px < pad.l || px > pad.l + pw || py < pad.t || py > pad.t + ph) continue;
    ctx.fillStyle = pt.hx;
    ctx.beginPath();
    ctx.arc(px, py, dotR, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1.0;

  // Draw active target crosshair
  if (chromaState.pick) {
    const cx = toX(chromaState.pick.u), cy = toY(chromaState.pick.v);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, 10, 0, Math.PI * 2);
    ctx.moveTo(cx - 15, cy); ctx.lineTo(cx + 15, cy);
    ctx.moveTo(cx, cy - 15); ctx.lineTo(cx, cy + 15);
    ctx.stroke();
  }
}

function _canvasEventToUV(e) {
  const cv = document.getElementById("chromaCanvas");
  const rect = cv.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const pad = { l: 42, r: 18, t: 18, b: 34 };
  const pw = rect.width - pad.l - pad.r;
  const ph = rect.height - pad.t - pad.b;
  const B = _chromaBounds(chromaState.proj);
  const u = B.uMin + ((mx - pad.l) / pw) * (B.uMax - B.uMin);
  const v = B.vMin + ((pad.t + ph - my) / ph) * (B.vMax - B.vMin);
  return { mx, my, u, v, rect, pad, pw, ph, B };
}

function _chromaDistSq(pt, u, v, proj) {
  const [pu, pv] = _ptUV(pt, proj);
  if (proj === "oklch_hl") {
    let dh = Math.abs(pu - u);
    if (dh > 180) dh = 360 - dh;
    const dhn = dh / 180.0;
    const dl = pv - v;
    return dhn * dhn + dl * dl;
  }
  const du = pu - u, dv = pv - v;
  return du * du + dv * dv;
}

function _ptToModalItem(pt) {
  return {
    rel_path: pt.rp, folder: pt.f, filename: pt.fn, title: pt.t, thumb_name: pt.th,
    width: pt.w, height: pt.h, artist: pt.ar, description: pt.d, keywords: pt.kw,
    dom_hex: pt.hx, mean_L: pt.mL, mean_C: pt.mC, is_mono: pt.mono, palette_json: pt.pal,
  };
}

function updateChromaNearest(u, v) {
  const proj = chromaState.proj;
  const pts = chromaState.points;
  if (!pts.length) return;
  const scored = pts.map((pt, idx) => ({ idx, d2: _chromaDistSq(pt, u, v, proj) }));
  scored.sort((a, b) => a.d2 - b.d2);
  const top = scored.slice(0, 36);
  const lead = pts[top[0].idx];
  chromaState.pickHex = lead.hx;
  const hdr = document.getElementById("chromaPickHdr");
  const coordTxt = proj === "cie_xy" ? `xy=(${u.toFixed(3)}, ${v.toFixed(3)})`
    : (proj === "oklab_ab" ? `ab=(${u.toFixed(3)}, ${v.toFixed(3)})` : `H=${u.toFixed(0)}°, L=${v.toFixed(2)}`);
  hdr.innerHTML = `<span class="chroma-dot" style="display:inline-block;background:${lead.hx};vertical-align:middle;margin-right:5px;"></span><b>${top.length} closest</b> to <code>${coordTxt}</code> (nearest: <b>${lead.hx}</b>)`;
  document.getElementById("chromaToGalleryBtn").style.display = "inline-block";

  const gridEl = document.getElementById("chromaNearestGrid");
  gridEl.innerHTML = "";
  top.forEach(({ idx }) => {
    const pt = pts[idx];
    const card = document.createElement("div");
    card.className = "chroma-card";
    card.title = `${pt.t}\n${pt.f}\n${pt.hx}`;
    card.innerHTML = `<img loading="lazy" src="/thumbs/${pt.th}" alt="" /><div class="cm"><span class="chroma-dot" style="background:${pt.hx}"></span><span>${pt.t}</span></div>`;
    card.onclick = () => openModal(_ptToModalItem(pt));
    gridEl.appendChild(card);
  });
}

function filterGalleryFromChromaPick() {
  if (!chromaState.pickHex) return;
  setColorFilter(chromaState.pickHex);
  switchTab("gallery");
}

(function initChromaticEvents() {
  const cv = document.getElementById("chromaCanvas");
  const tip = document.getElementById("chromaTip");
  if (!cv) return;
  cv.addEventListener("mousemove", e => {
    const pts = chromaState.points;
    if (!pts.length) return;
    const { mx, my, pad, pw, ph, B } = _canvasEventToUV(e);
    const proj = chromaState.proj;
    let bestI = -1, bestPx2 = 14 * 14;
    for (let i = 0; i < pts.length; i++) {
      const [pu, pv] = _ptUV(pts[i], proj);
      const px = pad.l + ((pu - B.uMin) / (B.uMax - B.uMin)) * pw;
      const py = pad.t + ph - ((pv - B.vMin) / (B.vMax - B.vMin)) * ph;
      const d2 = (px - mx) * (px - mx) + (py - my) * (py - my);
      if (d2 < bestPx2) { bestPx2 = d2; bestI = i; }
    }
    if (bestI >= 0) {
      const pt = pts[bestI];
      tip.style.display = "block";
      tip.style.left = Math.min(window.innerWidth - 230, e.clientX + 16) + "px";
      tip.style.top = Math.min(window.innerHeight - 230, e.clientY + 12) + "px";
      tip.innerHTML = `<img src="/thumbs/${pt.th}" alt="" />` +
        `<div style="font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${pt.t}</div>` +
        `<div style="color:var(--muted);font-size:10.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${pt.f}</div>` +
        `<div style="margin-top:4px;font-family:ui-monospace,monospace;font-size:10px;display:flex;align-items:center;gap:6px;">` +
        `<span class="chroma-dot" style="background:${pt.hx}"></span>${pt.hx} · xy(${pt.x.toFixed(2)},${pt.y.toFixed(2)}) · L${pt.L.toFixed(2)}</div>`;
    } else {
      tip.style.display = "none";
    }
  });
  cv.addEventListener("mouseleave", () => { tip.style.display = "none"; });
  cv.addEventListener("click", e => {
    const { u, v } = _canvasEventToUV(e);
    chromaState.pick = { u, v };
    renderChromaticCanvas();
    updateChromaNearest(u, v);
  });
  window.addEventListener("resize", () => {
    if (activeTab === "chromatic") renderChromaticCanvas();
  });
})();

document.getElementById("subfolders").checked = state.subfolders;
loadStats();
loadImages(true);
</script>
</body>
</html>
"""

async def api_chromatic(request: Request):
    """Return compact colorimetric coordinates (CIE xy, OKLab a/b/L, hex) for interactive chromaticity plot."""
    folder = (request.query_params.get("folder") or "").strip()
    include_subs = request.query_params.get("subfolders", "1") != "0"
    tag = (request.query_params.get("tag") or "").strip()
    q = (request.query_params.get("q") or "").strip()
    exclude_mono = request.query_params.get("exclude_mono", "1") != "0"
    max_pts = max(500, min(30000, int(request.query_params.get("max_pts", "12000"))))

    conn = get_db()
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='perceptual'").fetchone() is None:
        conn.close()
        return JSONResponse({"total": 0, "shown": 0, "points": [], "error": "Perceptual index not built yet."})

    where = ["p.dom_x IS NOT NULL", "p.dom_y IS NOT NULL"]
    params: list = []
    if exclude_mono:
        where.append("p.is_mono = 0")
    if folder:
        if include_subs:
            where.append("(i.folder = ? OR i.folder LIKE ?)")
            params.extend([folder, folder + "/%"])
        else:
            where.append("i.folder = ?")
            params.append(folder)
    if tag:
        where.append("LOWER(i.keywords) LIKE ?")
        params.append(f"%{tag.lower()}%")
    if q:
        tokens = [t.replace('"', "") for t in q.split() if t.strip()]
        if tokens:
            fts_q = " AND ".join(f'"{t}"*' for t in tokens)
            where.append("i.rowid IN (SELECT rowid FROM images_fts WHERE images_fts MATCH ?)")
            params.append(fts_q)

    rows = conn.execute(
        f"""SELECT i.rel_path, i.folder, i.filename, i.title, i.thumb_name, i.width, i.height,
                   i.artist, i.description, i.medium, i.era, i.keywords,
                   p.dom_x, p.dom_y, p.dom_L, p.dom_a, p.dom_b, p.dom_hex,
                   p.mean_L, p.mean_C, p.contrast, p.complexity, p.is_mono, p.palette_json
            FROM images i JOIN perceptual p ON p.rel_path = i.rel_path
            WHERE {' AND '.join(where)}
            ORDER BY i.rel_path""",
        params,
    ).fetchall()
    conn.close()

    total = len(rows)
    if total > max_pts:
        # Deterministic uniform stride so all folders/hues stay represented
        idx = np.linspace(0, total - 1, max_pts, dtype=np.int64)
        rows = [rows[int(k)] for k in idx]

    points = []
    for r in rows:
        a_v = float(r["dom_a"] or 0.0)
        b_v = float(r["dom_b"] or 0.0)
        C_v = float(np.hypot(a_v, b_v))
        H_v = float((np.degrees(np.arctan2(b_v, a_v)) + 360.0) % 360.0)
        points.append({
            "rp": r["rel_path"],
            "f": r["folder"],
            "fn": r["filename"],
            "t": r["title"] or r["filename"],
            "th": r["thumb_name"],
            "w": r["width"],
            "h": r["height"],
            "ar": r["artist"] or "",
            "d": r["description"] or "",
            "kw": r["keywords"] or "",
            "x": round(float(r["dom_x"]), 4),
            "y": round(float(r["dom_y"]), 4),
            "L": round(float(r["dom_L"] or 0.0), 4),
            "a": round(a_v, 4),
            "b": round(b_v, 4),
            "C": round(C_v, 4),
            "H": round(H_v, 1),
            "hx": r["dom_hex"] or "#888888",
            "mL": round(float(r["mean_L"] or 0.0), 3),
            "mC": round(float(r["mean_C"] or 0.0), 3),
            "mono": int(r["is_mono"] or 0),
            "pal": r["palette_json"] or "[]",
        })
    return JSONResponse({"total": total, "shown": len(points), "points": points})


async def index(request: Request):
    return HTMLResponse(HTML.replace("__SYNC_HOST__", cfg.sync_host))

async def serve_favicon(request: Request):
    icon_p = TOOLS_DIR / "assets" / "app-icon.png"
    if icon_p.is_file():
        return FileResponse(icon_p, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})
    raise HTTPException(404)

app = Starlette(routes=[
    Route("/", index),
    Route("/favicon.png", serve_favicon),
    Route("/favicon.ico", serve_favicon),
    Route("/api/stats", api_stats),
    Route("/api/images", api_images),
    Route("/api/chromatic", api_chromatic),
    Route("/api/similar", api_similar),
    Route("/api/reveal", api_reveal, methods=["POST"]),
    Route("/api/image_png", api_image_png),
    Route("/api/copy_image", api_copy_image, methods=["POST"]),
    Route("/api/inbox", api_inbox),
    Route("/api/inbox/move", api_inbox_move, methods=["POST"]),
    Route("/api/relocate", api_relocate, methods=["POST"]),
    Route("/api/item/tags", api_item_tags, methods=["POST"]),
    Route("/api/item/meta", api_item_meta, methods=["POST"]),
    Route("/api/item/rename", api_item_rename, methods=["POST"]),
    Route("/api/item/retag", api_item_retag, methods=["POST"]),
    Route("/api/item/upscale", api_item_upscale, methods=["POST"]),
    Route("/api/batch/tags", api_batch_tags, methods=["POST"]),
    Route("/api/batch/relocate", api_batch_relocate, methods=["POST"]),
    Route("/api/duplicates", api_duplicates),
    Route("/api/duplicates/resolve", api_duplicates_resolve, methods=["POST"]),
    Route("/api/duplicates/ignore", api_duplicates_ignore, methods=["POST"]),
    Route("/api/duplicates/ignore/reset", api_duplicates_ignore_reset, methods=["POST"]),
    Route("/api/explore/start", api_explore_start, methods=["POST"]),
    Route("/api/explore/step", api_explore_step, methods=["POST"]),
    Route("/api/explore/undo", api_explore_undo, methods=["POST"]),
    Route("/api/explore/gallery", api_explore_gallery, methods=["POST"]),
    Route("/api/explore/analyze", api_explore_analyze, methods=["POST"]),
    Route("/api/explore/save", api_explore_save, methods=["POST"]),
    Route("/api/tools/run", api_tools_run, methods=["POST"]),
    Route("/api/tools/status", api_tools_status),
    Route("/api/tools/restart", api_tools_restart, methods=["POST"]),
    Route("/thumbs/{thumb_name}", serve_thumb),
    Route("/raw/{rel_path:path}", serve_raw),
])

if __name__ == "__main__":
    import socket
    bind_all = os.environ.get("PICTURES_BIND_ALL", "").lower() in ("1", "true", "yes")
    bind_addrs = (
        ((socket.AF_INET, ("0.0.0.0", cfg.port)), (socket.AF_INET6, ("::", cfg.port)))
        if bind_all
        else ((socket.AF_INET, ("127.0.0.1", cfg.port)), (socket.AF_INET6, ("::1", cfg.port)))
    )
    socks = []
    for fam, addr in bind_addrs:
        try:
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if fam == socket.AF_INET6:
                s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            s.bind(addr)
            s.listen(128)
            socks.append(s)
        except OSError:
            pass
    scope = "all interfaces" if bind_all else "localhost only"
    print(f"Serving Pictures gallery on {scope} (IPv4+IPv6 port {cfg.port}, root: {ROOT}, index: {DB_PATH})")
    config = uvicorn.Config(app, log_level="warning")
    server = uvicorn.Server(config)
    _UVICORN_SERVER = server
    import asyncio
    try:
        asyncio.run(server.serve(sockets=socks))
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        for s in socks:
            try:
                s.close()
            except OSError:
                pass
    if _RESTART_REQUESTED:
        print("Restarting gallery_server.py via os.execv...", flush=True)
        os.execv(sys.executable, [sys.executable, *sys.argv])
