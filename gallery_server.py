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
    conn.close()
    return JSONResponse({
        "total": total,
        "tagged": tagged,
        "folders": folders,
        "folder_tree": get_folder_tree(),
        "top_tags": [{"tag": t, "count": c} for t, c in kw_counter.most_common(400) if c >= 2],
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

    def folder_matches(item_folder: str) -> bool:
        f = folder.strip()
        if not f:
            return True
        if include_subs:
            return item_folder == f or item_folder.startswith(f + "/")
        return item_folder == f

    # First-class "More Like This" filter:
    #   mode == "visual" -> CLIP cosine similarity
    #   mode == "fts"    -> Keyword / Tag metadata overlap (Jaccard over keywords + artist + medium + era)
    # Composes with min_sim slider, folder, tag, q, Brainstorm seed, and infinite scroll.
    if similar_to:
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
            f"""SELECT rel_path, folder, filename, width, height, mtime, artist, title, description, medium, era, keywords, thumb_name
                FROM images WHERE rel_path IN ({placeholders})""",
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
            item["sim"] = sim_map.get(rp)
            filtered.append(item)
        if seed > 0:
            import random
            random.Random(seed).shuffle(filtered)
        elif sort_mode == "recent":
            filtered.sort(key=lambda x: -(x.get("mtime") or 0))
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
            f"""SELECT rel_path, folder, filename, width, height, mtime, artist, title, description, medium, era, keywords, thumb_name
                FROM images WHERE rel_path IN ({placeholders})""",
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
            filtered.append(item)
        if seed > 0:
            import random
            random.Random(seed).shuffle(filtered)
        elif sort_mode == "recent":
            filtered.sort(key=lambda x: -(x.get("mtime") or 0))
        return JSONResponse({"total": len(filtered), "items": filtered[offset : offset + limit]})

    where = []
    params = []

    if q.strip():
        tokens = [t.replace('"', "") for t in q.strip().split() if t.strip()]
        fts_q = " AND ".join(f'"{t}"*' for t in tokens)
        where.append("rowid IN (SELECT rowid FROM images_fts WHERE images_fts MATCH ?)")
        params.append(fts_q)
    if folder.strip():
        f = folder.strip()
        if include_subs:
            where.append("(folder = ? OR folder LIKE ?)")
            params.extend([f, f + "/%"])
        else:
            where.append("folder = ?")
            params.append(f)
    if tag.strip():
        where.append("LOWER(keywords) LIKE ?")
        params.append(f"%{tag.strip().lower()}%")

    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    total = conn.execute(f"SELECT COUNT(*) FROM images {where_sql}", params).fetchone()[0]
    if seed > 0:
        order_sql = "ORDER BY ((((rowid * 2654435761 + ?) & 2147483647) * 2246822519) & 2147483647)"
        query_params = params + [seed, limit, offset]
    elif sort_mode == "recent":
        order_sql = "ORDER BY mtime DESC, rel_path"
        query_params = params + [limit, offset]
    else:
        order_sql = "ORDER BY (keywords != '') DESC, folder, filename"
        query_params = params + [limit, offset]
    rows = conn.execute(
        f"""SELECT rel_path, folder, filename, width, height, mtime, artist, title, description, medium, era, keywords, thumb_name
            FROM images {where_sql}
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

async def api_copy_image(request: Request):
    """Copy full-res image (or cached thumb fallback) to the macOS clipboard as PNG for ⌘V pasting."""
    body = await request.json()
    rel_path = body.get("rel_path", "")
    thumb_name = body.get("thumb_name", "")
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

    tmp_png = Path("/tmp/pictures_gallery_clipboard.png")
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        rgb = to_display_rgb(im)
        rgb.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        rgb.save(tmp_png, "PNG")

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

    if not INBOX_DIR.exists():
        return JSONResponse({"total": 0, "items": [], "all_folders": []})

    all_files = []
    for dp, dns, fns in os.walk(INBOX_DIR):
        dns[:] = sorted(d for d in dns if not d.startswith(".") and d != "_Trash")
        for fn in sorted(fns):
            if fn.startswith("."):
                continue
            fp = Path(dp) / fn
            if fp.suffix.lower() in IMAGE_EXTS:
                all_files.append(fp)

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
            items.append({"rel_path": rel, "filename": fp.name, "error": str(e), "suggestions": [], "neighbors": []})
            continue

        c_sims = clip["cent_vecs"] @ vec
        i_sims = clip["vecs"] @ vec
        top_k_idx = np.argsort(i_sims)[-15:][::-1]
        knn_scores = collections.defaultdict(float)
        for idx in top_k_idx:
            knn_scores[clip["folders"][idx]] += max(0.0, float(i_sims[idx])) / 15.0

        combined = []
        for f_name, cs in zip(clip["cent_folders"], c_sims):
            if f_name.endswith("/_Misc") or f_name.startswith("_Inbox"):
                continue
            score = 0.6 * float(cs) + 0.4 * knn_scores.get(f_name, 0.0)
            combined.append({"folder": f_name, "score": round(score, 3)})
        combined.sort(key=lambda x: -x["score"])

        neighbors = []
        for idx in top_k_idx[:4]:
            np_rel = clip["paths"][idx]
            neighbors.append({
                "rel_path": np_rel,
                "folder": clip["folders"][idx],
                "thumb_name": thumb_lookup.get(np_rel, ""),
                "sim": round(float(i_sims[idx]), 3),
            })

        items.append({
            "rel_path": rel,
            "filename": fp.name,
            "width": w,
            "height": h,
            "suggestions": combined[:4],
            "neighbors": neighbors,
        })

    return JSONResponse({"total": total, "items": items, "folder_tree": folder_tree})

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

SKIP_LEAF_TAGS = {"_misc", "misc", "_trash", "_duplicates", "to sort", "_inbox", "_tools", "art", "world", "media", "personal", "archives"}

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

async def api_misfiled(request: Request):
    """Find likely misfiled items across the indexed library using CLIP centroid margin."""
    scope = request.query_params.get("scope", "catchalls")
    limit = max(1, min(60, int(request.query_params.get("limit", "20"))))
    offset = max(0, int(request.query_params.get("offset", "0")))

    clip = get_clip()
    vecs = clip["vecs"]
    cent_vecs = clip["cent_vecs"]
    cent_folders = clip["cent_folders"]
    if len(vecs) == 0 or len(cent_vecs) == 0:
        return JSONResponse({"total": 0, "items": [], "all_folders": []})

    folder_to_idx = {f: i for i, f in enumerate(cent_folders)}
    # Filter out catch-all folders from being *suggested* destinations
    valid_dest_mask = np.array([not (f.endswith("/_Misc") or f.startswith("_Inbox")) for f in cent_folders], dtype=bool)

    # Single matrix multiply: [N, M] cosine similarities
    sims = vecs @ cent_vecs.T

    conn = get_db()
    thumb_lookup = dict(conn.execute("SELECT rel_path, thumb_name FROM images").fetchall())
    conn.close()
    folder_tree = get_folder_tree()

    CATCHALL_FOLDERS = {
        "Art/Illustration", "Art/Artists/_Misc", "Graphic Design/Posters",
        "Comics & Humor/Cartoons/_Misc", "Media/Film/_Misc", "World/Sport/_Misc",
        "World/Things", "World/Places",
    }

    candidates = []
    for i, (rp, cur_folder) in enumerate(zip(clip["paths"], clip["folders"])):
        if scope == "catchalls" and cur_folder not in CATCHALL_FOLDERS and not cur_folder.endswith("/_Misc"):
            continue
        elif scope == "illustration" and cur_folder != "Art/Illustration":
            continue
        elif scope == "misc" and not cur_folder.endswith("/_Misc"):
            continue

        row_sims = sims[i]
        cur_idx = folder_to_idx.get(cur_folder)
        cur_sim = float(row_sims[cur_idx]) if cur_idx is not None else 0.0

        masked = np.where(valid_dest_mask, row_sims, -1.0)
        if cur_idx is not None:
            masked[cur_idx] = -1.0
        top3_idx = np.argsort(masked)[-3:][::-1]
        best_idx = int(top3_idx[0])
        best_sim = float(masked[best_idx])
        margin = best_sim - cur_sim

        if margin > 0.03 or cur_folder.endswith("/_Misc"):
            candidates.append((margin, i, rp, cur_folder, cur_sim, top3_idx, row_sims))

    candidates.sort(key=lambda x: -x[0])
    total = len(candidates)
    page = candidates[offset : offset + limit]

    items = []
    for margin, _, rp, cur_folder, cur_sim, top3_idx, row_sims in page:
        sugs = [{"folder": cent_folders[int(j)], "score": round(float(row_sims[int(j)]), 3)} for j in top3_idx]
        items.append({
            "rel_path": rp,
            "filename": Path(rp).name,
            "current_folder": cur_folder,
            "current_score": round(cur_sim, 3),
            "margin": round(margin, 3),
            "thumb_name": thumb_lookup.get(rp, ""),
            "suggestions": sugs,
        })

    return JSONResponse({"total": total, "items": items, "folder_tree": folder_tree})

async def api_relocate(request: Request):
    """Move a misfiled item between two library folders and update index.sqlite immediately."""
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

async def api_duplicates(request: Request):
    """Serve visual duplicate clusters from duplicates.json (live-filtered against index.sqlite to avoid Google Drive EDEADLK)."""
    limit = max(1, min(50, int(request.query_params.get("limit", "20"))))
    offset = max(0, int(request.query_params.get("offset", "0")))
    if not DUP_PATH.exists():
        return JSONResponse({"total": 0, "clusters": [], "generated_at": ""})

    data = json.loads(DUP_PATH.read_text(encoding="utf-8"))
    conn = get_db()
    live_paths = {r[0] for r in conn.execute("SELECT rel_path FROM images").fetchall()}
    conn.close()
    active = []
    for c in data.get("near_clusters", []):
        existing = [it for it in c.get("items", []) if it["rel_path"] in live_paths]
        if len(existing) >= 2:
            active.append({
                "clip_sim": c.get("clip_sim", 0),
                "phash_dist": c.get("phash_dist", 0),
                "items": existing,
            })
    return JSONResponse({
        "total": len(active),
        "clusters": active[offset : offset + limit],
        "generated_at": data.get("generated_at", ""),
    })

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
        label = "Ingest & Clean _Inbox"
        cmds = [("Ingest & clean _Inbox", [py, str(TOOLS_DIR / "ingest_pipeline.py"), "_Inbox"])]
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
    elif action == "dedup":
        label = "Rescan Duplicates (pHash)"
        cmds = [(label, [py, str(TOOLS_DIR / "dedup_scan.py")])]
    elif action == "validate":
        label = "Validate & Prune Stale DB"
        cmds = [(label, None)]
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
  header { position:sticky; top:0; z-index:20; background:rgba(17,19,23,.92); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); padding:12px 18px; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  header h1 { margin:0; font-size:15px; font-weight:600; letter-spacing:.02em; margin-right:6px; }
  input[type=search], select { background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 12px; font-size:13px; outline:none; }
  input[type=search] { flex:1; min-width:220px; }
  input[type=search]:focus, select:focus { border-color:var(--accent); }
  .stat { font-size:12px; color:var(--muted); margin-left:auto; }
  .tags-wrap { border-bottom:1px solid var(--border); padding:8px 18px; display:flex; gap:10px; align-items:flex-start; background:#14171d; }
  .tags-ctrl { display:flex; gap:6px; align-items:center; flex-shrink:0; }
  .tags-ctrl input { width:130px; padding:4px 8px; font-size:11.5px; border-radius:6px; }
  .tags-ctrl select, .tags-ctrl button { padding:4px 8px; font-size:11.5px; border-radius:6px; }
  .tags-bar { display:flex; gap:6px; flex-wrap:nowrap; overflow-x:auto; overflow-y:hidden; flex:1; padding-bottom:4px; scrollbar-width:thin; scrollbar-color:#3a4150 transparent; }
  .tags-bar.expanded { flex-wrap:wrap; max-height:220px; overflow-x:hidden; overflow-y:auto; }
  .chip { background:var(--card); border:1px solid var(--border); color:var(--muted); border-radius:999px; padding:3px 10px; font-size:11.5px; cursor:pointer; transition:.12s; white-space:nowrap; flex-shrink:0; }
  .chip:hover, .chip.active { background:var(--accent); color:#0b1220; border-color:var(--accent); font-weight:500; }
  main { padding:16px 18px; }
  .masonry { column-count: 5; column-gap: 14px; }
  @media (max-width:1400px){ .masonry { column-count:4; } }
  @media (max-width:1050px){ .masonry { column-count:3; } }
  @media (max-width:720px){ .masonry { column-count:2; } }
  .card { break-inside:avoid; margin-bottom:14px; background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; cursor:pointer; transition:transform .12s, border-color .12s; }
  .card:hover { transform:translateY(-2px); border-color:var(--accent); }
  .card img { width:100%; display:block; background:#0b0d10; }
  .meta { padding:8px 10px; }
  .title { font-size:12.5px; font-weight:600; line-height:1.3; margin-bottom:2px; }
  .sub { font-size:11px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .load-more { display:block; margin:20px auto; padding:10px 24px; background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:8px; cursor:pointer; font-size:13px; }
  .modal { position:fixed; inset:0; background:rgba(0,0,0,.85); z-index:50; display:none; align-items:center; justify-content:center; padding:24px; }
  .modal.open { display:flex; }
  .modal-inner { background:var(--card); border:1px solid var(--border); border-radius:12px; max-width:1100px; max-height:90vh; width:100%; display:grid; grid-template-columns:1.5fr 1fr; overflow:hidden; }
  .modal-img { background:#090b0e; display:flex; align-items:center; justify-content:center; max-height:90vh; overflow:hidden; }
  .modal-img img { max-width:100%; max-height:88vh; object-fit:contain; }
  .modal-info { padding:18px; overflow:auto; display:flex; flex-direction:column; gap:10px; }
  .modal-info h2 { margin:0; font-size:17px; }
  .modal-info p { margin:0; font-size:13px; line-height:1.5; color:#cfd6e0; }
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
  .tools-menu { position:absolute; right:0; top:calc(100% + 6px); min-width:255px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:6px; box-shadow:0 12px 32px rgba(0,0,0,.55); display:none; z-index:40; }
  .tools-menu.open { display:flex; flex-direction:column; gap:3px; }
  .tools-item { background:transparent; color:var(--text); border:none; border-radius:7px; padding:8px 10px; text-align:left; font-size:12.5px; cursor:pointer; display:flex; justify-content:space-between; align-items:center; gap:8px; }
  .tools-item:hover { background:#1e242c; color:var(--accent); }
  .tools-sep { height:1px; background:var(--border); margin:4px 2px; }
  .tool-log { background:#090b0e; border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-family:ui-monospace, monospace; font-size:11.5px; line-height:1.45; color:#cfd6e0; max-height:55vh; overflow:auto; white-space:pre-wrap; word-break:break-word; }
</style>
</head>
<body>
<header>
  <h1>Pictures</h1>
  <button class="btn" id="tabGallery" onclick="switchTab('gallery')">Gallery</button>
  <button class="btn sec" id="tabExplore" onclick="switchTab('explore')">Explore (2AFC)</button>
  <button class="btn sec" id="tabInbox" onclick="switchTab('inbox')">Inbox / Auto-File</button>
  <button class="btn sec" id="tabMisfiled" onclick="switchTab('misfiled')">Likely Misfiled</button>
  <button class="btn sec" id="tabDups" onclick="switchTab('dups')">Duplicates</button>
  <input id="q" type="search" placeholder="Search titles, tags, or switch to Visual (CLIP) for natural-language visual search..." />
  <select id="mode">
    <option value="fts">Keyword / Tag</option>
    <option value="visual">Visual (CLIP)</option>
  </select>
  <select id="folder"><option value="">All folders</option></select>
  <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:4px;cursor:pointer;white-space:nowrap;">
    <input id="subfolders" type="checkbox" /> Subfolders
  </label>
  <button class="btn sec" id="recentBtn" title="Show newly added / recently modified images first (n)">Recent</button>
  <button class="btn sec" id="brainstormBtn" title="Shuffle images randomly (click again to reshuffle; Reset to restore order)">Brainstorm</button>
  <button class="btn sec" id="clearBtn">Reset</button>
  <button class="btn sec" id="helpBtn" onclick="toggleHelp()" title="Keyboard shortcuts (?)">?</button>
  <div class="tools-wrap">
    <button class="btn sec" id="toolsBtn" onclick="toggleToolsMenu(event)">Tools ▾</button>
    <div class="tools-menu" id="toolsMenu">
      <button class="tools-item" onclick="runTool('ingest_inbox')"><span>Ingest &amp; Clean _Inbox</span><span class="sub">hygiene</span></button>
      <button class="tools-item" onclick="runTool('index_folder')"><span id="toolIndexLbl">Index Current Folder</span><span class="sub">SQLite</span></button>
      <button class="tools-item" onclick="runTool('hydrate_index')"><span id="toolHydrateLbl">Hydrate &amp; Index Folder</span><span class="sub">GDrive</span></button>
      <button class="tools-item" onclick="runTool('index_folder', true)"><span id="toolThumbsLbl">Force Rebuild Thumbs</span><span class="sub">EXIF/alpha</span></button>
      <button class="tools-item" onclick="runTool('embed')"><span>Update CLIP Embeddings</span><span class="sub">MPS</span></button>
      <button class="tools-item" onclick="runTool('dedup')"><span>Rescan Duplicates</span><span class="sub">pHash</span></button>
      <button class="tools-item" onclick="runTool('validate')"><span>Validate &amp; Prune Stale DB</span><span class="sub">cloud-safe</span></button>
      <div class="tools-sep"></div>
      <button class="tools-item" onclick="runTool('full_pass')"><span><b>Full Pass</b> (Index → Embed → Dedup)</span></button>
      <button class="tools-item" id="toolShowLogBtn" style="display:none" onclick="openToolsModal()"><span>View Last / Active Job Log</span><span class="sub">log</span></button>
    </div>
  </div>
  <span id="simBar" style="display:none;align-items:center;gap:6px;font-size:12px;">
    <span class="chip active" id="simChip" style="cursor:pointer;" onclick="clearSimilar()" title="Clear More Like This filter"></span>
    <label style="display:flex;align-items:center;gap:4px;color:var(--muted);white-space:nowrap;">
      Min sim:
      <input id="simSlider" type="range" min="0" max="0.90" step="0.02" value="0.20" style="width:90px;accent-color:var(--accent);" />
      <span id="simVal" style="min-width:30px;color:var(--text);font-family:ui-monospace,monospace;">0.20</span>
    </label>
  </span>
  <span class="stat" id="stat">Loading...</span>
</header>
<div class="tags-wrap" id="tagsWrap">
  <div class="tags-ctrl">
    <input id="tagFilter" type="search" placeholder="Filter tags..." />
    <select id="tagSort">
      <option value="count">Count ↓</option>
      <option value="alpha">A–Z</option>
    </select>
    <button class="btn sec" id="tagExpand" onclick="toggleTagExpand()">Expand</button>
  </div>
  <div class="tags-bar" id="tagsBar"></div>
</div>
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
<main id="inboxView" style="display:none">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:14px;">
    <h2 style="margin:0;font-size:16px;">_Inbox Auto-Filing Assist (conforms, dedups &amp; live-indexes on Move)</h2>
    <span class="sub" id="inboxStat">Loading _Inbox...</span>
    <button class="btn sec" style="margin-left:auto" onclick="loadInbox(true)">Refresh Batch</button>
  </div>
  <div id="inboxList" style="display:flex;flex-direction:column;gap:14px;"></div>
  <button class="load-more" id="inboxMoreBtn" style="display:none" onclick="loadInbox(false)">Load next 12 from _Inbox</button>
</main>
<main id="misfiledView" style="display:none">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:14px;flex-wrap:wrap;">
    <h2 style="margin:0;font-size:16px;">Likely Misfiled (CLIP Centroid Outliers)</h2>
    <select id="misfiledScope" onchange="loadMisfiled(true)">
      <option value="catchalls">Catch-all folders (_Misc, Illustration, Posters, Things...)</option>
      <option value="misc">All _Misc folders only</option>
      <option value="illustration">Art/Illustration (loose)</option>
      <option value="all">Entire indexed library (16k+)</option>
    </select>
    <span class="sub" id="misfiledStat">Ready</span>
  </div>
  <div id="misfiledList" style="display:flex;flex-direction:column;gap:12px;"></div>
  <button class="load-more" id="misfiledMoreBtn" style="display:none" onclick="loadMisfiled(false)">Load next 20 outliers</button>
</main>
<main id="dupsView" style="display:none">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:14px;flex-wrap:wrap;">
    <h2 style="margin:0;font-size:16px;">Visual Near-Duplicates (moves losers to _Inbox/_Duplicates)</h2>
    <span class="sub" id="dupsStat">Loading...</span>
    <button class="btn sec" style="margin-left:auto" onclick="loadDups(true)">Refresh</button>
  </div>
  <div id="dupsList" style="display:flex;flex-direction:column;gap:14px;"></div>
  <button class="load-more" id="dupsMoreBtn" style="display:none" onclick="loadDups(false)">Load next 20 clusters</button>
</main>
<div class="modal" id="modal">
  <div class="modal-inner" onclick="event.stopPropagation()">
    <div class="modal-img"><img id="mImg" /></div>
    <div class="modal-info">
      <h2 id="mTitle"></h2>
      <div class="sub" id="mArtist"></div>
      <p id="mDesc"></p>
      <div id="mTags" style="display:flex;gap:5px;flex-wrap:wrap;"></div>
      <div class="sub" id="mPath" style="white-space:normal;word-break:break-all;margin-top:auto;"></div>
      <div style="border-top:1px solid var(--border);padding-top:10px;display:flex;flex-direction:column;gap:6px;">
        <div style="font-size:11px;color:var(--muted);font-weight:600;">REFILE TO FOLDER</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;" id="mPicker">
          <select id="mBucket" style="flex:1;min-width:110px;" onchange="onPickerL1(this, state.folderTree)"></select>
          <select id="mGroup" style="flex:1;min-width:120px;" onchange="onPickerL2(this, state.folderTree)" disabled><option value="">Group...</option></select>
          <select id="mSubfolder" style="flex:1;min-width:120px;" disabled><option value="">Subgroup...</option></select>
          <button class="btn" id="mMoveBtn" onclick="refileFromModal()">Move</button>
        </div>
      </div>
      <div style="display:flex;gap:8px;margin-top:6px;flex-wrap:wrap;align-items:center;">
        <button class="btn" id="mSimilar" onclick="moreLikeThis()">More Like This</button>
        <div class="tools-wrap">
          <button class="btn sec" id="mPostBtn" onclick="togglePostMenu(event)">Post to ▾</button>
          <div class="tools-menu" id="postMenu" style="bottom:calc(100% + 6px);top:auto;left:0;right:auto;min-width:215px;">
            <button class="tools-item" onclick="postCurrentTo('bluesky')"><span>Bluesky</span><span class="sub">copy + compose</span></button>
            <button class="tools-item" onclick="postCurrentTo('tumblr')"><span>Tumblr</span><span class="sub">copy + compose</span></button>
            <div class="tools-sep"></div>
            <button class="tools-item" onclick="postCurrentTo('copy_img')"><span>Copy Image</span><span class="sub">⌘V anywhere</span></button>
            <button class="tools-item" onclick="postCurrentTo('copy_txt')"><span>Copy Caption &amp; Tags</span><span class="sub">text</span></button>
          </div>
        </div>
        <button class="btn sec" id="mReveal">Reveal in Finder</button>
        <button class="btn sec" onclick="closeModal()">Close</button>
      </div>
      <div class="sub" id="mPostHint" style="font-size:11px;color:#7ee787;min-height:14px;"></div>
    </div>
  </div>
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
        <div class="metric-row"><span>Switch tabs (Gallery → Dups)</span><span><span class="kbd">1</span>–<span class="kbd">5</span></span></div>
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
        <div class="metric-row"><span>Reveal in Finder</span><span class="kbd">f</span></div>
        <div class="metric-row"><span>More Like This (CLIP)</span><span class="kbd">m</span></div>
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
let state = { q:"", mode:"fts", folder:"", subfolders:false, tag:"", similarTo:"", similarLabel:"", minSim:0.20, sort:"", seed:0, offset:0, limit:100, total:0, loading:false, reqId:0, items:[], currentIdx:-1, currentItem:null, allTags:[], tagSort:"count", tagFilter:"", folderTree:{} };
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

async function loadStats() {
  const s = await (await fetch("/api/stats")).json();
  const sel = document.getElementById("folder");
  sel.innerHTML = '<option value="">All folders (' + s.total + ')</option>';
  for (const f of s.folders) {
    const o = document.createElement("option");
    o.value = f.folder; o.textContent = f.folder + " (" + f.cnt + ")";
    sel.appendChild(o);
  }
  state.allTags = s.top_tags || [];
  state.folderTree = s.folder_tree || {};
  document.getElementById("mBucket").innerHTML = buildBucketOptions(state.folderTree);
  renderTags();
}

async function loadImages(reset=false) {
  if (!reset && (state.loading || (state.total > 0 && state.offset >= state.total))) return;
  const reqId = ++state.reqId;
  state.loading = true;
  if (reset) { state.offset = 0; state.total = 0; state.items = []; grid.innerHTML = ""; }
  moreBtn.textContent = "Loading...";
  try {
    const params = new URLSearchParams({ q:state.q, mode:state.mode, folder:state.folder, subfolders:state.subfolders ? "1" : "0", tag:state.tag, similar_to:state.similarTo, min_sim:state.similarTo ? String(state.minSim) : "0", sort:state.sort, seed:state.seed ? String(state.seed) : "0", limit:state.limit, offset:state.offset });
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
      c.innerHTML = `<img loading="lazy" src="/thumbs/${item.thumb_name}" alt="" />
        <div class="meta">
          <div class="title">${item.title || item.filename}</div>
          <div class="sub">${subText}</div>
        </div>`;
      c.onclick = () => openModal(item, idx);
      grid.appendChild(c);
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
  const mt = document.getElementById("mTags");
  mt.innerHTML = "";
  for (const k of (item.keywords || "").split(",").map(x=>x.trim()).filter(Boolean)) {
    const b = document.createElement("button");
    b.className = "chip"; b.textContent = k;
    b.onclick = () => { closeModal(); state.tag = k; loadStats(); loadImages(true); };
    mt.appendChild(b);
  }
  document.getElementById("mBucket").value = "";
  const mg = document.getElementById("mGroup");
  mg.innerHTML = '<option value="">Group...</option>'; mg.disabled = true;
  const ms = document.getElementById("mSubfolder");
  ms.innerHTML = '<option value="">Subgroup...</option>'; ms.disabled = true;
  document.getElementById("mPostHint").textContent = "";
  document.getElementById("postMenu").classList.remove("open");
  document.getElementById("modal").classList.add("open");
}
function updateSimBar() {
  const bar = document.getElementById("simBar");
  if (!state.similarTo) { bar.style.display = "none"; return; }
  bar.style.display = "inline-flex";
  const lbl = state.similarLabel || state.similarTo.split("/").pop();
  const modeLbl = state.mode === "visual" ? "CLIP" : "Tags";
  document.getElementById("simChip").textContent = `More like (${modeLbl}): ${lbl} ×`;
  document.getElementById("simVal").textContent = state.minSim.toFixed(2);
}
function clearSimilar() {
  state.similarTo = "";
  state.similarLabel = "";
  updateSimBar();
  onFilterChange();
}
async function moreLikeThis() {
  if (!state.currentItem) return;
  state.similarTo = state.currentItem.rel_path;
  state.similarLabel = state.currentItem.title || state.currentItem.filename;
  // Default to Visual (CLIP) if user hasn't explicitly chosen; user can flip to Keyword/Tag anytime
  state.mode = "visual";
  document.getElementById("mode").value = "visual";
  state.minSim = 0.28;
  document.getElementById("simSlider").value = "0.28";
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

  hint.textContent = "Copying image to clipboard...";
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
  const note = res.used_thumb ? " (cached preview)" : "";

  if (target === "copy_img") {
    hint.textContent = `Image copied to clipboard${note} — press ⌘V anywhere ✓`;
    return;
  }
  if (target === "bluesky") {
    const text = caption;
    window.open("https://bsky.app/intent/compose?text=" + encodeURIComponent(text), "_blank", "noopener");
    hint.textContent = `Image copied${note} — press ⌘V in Bluesky to attach ✓`;
  } else if (target === "tumblr") {
    const qp = new URLSearchParams();
    if (caption) qp.set("caption", caption);
    if (tags.length) qp.set("tags", tags.join(","));
    window.open("https://www.tumblr.com/new/photo?" + qp.toString(), "_blank", "noopener");
    hint.textContent = `Image copied${note} — press ⌘V in Tumblr to attach ✓`;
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
    btn.className = "btn";
    badge.textContent = `Running (since ${s.started_at})`;
    badge.style.color = "#6ea8fe";
    _toolPollTimer = setTimeout(pollToolStatus, 700);
  } else {
    btn.textContent = "Tools ▾";
    btn.className = "btn sec";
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
document.getElementById("modal").onclick = closeModal;
document.addEventListener("keydown", e => {
  const helpOpen = document.getElementById("helpModal").classList.contains("open");
  const toolsOpen = document.getElementById("toolsModal").classList.contains("open");
  const modalOpen = document.getElementById("modal").classList.contains("open");
  const tag = (e.target && e.target.tagName) || "";
  const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

  if (e.key === "Escape") {
    if (toolsOpen) { closeToolsModal(); return; }
    if (helpOpen) { toggleHelp(false); return; }
    if (modalOpen) { closeModal(); return; }
    if (typing) { e.target.blur(); return; }
    return;
  }
  if (typing || e.metaKey || e.ctrlKey || e.altKey) return;

  if (e.key === "?") { e.preventDefault(); toggleHelp(); return; }
  if (helpOpen || toolsOpen) return;

  if (modalOpen) {
    const k = e.key.toLowerCase();
    if (e.key === "ArrowLeft" || k === "h") { e.preventDefault(); stepModal(-1); }
    else if (e.key === "ArrowRight" || k === "l") { e.preventDefault(); stepModal(1); }
    else if (k === "f" && state.currentItem) { e.preventDefault(); revealInFinder(state.currentItem.rel_path); }
    else if (k === "m" && state.currentItem) { e.preventDefault(); moreLikeThis(); }
    return;
  }

  if (e.key === "/") { e.preventDefault(); const qEl = document.getElementById("q"); qEl.focus(); qEl.select(); return; }
  if (e.key === "1") { switchTab("gallery"); return; }
  if (e.key === "2") { switchTab("explore"); return; }
  if (e.key === "3") { switchTab("inbox"); return; }
  if (e.key === "4") { switchTab("misfiled"); return; }
  if (e.key === "5") { switchTab("dups"); return; }

  if (activeTab === "gallery") {
    const k = e.key.toLowerCase();
    if (k === "b") { e.preventDefault(); brainstormBtn.click(); }
    else if (k === "n") { e.preventDefault(); recentBtn.click(); }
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

let activeTab = "gallery";
function onFilterChange() {
  if (activeTab === "explore") {
    exploreStart();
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
document.getElementById("folder").addEventListener("change", e => { state.folder = e.target.value; onFilterChange(); });
document.getElementById("subfolders").addEventListener("change", e => { state.subfolders = e.target.checked; onFilterChange(); });
document.getElementById("tagFilter").addEventListener("input", e => { state.tagFilter = e.target.value; renderTags(); });
document.getElementById("tagSort").addEventListener("change", e => { state.tagSort = e.target.value; renderTags(); });
const recentBtn = document.getElementById("recentBtn");
recentBtn.onclick = () => {
  state.sort = state.sort === "recent" ? "" : "recent";
  if (state.sort === "recent") {
    state.seed = 0;
    brainstormBtn.className = "btn sec"; brainstormBtn.textContent = "Brainstorm";
    recentBtn.className = "btn"; recentBtn.textContent = "Recent ↓";
  } else {
    recentBtn.className = "btn sec"; recentBtn.textContent = "Recent";
  }
  switchTab("gallery");
  window.scrollTo({ top: 0, behavior: "smooth" });
  loadImages(true);
};
const brainstormBtn = document.getElementById("brainstormBtn");
brainstormBtn.onclick = () => {
  state.sort = "";
  recentBtn.className = "btn sec"; recentBtn.textContent = "Recent";
  state.seed = Math.floor(Math.random() * 2147483646) + 1;
  brainstormBtn.className = "btn";
  brainstormBtn.textContent = "Brainstorm ↻";
  switchTab("gallery");
  window.scrollTo({ top: 0, behavior: "smooth" });
  loadImages(true);
};
document.getElementById("clearBtn").onclick = () => {
  state.q = ""; state.folder = ""; state.subfolders = false; state.tag = ""; state.tagFilter = ""; state.similarTo = ""; state.similarLabel = ""; state.sort = ""; state.seed = 0;
  recentBtn.className = "btn sec"; recentBtn.textContent = "Recent";
  updateSimBar();
  brainstormBtn.className = "btn sec"; brainstormBtn.textContent = "Brainstorm";
  document.getElementById("q").value = ""; document.getElementById("folder").value = ""; document.getElementById("subfolders").checked = false; document.getElementById("tagFilter").value = "";
  renderTags(); onFilterChange();
};
moreBtn.onclick = () => loadImages(false);
const infiniteScrollObserver = new IntersectionObserver(entries => {
  if (entries.some(e => e.isIntersecting) && moreBtn.style.display !== "none") {
    loadImages(false);
  }
}, { rootMargin: "800px 0px" });
infiniteScrollObserver.observe(moreBtn);

let inboxState = { offset: 0, limit: 12, total: 0, folderTree: {} };
let misfiledState = { offset: 0, limit: 20, total: 0, folderTree: {} };
let dupsState = { offset: 0, limit: 20, total: 0 };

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
function switchTab(tab) {
  activeTab = tab;
  document.getElementById("galleryView").style.display = tab === "gallery" ? "block" : "none";
  document.getElementById("exploreView").style.display = tab === "explore" ? "block" : "none";
  document.getElementById("tagsWrap").style.display = (tab === "gallery" || tab === "explore") ? "flex" : "none";
  document.getElementById("inboxView").style.display = tab === "inbox" ? "block" : "none";
  document.getElementById("misfiledView").style.display = tab === "misfiled" ? "block" : "none";
  document.getElementById("dupsView").style.display = tab === "dups" ? "block" : "none";
  document.getElementById("tabGallery").className = tab === "gallery" ? "btn" : "btn sec";
  document.getElementById("tabExplore").className = tab === "explore" ? "btn" : "btn sec";
  document.getElementById("tabInbox").className = tab === "inbox" ? "btn" : "btn sec";
  document.getElementById("tabMisfiled").className = tab === "misfiled" ? "btn" : "btn sec";
  document.getElementById("tabDups").className = tab === "dups" ? "btn" : "btn sec";
  if (tab === "explore") {
    const curKey = JSON.stringify({ q:state.q, mode:state.mode, folder:state.folder, subfolders:state.subfolders, tag:state.tag, similar_to:state.similarTo, min_sim:state.minSim });
    if (!exploreState.sessionId || exploreState.scopeKey !== curKey) exploreStart();
  }
  if (tab === "inbox" && document.getElementById("inboxList").children.length === 0) loadInbox(true);
  if (tab === "misfiled" && document.getElementById("misfiledList").children.length === 0) loadMisfiled(true);
  if (tab === "dups" && document.getElementById("dupsList").children.length === 0) loadDups(true);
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
  grid.innerHTML = "";
  stat.innerHTML = `2AFC Explore matches (${data.total} after ${data.steps} steps) — click Reset to clear`;
  for (const item of data.items) {
    const c = document.createElement("div");
    c.className = "card";
    c.innerHTML = `<img loading="lazy" src="/thumbs/${item.thumb_name}" alt="" />
      <div class="meta">
        <div class="title">${item.title || item.filename}</div>
        <div class="sub">${item.folder} · sim ${item.sim}</div>
      </div>`;
    c.onclick = () => openModal(item);
    grid.appendChild(c);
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

async function loadDups(reset=false) {
  const list = document.getElementById("dupsList");
  const st = document.getElementById("dupsStat");
  if (reset) { dupsState.offset = 0; list.innerHTML = ""; }
  st.textContent = "Loading near-duplicate clusters...";
  const data = await (await fetch(`/api/duplicates?limit=${dupsState.limit}&offset=${dupsState.offset}`)).json();
  dupsState.total = data.total;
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
    skipBtn.textContent = "Keep Remaining (Dismiss)";
    skipBtn.addEventListener("click", () => card.remove());
    hdr.appendChild(info);
    hdr.appendChild(skipBtn);
    card.appendChild(hdr);

    const gridEl = document.createElement("div");
    gridEl.style.cssText = "display:grid;grid-template-columns:repeat(auto-fill, minmax(230px, 1fr));gap:10px;";

    const isSimplePair = c.items.length === 2;
    c.items.forEach((it, idx) => {
      const tile = document.createElement("div");
      tile.className = "dup-tile";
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

async function loadMisfiled(reset=false) {
  const list = document.getElementById("misfiledList");
  const st = document.getElementById("misfiledStat");
  const scope = document.getElementById("misfiledScope").value;
  if (reset) { misfiledState.offset = 0; list.innerHTML = ""; }
  st.textContent = "Computing CLIP centroid margins...";
  const data = await (await fetch(`/api/misfiled?scope=${scope}&limit=${misfiledState.limit}&offset=${misfiledState.offset}`)).json();
  misfiledState.total = data.total;
  misfiledState.folderTree = data.folder_tree || {};
  st.textContent = `${data.total} likely outliers found (showing ${Math.min(misfiledState.offset + data.items.length, data.total)})`;
  const bucketOpts = buildBucketOptions(misfiledState.folderTree);
  for (const item of data.items) {
    const row = document.createElement("div");
    row.style.cssText = "display:grid;grid-template-columns:180px 1fr;gap:16px;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px;align-items:start;";
    const sugBtns = (item.suggestions || []).map(s =>
      `<button class="btn" style="text-align:left;display:flex;justify-content:space-between;gap:8px;" onclick="relocateItem(this, ${JSON.stringify(item.rel_path).replace(/"/g,'&quot;')}, ${JSON.stringify(s.folder).replace(/"/g,'&quot;')})">
        <span>Move → ${s.folder}</span><span style="opacity:.75">${s.score.toFixed(2)}</span>
      </button>`
    ).join("");
    row.innerHTML = `
      <div>
        <img class="mf-thumb" src="/thumbs/${item.thumb_name}" title="Click to inspect full-res" style="width:100%;max-height:170px;object-fit:contain;border-radius:8px;background:#090b0e;cursor:pointer;" />
        <div class="sub" style="margin-top:4px;white-space:normal;word-break:break-all;">${item.filename}</div>
      </div>
      <div style="display:flex;flex-direction:column;gap:7px;">
        <div style="font-size:12.5px;">Currently in: <b style="color:#ffb86c">${item.current_folder}</b> <span class="sub">(fit ${item.current_score.toFixed(2)}, margin +${item.margin.toFixed(2)})</span></div>
        ${sugBtns}
        <div style="display:flex;gap:6px;margin-top:4px;flex-wrap:wrap;">
          <select style="width:130px;" onchange="onPickerL1(this, misfiledState.folderTree)">${bucketOpts}</select>
          <select style="width:155px;" onchange="onPickerL2(this, misfiledState.folderTree)" disabled><option value="">Group...</option></select>
          <select style="flex:1;min-width:140px;" disabled><option value="">Subgroup...</option></select>
          <button class="btn sec" onclick="const d=resolvePickerDest(this.parentElement); if(d) relocateItem(this, ${JSON.stringify(item.rel_path).replace(/"/g,'&quot;')}, d)">Move</button>
          <button class="btn sec" onclick="revealInFinder(${JSON.stringify(item.rel_path).replace(/"/g,'&quot;')})">Show in Finder</button>
          <button class="btn sec" onclick="this.closest('div[style*=grid-template-columns]').remove()">Keep where it is</button>
        </div>
      </div>`;
    row.querySelector(".mf-thumb").onclick = () => openModal(item);
    list.appendChild(row);
  }
  misfiledState.offset += data.items.length;
  document.getElementById("misfiledMoreBtn").style.display = misfiledState.offset < misfiledState.total ? "block" : "none";
}

async function relocateItem(btn, relPath, destFolder) {
  const card = btn.closest("div[style*='grid-template-columns']");
  btn.disabled = true;
  const r = await fetch("/api/relocate", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_path: relPath, dest_folder: destFolder }),
  });
  if (r.ok) {
    const res = await r.json();
    card.style.opacity = "0.4";
    card.innerHTML = `<div style="grid-column:1/-1;font-size:13px;color:#7ee787;">Relocated <b>${relPath}</b> → <b>${res.dst}</b></div>`;
  } else {
    alert("Relocate failed: " + await r.text());
    btn.disabled = false;
  }
}

async function loadInbox(reset=false) {
  const list = document.getElementById("inboxList");
  const st = document.getElementById("inboxStat");
  if (reset) { inboxState.offset = 0; list.innerHTML = ""; }
  st.textContent = "Hydrating & scoring _Inbox batch with CLIP...";
  const data = await (await fetch(`/api/inbox?limit=${inboxState.limit}&offset=${inboxState.offset}`)).json();
  inboxState.total = data.total;
  inboxState.folderTree = data.folder_tree || {};
  st.textContent = `${data.total} images waiting in _Inbox (showing ${Math.min(inboxState.offset + data.items.length, data.total)})`;
  const bucketOpts = buildBucketOptions(inboxState.folderTree);
  for (const item of data.items) {
    const row = document.createElement("div");
    row.style.cssText = "display:grid;grid-template-columns:240px 1fr 260px;gap:16px;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px;align-items:start;";
    const sugBtns = (item.suggestions || []).map(s =>
      `<button class="btn" style="text-align:left;display:flex;justify-content:space-between;gap:8px;" onclick="fileInboxItem(this, ${JSON.stringify(item.rel_path).replace(/"/g,'&quot;')}, ${JSON.stringify(s.folder).replace(/"/g,'&quot;')})">
        <span>${s.folder}</span><span style="opacity:.75">${s.score.toFixed(2)}</span>
      </button>`
    ).join("");
    const nbrHtml = (item.neighbors || []).map(n =>
      `<div style="text-align:center;" title="${n.folder} (${n.sim})">
        <img src="/thumbs/${n.thumb_name}" style="width:100%;height:78px;object-fit:cover;border-radius:6px;border:1px solid var(--border);" />
        <div class="sub" style="font-size:10px;">${n.folder.split('/').slice(-1)[0]}</div>
      </div>`
    ).join("");
    row.innerHTML = `
      <div>
        <img src="/raw/${encodeURI(item.rel_path)}" style="width:100%;max-height:220px;object-fit:contain;border-radius:8px;background:#090b0e;" />
        <div class="sub" style="margin-top:6px;white-space:normal;word-break:break-all;">${item.filename}</div>
        <div class="sub">${item.width ? item.width + '×' + item.height : ''}</div>
      </div>
      <div style="display:flex;flex-direction:column;gap:8px;">
        <div style="font-size:12px;color:var(--muted);font-weight:600;">TOP CLIP-SUGGESTED FOLDERS (click to move)</div>
        ${sugBtns || '<div class="sub">No suggestions</div>'}
        <div style="display:flex;gap:6px;margin-top:6px;flex-wrap:wrap;">
          <select style="width:130px;" onchange="onPickerL1(this, inboxState.folderTree)">${bucketOpts}</select>
          <select style="width:155px;" onchange="onPickerL2(this, inboxState.folderTree)" disabled><option value="">Group...</option></select>
          <select style="flex:1;min-width:140px;" disabled><option value="">Subgroup...</option></select>
          <button class="btn sec" onclick="const d=resolvePickerDest(this.parentElement); if(d) fileInboxItem(this, ${JSON.stringify(item.rel_path).replace(/"/g,'&quot;')}, d)">Move</button>
          <button class="btn sec" style="color:#ff8080" onclick="fileInboxItem(this, ${JSON.stringify(item.rel_path).replace(/"/g,'&quot;')}, '_Inbox/_Trash')">Trash</button>
        </div>
      </div>
      <div>
        <div style="font-size:12px;color:var(--muted);font-weight:600;margin-bottom:6px;">CLOSEST VISUAL MATCHES</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">${nbrHtml}</div>
      </div>`;
    list.appendChild(row);
  }
  inboxState.offset += data.items.length;
  document.getElementById("inboxMoreBtn").style.display = inboxState.offset < inboxState.total ? "block" : "none";
}

async function fileInboxItem(btn, relPath, destFolder) {
  const card = btn.closest("div[style*='grid-template-columns']");
  btn.disabled = true;
  const r = await fetch("/api/inbox/move", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ rel_path: relPath, dest_folder: destFolder }),
  });
  if (r.ok) {
    const res = await r.json();
    card.style.opacity = "0.35";
    card.innerHTML = `<div style="grid-column:1/-1;font-size:13px;color:#7ee787;"><b>${res.status || 'Moved'}</b>: ${relPath} → <b>${res.dst}</b></div>`;
  } else {
    alert("Move failed: " + await r.text());
    btn.disabled = false;
  }
}

loadStats();
loadImages(true);
</script>
</body>
</html>
"""

async def index(request: Request):
    return HTMLResponse(HTML)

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
    Route("/api/similar", api_similar),
    Route("/api/reveal", api_reveal, methods=["POST"]),
    Route("/api/copy_image", api_copy_image, methods=["POST"]),
    Route("/api/inbox", api_inbox),
    Route("/api/inbox/move", api_inbox_move, methods=["POST"]),
    Route("/api/misfiled", api_misfiled),
    Route("/api/relocate", api_relocate, methods=["POST"]),
    Route("/api/duplicates", api_duplicates),
    Route("/api/duplicates/resolve", api_duplicates_resolve, methods=["POST"]),
    Route("/api/explore/start", api_explore_start, methods=["POST"]),
    Route("/api/explore/step", api_explore_step, methods=["POST"]),
    Route("/api/explore/undo", api_explore_undo, methods=["POST"]),
    Route("/api/explore/gallery", api_explore_gallery, methods=["POST"]),
    Route("/api/explore/analyze", api_explore_analyze, methods=["POST"]),
    Route("/api/explore/save", api_explore_save, methods=["POST"]),
    Route("/api/tools/run", api_tools_run, methods=["POST"]),
    Route("/api/tools/status", api_tools_status),
    Route("/thumbs/{thumb_name}", serve_thumb),
    Route("/raw/{rel_path:path}", serve_raw),
])

if __name__ == "__main__":
    import socket
    socks = []
    for fam, addr in ((socket.AF_INET, ("0.0.0.0", cfg.port)), (socket.AF_INET6, ("::", cfg.port))):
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
    print(f"Serving Pictures gallery on IPv4+IPv6 port {cfg.port} (root: {ROOT}, index: {DB_PATH})")
    config = uvicorn.Config(app, log_level="warning")
    server = uvicorn.Server(config)
    import asyncio
    asyncio.run(server.serve(sockets=socks))
