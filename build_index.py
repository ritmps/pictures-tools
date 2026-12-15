#!/usr/bin/env python3
"""Build/update the local SQLite + FTS5 index and WebP thumbnail cache outside Google Drive.

Cache lives at ~/.cache/pictures-index/:
  - index.sqlite   (images table + images_fts virtual table)
  - thumbs/<sha1>.webp (max 480px wide WebP thumbnails)

Reads metadata from:
  1. Embedded XMP/IPTC via exiftool (batch)
  2. Any _Tools/logs/semantic_applied_*.jsonl (fast overlay if exiftool hasn't run yet)

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/build_index.py Artists
"""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageOps
Image.MAX_IMAGE_PIXELS = 500_000_000
import pillow_heif
from config import cfg

pillow_heif.register_heif_opener()

ROOT = cfg.root
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
FORCE_THUMBS = "--force-thumbs" in sys.argv[1:]
TARGET_ARG = ARGS[0] if ARGS else "."
TARGET = (ROOT / TARGET_ARG).resolve()

CACHE_DIR = cfg.cache_dir
THUMBS_DIR = cfg.thumbs_dir
DB_PATH = cfg.db_path
THUMBS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".png", ".gif", ".webp", ".tif", ".heic", ".avif", ".bmp"}

EXCLUDE_PREFIXES = cfg.exclude_prefixes

def init_db(conn: sqlite3.Connection):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS images (
            rel_path TEXT PRIMARY KEY,
            folder TEXT,
            top_bucket TEXT,
            filename TEXT,
            ext TEXT,
            size_bytes INTEGER,
            mtime REAL,
            width INTEGER,
            height INTEGER,
            artist TEXT,
            title TEXT,
            description TEXT,
            medium TEXT,
            era TEXT,
            keywords TEXT,
            thumb_name TEXT
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
            rel_path UNINDEXED,
            folder,
            filename,
            artist,
            title,
            description,
            medium,
            era,
            keywords,
            content='images',
            content_rowid='rowid'
        );
        CREATE TRIGGER IF NOT EXISTS images_ai AFTER INSERT ON images BEGIN
            INSERT INTO images_fts(rowid, rel_path, folder, filename, artist, title, description, medium, era, keywords)
            VALUES (new.rowid, new.rel_path, new.folder, new.filename, new.artist, new.title, new.description, new.medium, new.era, new.keywords);
        END;
        CREATE TRIGGER IF NOT EXISTS images_ad AFTER DELETE ON images BEGIN
            INSERT INTO images_fts(images_fts, rowid, rel_path, folder, filename, artist, title, description, medium, era, keywords)
            VALUES ('delete', old.rowid, old.rel_path, old.folder, old.filename, old.artist, old.title, old.description, old.medium, old.era, old.keywords);
        END;
        CREATE TRIGGER IF NOT EXISTS images_au AFTER UPDATE ON images BEGIN
            INSERT INTO images_fts(images_fts, rowid, rel_path, folder, filename, artist, title, description, medium, era, keywords)
            VALUES ('delete', old.rowid, old.rel_path, old.folder, old.filename, old.artist, old.title, old.description, old.medium, old.era, old.keywords);
            INSERT INTO images_fts(rowid, rel_path, folder, filename, artist, title, description, medium, era, keywords)
            VALUES (new.rowid, new.rel_path, new.folder, new.filename, new.artist, new.title, new.description, new.medium, new.era, new.keywords);
        END;
    """)
    conn.commit()

def load_jsonl_overlay() -> dict:
    overlay = {}
    log_dir = cfg.log_dir
    if not log_dir.exists():
        return overlay
    for jf in sorted(log_dir.glob("semantic_*.jsonl")):
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    p = rec.get("final_path") or rec.get("path")
                    if p and isinstance(rec.get("meta"), dict) and "error" not in rec["meta"]:
                        overlay[p] = rec["meta"]
                except json.JSONDecodeError:
                    pass
    return overlay

def make_thumb(src: Path, thumb_path: Path, max_w: int = 480, force: bool = False) -> tuple[int | None, int | None]:
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            if force or not thumb_path.exists():
                if im.mode.startswith("I;16") or im.mode in ("I", "F"):
                    import numpy as np
                    arr = np.asarray(im, dtype=np.float32)
                    lo, hi = float(np.percentile(arr, 0.5)), float(np.percentile(arr, 99.5))
                    if hi <= lo:
                        lo, hi = float(arr.min()), float(arr.max())
                    arr = np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8) if hi > lo else np.zeros_like(arr, dtype=np.uint8)
                    rgb = Image.fromarray(arr).convert("RGB")
                else:
                    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                        rgba = im.convert("RGBA")
                        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                        rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                    else:
                        rgb = im.convert("RGB")
                if w > max_w:
                    new_h = max(1, int(h * (max_w / w)))
                    rgb = rgb.resize((max_w, new_h), Image.Resampling.LANCZOS)
                rgb.save(thumb_path, "WEBP", quality=80)
            return w, h
    except Exception:
        return None, None

def main():
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    overlay = load_jsonl_overlay()

    files = []
    for dp, dns, fns in os.walk(TARGET):
        rel_p = Path(dp).relative_to(ROOT)
        rel_dir = "." if rel_p == Path(".") else str(rel_p)
        if rel_p.parts and rel_p.parts[0] in cfg.skip_top:
            dns[:] = []
            continue
        if any(rel_dir == ex or rel_dir.startswith(ex + "/") for ex in EXCLUDE_PREFIXES):
            dns[:] = []
            continue
        dns[:] = sorted(
            d for d in dns
            if not d.startswith(".") and not (rel_p == Path(".") and d in cfg.skip_top)
        )
        for fn in sorted(fns):
            if fn.startswith("."):
                continue
            p = Path(dp) / fn
            if p.suffix.lower() in IMAGE_EXTS:
                # Only index materialized local files (don't trigger EDEADLK on cloud-only)
                try:
                    st = p.lstat()
                    if st.st_size > 0 and st.st_blocks > 0:
                        files.append((p, st))
                except OSError:
                    pass

    print(f"Indexing {len(files)} local images under {TARGET_ARG} -> {DB_PATH}")

    # Batch exiftool read
    exif_map = {}
    BATCH = 200
    TAGS = ["-XMP:Creator", "-IPTC:By-line", "-Artist", "-XMP:Title", "-XMP:Description",
            "-IPTC:Caption-Abstract", "-XMP:Subject", "-IPTC:Keywords", "-ImageWidth", "-ImageHeight"]
    for i in range(0, len(files), BATCH):
        batch = [p for p, _ in files[i : i + BATCH]]
        proc = subprocess.run(["exiftool", "-json", "-q", "-q"] + TAGS + [str(p) for p in batch], capture_output=True, text=True)
        if proc.stdout.strip():
            try:
                for rec in json.loads(proc.stdout):
                    sp = rec.get("SourceFile")
                    if sp:
                        exif_map[str(Path(sp).resolve())] = rec
            except json.JSONDecodeError:
                pass

    indexed = 0
    seen_rels = set()
    for p, st in files:
        rel = str(p.relative_to(ROOT))
        seen_rels.add(rel)
        folder = str(p.parent.relative_to(ROOT))
        top_bucket = p.relative_to(ROOT).parts[0]
        thumb_name = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16] + ".webp"
        thumb_path = THUMBS_DIR / thumb_name

        w, h = make_thumb(p, thumb_path, force=FORCE_THUMBS)
        ex = exif_map.get(str(p.resolve()), {})
        ov = overlay.get(rel, {})

        artist = ex.get("Creator") or ex.get("By-line") or ex.get("Artist") or ov.get("artist") or ""
        title = ex.get("Title") or ov.get("title") or ""
        desc = ex.get("Description") or ex.get("Caption-Abstract") or ov.get("description") or ""
        medium = ov.get("medium") or ""
        era = ov.get("era") or ""

        kws = []
        for kfield in ("Subject", "Keywords"):
            v = ex.get(kfield)
            if isinstance(v, list):
                kws.extend(str(x) for x in v)
            elif isinstance(v, str) and v.strip():
                kws.append(v)
        if not kws and ov:
            if ov.get("medium"): kws.append(ov["medium"])
            kws.extend(ov.get("style") or [])
            kws.extend(ov.get("subjects") or [])
            if ov.get("era"): kws.append(ov["era"])
        kw_str = ", ".join(dict.fromkeys(k.strip().lower() for k in kws if k and str(k).strip()))

        conn.execute("""
            INSERT INTO images (rel_path, folder, top_bucket, filename, ext, size_bytes, mtime,
                                width, height, artist, title, description, medium, era, keywords, thumb_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(rel_path) DO UPDATE SET
                folder=excluded.folder, top_bucket=excluded.top_bucket, filename=excluded.filename,
                ext=excluded.ext, size_bytes=excluded.size_bytes, mtime=excluded.mtime,
                width=excluded.width, height=excluded.height, artist=excluded.artist,
                title=excluded.title, description=excluded.description, medium=excluded.medium,
                era=excluded.era, keywords=excluded.keywords, thumb_name=excluded.thumb_name
        """, (rel, folder, top_bucket, p.name, p.suffix.lower(), st.st_size, st.st_mtime,
              w or ex.get("ImageWidth"), h or ex.get("ImageHeight"),
              str(artist), str(title), str(desc), str(medium), str(era), kw_str, thumb_name))
        indexed += 1

    # Prune deleted/renamed (including case-only APFS renames) or newly-excluded paths under TARGET_ARG
    prefix = "" if TARGET_ARG in (".", "") else TARGET_ARG.rstrip("/") + "/"
    if prefix:
        existing_in_db = [r[0] for r in conn.execute("SELECT rel_path FROM images WHERE LOWER(rel_path) LIKE LOWER(?)", (prefix + "%",))]
    else:
        existing_in_db = [r[0] for r in conn.execute("SELECT rel_path FROM images")]
    seen_rels_lower = {r.lower() for r in seen_rels}
    pruned = 0
    for old_rel in existing_in_db:
        if old_rel in seen_rels:
            continue
        top = old_rel.split("/", 1)[0]
        is_excluded = (top in cfg.skip_top) or any(old_rel == ex or old_rel.startswith(ex + "/") for ex in EXCLUDE_PREFIXES)
        is_case_rename = old_rel.lower() in seen_rels_lower
        if is_excluded or is_case_rename or not os.path.lexists(ROOT / old_rel):
            conn.execute("DELETE FROM images WHERE rel_path = ?", (old_rel,))
            pruned += 1

    conn.commit()
    conn.close()
    print(f"Indexed: {indexed}, Pruned stale: {pruned}, Cache: {CACHE_DIR}")

if __name__ == "__main__":
    main()
