#!/usr/bin/env python3
"""Rename generic, scraped, and random-hash filenames using already-embedded XMP/IPTC
Title or Description from ~/.cache/pictures-index/index.sqlite.

Also strips ugly Reddit `-v0-<hash>` suffixes while keeping the descriptive title intact.
Defaults to --dry-run. Pass --apply to execute renames and log to _Tools/logs/rename_from_xmp.jsonl.
"""
import argparse
import collections
import json
import os
import re
import sqlite3
from pathlib import Path

ROOT = Path(".").resolve()
DB_PATH = Path.home() / ".cache" / "pictures-index" / "index.sqlite"
LOG_DIR = ROOT / "_Tools" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
RENAME_LOG = LOG_DIR / "rename_from_xmp.jsonl"

# Suffix-strip patterns (preserve descriptive title, just remove trailing hash noise)
REDDIT_V0_RE = re.compile(r"^(.{8,}?)-v0-[a-z0-9]{8,}$", re.I)

GENERIC_PATTERNS = [
    ("pinterest", re.compile(r"^pinterest[_-]?\d+", re.I)),
    ("bluesky_cid", re.compile(r"^bafkrei[a-z0-9]{20,}$", re.I)),
    ("reddit_hash", re.compile(r"^[a-z0-9]{11,15}$")),  # e.g. my7dnseeoddg1, p63du9n7xn0e1 (requires digit below)
    ("long_hex_uuid", re.compile(r"^[_-]?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|^[0-9a-f]{10,}$|[0-9a-f]{16,}", re.I)),
    ("png_jpeg_gif_img", re.compile(r"^(png|jpe?g|gif|heic|webp)\s+image(\b|[_ -])", re.I)),
    ("file_000", re.compile(r"^file[_-]?\d+", re.I)),
    ("tumblr", re.compile(r"^tumblr_", re.I)),
    ("whatsapp_social", re.compile(r"^(fb_img|wa\d+|ig_|snapchat[-_]|signal[-_]|wechat[-_]|line[-_]|mvimg[-_]?\d|photo_\d{4}[-_]\d{2})", re.I)),
    ("screenshot", re.compile(r"^(screen[\s+_-]*shot|screenshot|photo\s+on\s+\d)", re.I)),
    ("img_camera", re.compile(r"^(img|dsc|pxl|p\d{4}|att\d{3,})[_-]?\d*", re.I)),
    ("etsy_ebay_cdn", re.compile(r"^(il_\d+x|il_fullxfull|s-l\d+|oip\.|th[-_]\d+)", re.I)),
    ("picture_num", re.compile(r"^(picture|image|photo|pastedgraphic|scan|capture|clip)\s*[_-]?\d+", re.I)),
    ("twitter_id", re.compile(r"^(?=(?:.*[A-Z]){3})(?=(?:.*[a-z]){2})[A-Za-z0-9_-]{15}$")),
    ("pure_numbers", re.compile(r"^[\d_\-().\s]{1,30}$")),
    ("generic_misc", re.compile(r"^(image|download|untitled|data|unknown|unnamed|pastedgraphic|fullsizerender)(\s*\(\d+\)|\s*[-_]?\d+|\s+copy\d*)?$", re.I)),
    ("alnum_gibberish", re.compile(r"^[A-Za-z0-9_-]{8,48}$")),
]

BOILERPLATE_PREFIXES = [
    r"^this\s+is\s+(an?\s+)?(image|photo|photograph|picture|illustration|drawing|painting|graphic|diagram|poster|cartoon|comic|artwork|print|scan)\s+(of|showing|depicting|featuring)\s+",
    r"^(the\s+)?(image|photo|photograph|picture|illustration|drawing|painting|graphic|diagram|poster|cartoon|comic|artwork|print)\s+(shows|depicts|features|is\s+of|of)\s+",
    r"^an?\s+(close[- ]up\s+)?(black\s+and\s+white\s+|vintage\s+|old\s+|colorful\s+)?(image|photo|photograph|picture|illustration|drawing|painting|sketch|print|poster|cartoon|graphic|diagram)\s+(of|showing|depicting|featuring|with)\s+",
    r"^an?\s+",
    r"^the\s+",
]
BOILERPLATE_RE = [re.compile(p, re.I) for p in BOILERPLATE_PREFIXES]
BAD_TITLE_RE = re.compile(r"^(untitled|none|null|image|photo|pin|pinterest|http|www\.|.*\bon\s+(tumblr|pinterest|flickr|instagram)\b)", re.I)
STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or", "is", "are", "by", "from", "that", "this", "it"}

def match_generic(stem: str) -> str | None:
    if REDDIT_V0_RE.match(stem):
        return "reddit_v0_strip"
    for label, pat in GENERIC_PATTERNS:
        if label == "reddit_hash":
            # Only flag single-token alphanumeric hashes that contain at least 2 digits and 3 letters
            if pat.match(stem) and sum(c.isdigit() for c in stem) >= 2 and sum(c.isalpha() for c in stem) >= 3:
                return label
            continue
        if label == "pure_numbers":
            # Must contain at least one digit (avoid pure punctuation)
            if pat.match(stem) and any(c.isdigit() for c in stem):
                return label
            continue
        if label == "alnum_gibberish":
            if pat.match(stem):
                digits = sum(c.isdigit() for c in stem)
                letters = sum(c.isalpha() for c in stem)
                uppers = sum(c.isupper() for c in stem)
                lowers = sum(c.islower() for c in stem)
                # Pure single-token alphanumeric hash/ID (e.g. a8f3k29d, x9k2m4p8q1)
                if stem.isalnum() and digits >= 3 and letters >= 2:
                    return label
                # Mixed-case random CDN/social token (e.g. Gh7kLm2NpQ)
                if len(stem) >= 10 and uppers >= 3 and lowers >= 2 and digits >= 2 and not re.search(r"[-_][a-z]{4,}", stem):
                    return label
                # Underscore/dash-separated numeric/code chunks (e.g. 412345678_987654321_n, A1B2_C3D4)
                if digits >= 4 and re.match(r"^[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)+$", stem):
                    parts = re.split(r"[_-]+", stem)
                    if all(any(c.isdigit() for c in pt) or len(pt) <= 2 for pt in parts):
                        return label
            continue
        if pat.search(stem) if label == "long_hex_uuid" else pat.match(stem):
            return label
    return None

def make_slug(title: str, desc: str, max_len: int = 55) -> str | None:
    cand = ""
    t = (title or "").strip()
    if t and len(t) >= 3 and not BAD_TITLE_RE.match(t) and not re.match(r"^\d+$", t):
        cand = t
    else:
        d = (desc or "").strip()
        d = re.split(r"[.!?\n]", d)[0].strip()
        for rx in BOILERPLATE_RE:
            d = rx.sub("", d).strip()
        cand = d

    if not cand:
        return None

    words = re.findall(r"[a-zA-Z0-9]+", cand.lower())
    if not words:
        return None
    picked = words[:6]
    while len(picked) > 2 and picked[-1] in STOPWORDS:
        picked.pop()
    slug = "-".join(picked)
    if len(slug) > max_len:
        slug = slug[:max_len].rsplit("-", 1)[0]
    slug = slug.strip("-")
    if len(slug) < 3 or slug in ("untitled", "image", "photo", "picture", "unknown"):
        return None
    return slug

def pick_unique_name(parent: Path, slug: str, ext: str, current_name: str) -> str:
    existing = {x.lower() for x in os.listdir(parent)} - {current_name.lower()}
    cand = f"{slug}{ext}"
    if cand.lower() not in existing:
        return cand
    for n in range(2, 1000):
        cand = f"{slug}-{n}{ext}"
        if cand.lower() not in existing:
            return cand
    return current_name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Actually rename files (default is dry-run)")
    parser.add_argument("--prefix", default="", help="Only process rel_path starting with this prefix")
    args = parser.parse_args()

    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT rel_path, filename, title, description FROM images ORDER BY rel_path").fetchall()
    conn.close()

    by_kind = collections.Counter()
    proposals = []
    no_meta = 0

    for rel, fn, title, desc in rows:
        if args.prefix and not rel.startswith(args.prefix):
            continue
        p = ROOT / rel
        if not p.exists():
            continue
        kind = match_generic(p.stem)
        if not kind:
            continue
        by_kind[kind] += 1
        if kind == "reddit_v0_strip":
            slug = REDDIT_V0_RE.match(p.stem).group(1).strip("-")[:65]
        else:
            slug = make_slug(title, desc)
        if not slug:
            no_meta += 1
            continue
        proposals.append((kind, p, slug))

    print(f"Found {sum(by_kind.values()):,} generic/hashed filenames across indexed library:")
    for k, v in by_kind.most_common():
        print(f"  {k:20s}: {v:,}")
    print(f"Ready to rename: {len(proposals):,}  (missing usable title/desc: {no_meta:,})")

    if not args.apply:
        print("\nSample proposed renames (dry-run):")
        for kind, p, slug in proposals[:25]:
            print(f"  [{kind:15s}] {p.relative_to(ROOT)}  -->  {slug}{p.suffix.lower()}")
        print("\nRun with --apply to execute.")
        return

    renamed = 0
    errors = 0
    rename_map = {}
    with RENAME_LOG.open("a", encoding="utf-8") as logf:
        for kind, p, slug in proposals:
            if not p.exists():
                continue
            new_name = pick_unique_name(p.parent, slug, p.suffix.lower(), p.name)
            if new_name == p.name:
                continue
            dst = p.with_name(new_name)
            try:
                src_rel = str(p.relative_to(ROOT))
                dst_rel = str(dst.relative_to(ROOT))
                os.rename(p, dst)
                logf.write(json.dumps({
                    "kind": kind,
                    "src": src_rel,
                    "dst": dst_rel,
                }) + "\n")
                rename_map[src_rel] = dst_rel
                renamed += 1
            except OSError:
                errors += 1

    if rename_map:
        conn = sqlite3.connect(DB_PATH)
        for src_rel, dst_rel in rename_map.items():
            conn.execute(
                "UPDATE images SET rel_path=?, filename=? WHERE rel_path=?",
                (dst_rel, Path(dst_rel).name, src_rel),
            )
        conn.execute("INSERT INTO images_fts(images_fts) VALUES('rebuild')")
        conn.commit()
        conn.close()
        emb_path = DB_PATH.parent / "embeddings.npz"
        if emb_path.exists():
            try:
                import numpy as np
                d = np.load(emb_path, allow_pickle=True)
                paths = [rename_map.get(str(x), str(x)) for x in d["rel_paths"]]
                np.savez_compressed(
                    emb_path,
                    rel_paths=np.array(paths, dtype=object),
                    folders=d["folders"],
                    vectors=d["vectors"],
                )
            except Exception as e:
                print(f"Warning: could not update embeddings.npz: {e}")

    print(f"\nRenamed: {renamed:,}, Errors: {errors}, Log: {RENAME_LOG}")

if __name__ == "__main__":
    main()
