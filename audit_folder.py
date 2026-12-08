#!/usr/bin/env python3
"""Comprehensive audit of a hydrated folder: taxonomy, formats, metadata, filenames, exact & perceptual dups.

Usage: ~/.venvs/pictures-tools/bin/python _Tools/audit_folder.py Artists
"""
import collections
import ctypes
import hashlib
import json
import os
import plistlib
import re
import subprocess
import sys
from pathlib import Path

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.getxattr.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]
_libc.getxattr.restype = ctypes.c_ssize_t

def has_wherefrom_xattr(path: Path) -> bool:
    return _libc.getxattr(os.fsencode(path), b"com.apple.metadata:kMDItemWhereFroms", None, 0, 0, 0) > 0

import imagehash
from PIL import Image
import pillow_heif

pillow_heif.register_heif_opener()

ROOT = Path(".").resolve()
TARGET_ARG = sys.argv[1] if len(sys.argv) > 1 else "Artists"
TARGET = (ROOT / TARGET_ARG).resolve()
LOG_DIR = ROOT / "_Tools" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_JSON = LOG_DIR / f"audit_{TARGET_ARG.replace('/', '_')}.json"

GENERIC_PATTERNS = [
    ("png_image", re.compile(r"^png image(\s*\(\d+\))?$", re.I)),
    ("file_000", re.compile(r"^file_\d+(\s*\(\d+\))?$", re.I)),
    ("tumblr", re.compile(r"^tumblr_", re.I)),
    ("screenshot", re.compile(r"^(screenshot|screen shot)", re.I)),
    ("img_camera", re.compile(r"^(img|dsc|pxl|p\d{4})[_-]?\d+", re.I)),
    ("twitter_id", re.compile(r"^[A-Za-z0-9_-]{15}$")),
    ("hex_or_uuid", re.compile(r"^[0-9a-f]{16,}$|^[0-9a-f]{8}-[0-9a-f]{4}-", re.I)),
    ("numeric_id", re.compile(r"^\d{5,}([_-]\w+)?$")),
    ("generic_misc", re.compile(r"^(image|download|untitled|data|unknown)(\s*\(\d+\)|\s*\d+)?$", re.I)),
]

IMAGE_EXTS = {".jpg", ".png", ".gif", ".webp", ".tif", ".bmp", ".heic", ".avif", ".psd", ".pict", ".jp2"}

def classify_filename(stem: str) -> str:
    for label, pat in GENERIC_PATTERNS:
        if pat.match(stem):
            return label
    return "descriptive"

# 1. Subfolders audit
subdirs = sorted([d.name for d in TARGET.iterdir() if d.is_dir() and not d.name.startswith(".")])
trailing_ws_dirs = [d for d in subdirs if d != d.strip()]

# 2. Collect all files
files = []
for dp, dns, fns in os.walk(TARGET):
    dns[:] = [d for d in dns if not d.startswith(".")]
    for fn in sorted(fns):
        if fn.startswith("."):
            continue
        files.append(Path(dp) / fn)

print(f"Auditing {TARGET_ARG}: {len(subdirs)} subdirs, {len(files)} files...")

# 3. Batch exiftool metadata check
exif_by_path = {}
BATCH = 200
EXIF_TAGS = [
    "-Title", "-Description", "-ImageDescription", "-Caption-Abstract",
    "-Artist", "-Creator", "-By-line", "-Keywords", "-Subject",
    "-HierarchicalSubject", "-Source", "-URL", "-UserComment", "-Comment",
    "-ImageWidth", "-ImageHeight", "-FileType",
]
for i in range(0, len(files), BATCH):
    batch = files[i : i + BATCH]
    cmd = ["exiftool", "-json", "-q", "-q"] + EXIF_TAGS + [str(p) for p in batch]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout.strip():
        try:
            for rec in json.loads(proc.stdout):
                sp = rec.get("SourceFile")
                if sp:
                    exif_by_path[str(Path(sp).resolve())] = rec
        except json.JSONDecodeError:
            pass

# 4. Walk each file: sha256, image dims, phash, xattrs, filename class
ext_counts = collections.Counter()
fn_classes = collections.Counter()
meta_presence = collections.Counter()
sha_groups = collections.defaultdict(list)
phashes = []  # (phash, rel_path, size, pixels)
corrupt = []
noext_details = collections.Counter()
res_buckets = collections.Counter()
xattr_wherefrom = 0
records = []

for p in files:
    rel = str(p.relative_to(ROOT))
    ext = p.suffix.lower() or "<no ext>"
    ext_counts[ext] += 1
    fn_cls = classify_filename(p.stem)
    fn_classes[fn_cls] += 1

    st = p.lstat()
    size = st.st_size

    # SHA-256
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    sha_groups[digest].append(rel)

    # Check macOS kMDItemWhereFroms xattr
    if has_wherefrom_xattr(p):
        xattr_wherefrom += 1

    # Exiftool metadata presence
    ex = exif_by_path.get(str(p.resolve()), {})
    for field in ("Title", "Description", "ImageDescription", "Caption-Abstract",
                  "Artist", "Creator", "Keywords", "Subject", "HierarchicalSubject",
                  "Source", "UserComment", "Comment"):
        if ex.get(field):
            meta_presence[field] += 1

    # Extensionless deeper check
    if ext == "<no ext>":
        with p.open("rb") as f:
            hdr = f.read(64)
        if hdr.startswith(b"bplist"):
            noext_details["bplist (URL/drag)"] += 1
        elif ex.get("FileType"):
            noext_details[f"exif:{ex['FileType']}"] += 1
        else:
            r = subprocess.run(["sips", "-g", "format", str(p)], capture_output=True, text=True)
            m = re.search(r"format:\s*(\S+)", r.stdout)
            if m and m.group(1) != "<nil>":
                noext_details[f"sips:{m.group(1)}"] += 1
            else:
                noext_details["unknown_binary"] += 1

    # Image open + phash
    w = h_px = None
    ph_str = None
    if ext in IMAGE_EXTS:
        try:
            with Image.open(p) as im:
                w, h_px = im.size
                ph = imagehash.phash(im)
                ph_str = str(ph)
                phashes.append((ph, rel, size, w * h_px))
        except Exception as e:
            corrupt.append((rel, str(e)[:120]))

    if w and h_px:
        max_dim = max(w, h_px)
        if max_dim < 400:
            res_buckets["<400px (tiny)"] += 1
        elif max_dim < 1000:
            res_buckets["400-999px (web)"] += 1
        elif max_dim < 2500:
            res_buckets["1000-2499px (med-hi)"] += 1
        else:
            res_buckets["2500px+ (hi-res)"] += 1

    records.append({
        "path": rel,
        "ext": ext,
        "size": size,
        "sha256": digest,
        "width": w,
        "height": h_px,
        "phash": ph_str,
        "fn_class": fn_cls,
    })

# 5. Exact duplicates
exact_dups = [paths for paths in sha_groups.values() if len(paths) > 1]

# 6. Perceptual near-duplicates (Hamming distance <= 4, excluding exact sha256 matches)
exact_set = set()
for grp in exact_dups:
    for a in grp:
        for b in grp:
            if a < b:
                exact_set.add((a, b))

near_dups = []
n = len(phashes)
for i in range(n):
    ph1, p1, s1, px1 = phashes[i]
    for j in range(i + 1, n):
        dist = ph1 - phashes[j][0]
        if dist <= 4:
            p2 = phashes[j][1]
            key = (p1, p2) if p1 < p2 else (p2, p1)
            if key not in exact_set:
                near_dups.append({
                    "dist": int(dist),
                    "a": p1, "a_px": px1, "a_size": s1,
                    "b": p2, "b_px": phashes[j][3], "b_size": phashes[j][2],
                })

report = {
    "target": TARGET_ARG,
    "subdirs": subdirs,
    "trailing_ws_dirs": trailing_ws_dirs,
    "total_files": len(files),
    "ext_counts": dict(ext_counts.most_common()),
    "noext_details": dict(noext_details.most_common()),
    "fn_classes": dict(fn_classes.most_common()),
    "meta_presence": dict(meta_presence.most_common()),
    "xattr_wherefrom": xattr_wherefrom,
    "res_buckets": dict(res_buckets),
    "corrupt": corrupt,
    "exact_dup_groups": exact_dups,
    "near_dup_pairs": near_dups,
}
with REPORT_JSON.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print(f"\n=== Subdirs ({len(subdirs)}) ===")
if trailing_ws_dirs:
    print(f"  Trailing whitespace in dir names: {[repr(d) for d in trailing_ws_dirs]}")
print("  All subdirs:", ", ".join(subdirs))

print(f"\n=== Extensions ===")
for k, v in ext_counts.most_common():
    print(f"  {k:10s}: {v}")
if noext_details:
    print("  Extensionless breakdown:", dict(noext_details))

print(f"\n=== Filename Quality ===")
for k, v in fn_classes.most_common():
    print(f"  {k:15s}: {v}")

print(f"\n=== Existing Embedded Metadata (out of {len(files)}) ===")
print(f"  macOS kMDItemWhereFroms (source URL xattr): {xattr_wherefrom}")
for k, v in meta_presence.most_common():
    print(f"  {k:22s}: {v}")

print(f"\n=== Resolution Buckets ===")
for k, v in res_buckets.items():
    print(f"  {k:22s}: {v}")

print(f"\n=== Integrity & Duplicates ===")
print(f"  Unreadable/corrupt images: {len(corrupt)}")
for p, err in corrupt[:10]:
    print(f"    {p}: {err}")
print(f"  Exact duplicate groups (SHA-256): {len(exact_dups)} groups ({sum(len(g)-1 for g in exact_dups)} redundant files)")
for g in exact_dups[:8]:
    print(f"    DUP: {g}")
print(f"  Near-duplicate pairs (pHash dist <= 4, non-identical bytes): {len(near_dups)}")
for nd in near_dups[:10]:
    print(f"    dist={nd['dist']}: {nd['a']} ({nd['a_px']}px)  <->  {nd['b']} ({nd['b_px']}px)")
print(f"\nFull JSON report: {REPORT_JSON}")
