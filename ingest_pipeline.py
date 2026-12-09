#!/usr/bin/env python3
"""Unified post-dump hygiene, conversion, tagging, indexing, and dedup meta-script.

Run on any folder (e.g. `_Inbox`, `Art/Artists`, or `.`) after dumping new images:
  1. Normalize extensions (lowercase, .jpeg -> .jpg, .tiff -> .tif, .jpg.jpeg -> .jpg)
  2. Sniff extensionless files -> append canonical ext, move exact sibling dups to
     _Inbox/_Duplicates/, and move broken HTML / Safari bplist stubs to _Inbox/_Broken/
  3. Convert non-XMP raster formats (.bmp, .pict) -> verified lossless .png
  4. (--tag / --all) Run local Apple Silicon VLM semantic tagger + generic renamer
  5. Update SQLite + FTS5 index and EXIF-transposed WebP thumbnails (build_index.py)
  6. (--embed / --all) Update CLIP embeddings & folder centroids (embed_index.py)
  7. (--dedup / --all) Refresh global pHash duplicate clusters (dedup_scan.py)

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/ingest_pipeline.py _Inbox --dry-run
  ~/.venvs/pictures-tools/bin/python _Tools/ingest_pipeline.py "Art/Illustration" --all
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps, ImageStat
import pillow_heif

pillow_heif.register_heif_opener()

ROOT = Path(".").resolve()
TOOLS_DIR = Path(__file__).resolve().parent
LOG_DIR = ROOT / "_Tools" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOG_DIR / "ingest_pipeline.jsonl"
DUP_DIR = ROOT / "_Inbox" / "_Duplicates"
BROKEN_DIR = ROOT / "_Inbox" / "_Broken"
HYDRATE_BIN = Path.home() / ".venvs" / "pictures-tools" / "bin" / "gdrive-hydrate"

SKIP_TOP = {"_Tools", "pinterest-scraper"}
SKIP_PREFIXES = (
    "Science & Technology/Calibration & Test/IT8 Targets",
    "Archives/Datasets/DICOMs",
    "Personal/My Stuff/VFolio",
    "Assets & Libraries/Clip Art/Pronto",
)
BUNDLE_EXTS = {
    ".app", ".rtfd", ".key", ".pages", ".numbers", ".procreate", ".pxd", ".pxm",
    ".sketch", ".photoslibrary", ".bundle", ".framework", ".xcodeproj", ".graffle",
    ".omniplan", ".notability", ".goodnotes", ".afphoto", ".tmbundle", ".plugin",
    ".lproj", ".pkg", ".scptd", ".workflow", ".action", ".xib", ".nib", ".focalpainting",
}
SKIP_NAMES = {"Icon\r", "Thumbs.db", "README", "LICENSE", "Makefile"}

CANONICAL_EXT = {
    ".jpeg": ".jpg",
    ".jpe": ".jpg",
    ".tiff": ".tif",
    ".epsf": ".eps",
}
MIME_TO_EXT = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/tiff": ".tif",
    "image/bmp": ".bmp",
    "image/x-ms-bmp": ".bmp",
    "image/heic": ".heic",
    "image/heif": ".heic",
    "image/avif": ".avif",
    "image/vnd.adobe.photoshop": ".psd",
    "image/x-pict": ".pict",
    "image/svg+xml": ".svg",
    "image/jp2": ".jp2",
    "image/x-icon": ".ico",
    "image/x-icns": ".icns",
    "application/pdf": ".pdf",
    "application/postscript": ".eps",
}
SIPS_MAP = {
    "pict": ".pict", "jpeg": ".jpg", "png": ".png", "tiff": ".tif",
    "gif": ".gif", "psd": ".psd", "bmp": ".bmp", "icns": ".icns",
}


def log_event(lf, action: str, src: Path, dst: Path | None = None, detail: str = ""):
    rec = {
        "ts": datetime.now().isoformat(),
        "action": action,
        "src": str(src.relative_to(ROOT)),
    }
    if dst is not None:
        rec["dst"] = str(dst.relative_to(ROOT))
    if detail:
        rec["detail"] = detail
    lf.write(json.dumps(rec) + "\n")


def unique_path(folder: Path, stem: str, suffix: str) -> Path:
    cand = folder / f"{stem}{suffix}"
    if not cand.exists():
        return cand
    n = 2
    while (folder / f"{stem}-{n}{suffix}").exists():
        n += 1
    return folder / f"{stem}-{n}{suffix}"


def walk_files(target: Path):
    for dp, dns, fns in os.walk(target):
        rel = Path(dp).relative_to(ROOT)
        rel_s = "" if rel == Path(".") else str(rel)
        if rel.parts and rel.parts[0] in SKIP_TOP:
            dns[:] = []
            continue
        if rel_s in ("_Inbox/_Duplicates", "_Inbox/_Broken", "_Inbox/_Trash"):
            dns[:] = []
            continue
        if any(rel_s == p or rel_s.startswith(p + "/") for p in SKIP_PREFIXES):
            dns[:] = []
            continue
        dns[:] = sorted(
            d for d in dns
            if not d.startswith(".") and d != "CVS" and Path(d).suffix.lower() not in BUNDLE_EXTS
            and not (not rel.parts and d in SKIP_TOP)
        )
        for fn in sorted(fns):
            if fn.startswith(".") or fn in SKIP_NAMES:
                continue
            yield Path(dp) / fn


def is_local(p: Path) -> bool:
    try:
        st = p.lstat()
        return st.st_size > 0 and st.st_blocks > 0
    except OSError:
        return False


def stage_extensions(target: Path, dry_run: bool, hydrate: bool, lf) -> dict:
    stats = {"ext_norm": 0, "noext_renamed": 0, "noext_dup": 0, "noext_broken": 0, "skipped_cloud": 0}
    files = list(walk_files(target))

    if hydrate and HYDRATE_BIN.exists():
        cloud = [p for p in files if not is_local(p)]
        if cloud:
            print(f"[1/5] Hydrating {len(cloud)} cloud-only files...", flush=True)
            for i in range(0, len(cloud), 50):
                batch = cloud[i : i + 50]
                subprocess.run(
                    [str(HYDRATE_BIN), "--timeout", "60"],
                    input="\n".join(str(p) for p in batch) + "\n",
                    capture_output=True, text=True,
                )

    for p in files:
        if not p.exists():
            continue
        fn = p.name
        stem, ext = os.path.splitext(fn)

        # Case A: Extensionless file -> check exact sibling dup, else sniff MIME
        if ext == "":
            if not is_local(p):
                stats["skipped_cloud"] += 1
                continue
            sibs = [p.parent / x for x in os.listdir(p.parent) if x != fn and Path(x).stem.lower() == fn.lower() and Path(x).suffix]
            moved_dup = False
            if sibs:
                try:
                    hp = hashlib.sha256(p.read_bytes()).hexdigest()
                    for s in sibs:
                        if is_local(s) and hashlib.sha256(s.read_bytes()).hexdigest() == hp:
                            dst = unique_path(DUP_DIR, fn, "")
                            if not dry_run:
                                DUP_DIR.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(p), str(dst))
                                log_event(lf, "move_exact_noext_dup", p, dst, f"sibling:{s.name}")
                            stats["noext_dup"] += 1
                            moved_dup = True
                            break
                except OSError:
                    pass
            if moved_dup:
                continue

            proc = subprocess.run(["file", "--mime-type", "-b", "--", str(p)], capture_output=True, text=True)
            mime = proc.stdout.strip()
            new_ext = MIME_TO_EXT.get(mime)

            if not new_ext and mime == "application/octet-stream":
                try:
                    with p.open("rb") as f:
                        hdr = f.read(16)
                    if hdr.startswith(b"bplist"):
                        mime = "application/x-bplist"
                    else:
                        r = subprocess.run(["sips", "-g", "format", str(p)], capture_output=True, text=True)
                        m = re.search(r"format:\s*(\S+)", r.stdout)
                        if m and m.group(1).lower() in SIPS_MAP:
                            new_ext = SIPS_MAP[m.group(1).lower()]
                except OSError:
                    pass

            if mime in ("text/html", "application/x-bplist") or fn == "NAVMac800QSFile":
                dst = unique_path(BROKEN_DIR, fn, "")
                if not dry_run:
                    BROKEN_DIR.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(p), str(dst))
                    log_event(lf, "move_broken_stub", p, dst, mime)
                stats["noext_broken"] += 1
            elif new_ext:
                dst = unique_path(p.parent, fn, new_ext)
                if not dry_run:
                    os.rename(p, dst)
                    log_event(lf, "rename_noext", p, dst, mime)
                stats["noext_renamed"] += 1
            continue

        # Case B: Normalize uppercase / alias / double extensions (.jpg.jpeg -> .jpg)
        low_ext = ext.lower()
        target_ext = CANONICAL_EXT.get(low_ext, low_ext)
        clean_stem = stem
        if target_ext == ".jpg" and clean_stem.lower().endswith((".jpg", ".jpeg")):
            clean_stem = os.path.splitext(clean_stem)[0]
        new_name = f"{clean_stem}{target_ext}"
        if new_name != fn:
            dst = p.with_name(new_name)
            if dst.exists() and dst.resolve() != p.resolve():
                dst = unique_path(p.parent, clean_stem, target_ext)
            if not dry_run:
                # Two-step rename handles case-only changes on case-insensitive APFS
                if dst.name.lower() == fn.lower():
                    tmp = p.with_name(f".{fn}.tmp_case")
                    os.rename(p, tmp)
                    os.rename(tmp, dst)
                else:
                    os.rename(p, dst)
                log_event(lf, "normalize_ext", p, dst)
            stats["ext_norm"] += 1

    return stats


def stage_convert_nonxmp(target: Path, dry_run: bool, lf) -> dict:
    stats = {"converted": 0, "failed": 0}
    for p in list(walk_files(target)):
        ext = p.suffix.lower()
        if ext not in (".bmp", ".pict") or not is_local(p):
            continue
        dst = unique_path(p.parent, p.stem, ".png")
        if dry_run:
            stats["converted"] += 1
            continue
        try:
            if ext == ".pict":
                subprocess.run(["sips", "-s", "format", "png", str(p), "--out", str(dst)], check=True, capture_output=True)
            else:
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im)
                    im.save(dst, "PNG")
            with Image.open(dst) as chk:
                if max(ImageStat.Stat(chk.convert("RGB")).stddev) <= 0.5:
                    dst.unlink()
                    stats["failed"] += 1
                    continue
            p.unlink()
            log_event(lf, f"convert_{ext.lstrip('.')}_to_png", p, dst)
            stats["converted"] += 1
        except Exception:
            if dst.exists():
                dst.unlink()
            stats["failed"] += 1
    return stats


def run_step(label: str, cmd: list[str], dry_run: bool):
    print(f"{label}: {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main():
    ap = argparse.ArgumentParser(description="Unified Pictures library ingest & maintenance pipeline")
    ap.add_argument("target", nargs="?", default="_Inbox", help="Target directory relative to Pictures root (default: _Inbox)")
    ap.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
    ap.add_argument("--hydrate", action="store_true", help="Hydrate cloud-only files in target before sniffing/converting")
    ap.add_argument("--force-thumbs", action="store_true", help="Force regeneration of WebP thumbnails in build_index.py")
    ap.add_argument("--tag", action="store_true", help="Run local VLM semantic_tagger.py (--apply --rename-generic)")
    ap.add_argument("--embed", action="store_true", help="Run embed_index.py to update CLIP embeddings")
    ap.add_argument("--dedup", action="store_true", help="Run dedup_scan.py to refresh duplicates.json")
    ap.add_argument("--all", action="store_true", help="Enable --tag, --embed, and --dedup")
    ap.add_argument("--skip-index", action="store_true", help="Skip build_index.py step")
    args = ap.parse_args()

    target = (ROOT / args.target).resolve()
    if not target.exists():
        print(f"ERROR: target does not exist: {target}", file=sys.stderr)
        sys.exit(1)

    py = sys.executable
    mode = "DRY RUN" if args.dry_run else "APPLY"
    print(f"=== ingest_pipeline ({mode}) on {args.target} ===", flush=True)

    with LOG_PATH.open("a", encoding="utf-8") as lf:
        s1 = stage_extensions(target, args.dry_run, args.hydrate, lf)
        print(f"[1/5] Extensions & hygiene: {s1}", flush=True)

        s2 = stage_convert_nonxmp(target, args.dry_run, lf)
        print(f"[2/5] Non-XMP (.bmp/.pict -> .png): {s2}", flush=True)

    if args.tag or args.all:
        run_step("[3/5] VLM semantic tagging", [py, str(TOOLS_DIR / "semantic_tagger.py"), args.target, "--apply", "--rename-generic"], args.dry_run)
    else:
        print("[3/5] VLM semantic tagging: skipped (pass --tag or --all to enable)", flush=True)

    if not args.skip_index and args.target != "_Inbox":
        cmd = [py, str(TOOLS_DIR / "build_index.py"), args.target]
        if args.force_thumbs:
            cmd.append("--force-thumbs")
        run_step("[4/5] SQLite index & EXIF thumbs", cmd, args.dry_run)
    else:
        print("[4/5] SQLite index: skipped (_Inbox is filed via Gallery UI, or --skip-index set)", flush=True)

    if args.embed or args.all:
        run_step("[5a/5] CLIP embeddings", [py, str(TOOLS_DIR / "embed_index.py")], args.dry_run)
    if args.dedup or args.all:
        run_step("[5b/5] Global pHash dedup", [py, str(TOOLS_DIR / "dedup_scan.py")], args.dry_run)

    print("=== ingest_pipeline complete ===", flush=True)


if __name__ == "__main__":
    main()
