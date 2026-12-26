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
import time
from datetime import datetime
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps, ImageStat
Image.MAX_IMAGE_PIXELS = 500_000_000
import pillow_heif
from config import cfg

pillow_heif.register_heif_opener()

ROOT = cfg.root
TOOLS_DIR = Path(__file__).resolve().parent
LOG_DIR = cfg.log_dir
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOG_DIR / "ingest_pipeline.jsonl"
DUP_DIR = cfg.inbox_dir / "_Duplicates"
BROKEN_DIR = cfg.inbox_dir / "_Broken"
TRASH_DIR = cfg.inbox_dir / "_Trash"
MASTERS_DIR = ROOT / "Archives" / "Source Masters"
HYDRATE_BIN = cfg.hydrate_bin
MASTER_EXT_GROUP = {
    ".exr": "HDR", ".hdr": "HDR",
    ".dng": "RAW", ".arw": "RAW",
    ".psd": "PSD", ".pxd": "PSD",
    ".pdf": "PDF",
    ".mp4": "Video", ".mov": "Video", ".m4v": "Video", ".webm": "Video", ".avi": "Video", ".mkv": "Video",
    ".m4a": "Audio", ".mp3": "Audio", ".wav": "Audio", ".aiff": "Audio", ".flac": "Audio", ".ogg": "Audio",
    ".usdz": "3D", ".usd": "3D", ".usda": "3D", ".usdc": "3D", ".obj": "3D", ".fbx": "3D", ".skp": "3D", ".glb": "3D",
    ".pptx": "Docs", ".key": "Docs",
    ".raw": "RawData",
}
PLACEHOLDER_STYLE = {
    "Audio":   ((168, 85, 247), "AUDIO"),
    "3D":      ((56, 189, 248), "3D ASSET"),
    "Docs":    ((251, 191, 36), "DECK / DOC"),
    "PSD":     ((96, 165, 250), "LAYERED"),
    "RawData": ((148, 163, 184), "RAW DATA"),
    "Video":   ((244, 114, 182), "VIDEO"),
}
SIDECAR_EXTS = {".xmp", ".aae"}

SKIP_TOP = cfg.skip_top
SKIP_PREFIXES = cfg.exclude_prefixes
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
IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff",
    ".heic", ".heif", ".avif", ".bmp", ".jp2",
}
GENERIC_PREFIXES = (
    "pinterest_", "png image", "jpeg image", "file_", "img_",
    "tumblr_", "unknown", "picture ", "screenshot ",
)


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
    target_rel = target.resolve().relative_to(ROOT.resolve())
    target_top = target_rel.parts[0] if target_rel.parts else None
    for dp, dns, fns in os.walk(target):
        rel = Path(dp).relative_to(ROOT)
        rel_s = "" if rel == Path(".") else str(rel)
        if rel.parts and rel.parts[0] in SKIP_TOP and rel.parts[0] != target_top:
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
            and not (not rel.parts and d in SKIP_TOP and d != target_top)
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


def _load_ui_font(size: int):
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf", "/Library/Fonts/Arial.ttf"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _render_placeholder_card(src: Path, dst: Path, grp: str, srgb_icc: bytes) -> bool:
    """Render a clean 800x800 dark placeholder icon card for non-visual media (audio, 3D, decks, etc.)."""
    import textwrap
    accent, kind_lbl = PLACEHOLDER_STYLE.get(grp, ((148, 163, 184), grp.upper()))
    ext_lbl = src.suffix.lstrip(".").upper() or "FILE"
    sz = src.stat().st_size if src.exists() else 0
    sz_lbl = f"{sz / 1e6:.2f} MB" if sz >= 1e6 else f"{max(1, sz // 1024)} KB"

    W = H = 800
    im = Image.new("RGB", (W, H), (15, 18, 24))
    dr = ImageDraw.Draw(im)
    # Subtle outer frame & top accent bar
    dr.rounded_rectangle([24, 24, W - 24, H - 24], radius=28, fill=(22, 27, 36), outline=(48, 58, 74), width=3)
    dr.rounded_rectangle([24, 24, W - 24, 42], radius=8, fill=accent)

    # Central circular badge with format extension
    cx, cy, r = W // 2, 290, 128
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(15, 18, 24), outline=accent, width=6)
    f_ext = _load_ui_font(64 if len(ext_lbl) <= 4 else 48)
    tb = dr.textbbox((0, 0), ext_lbl, font=f_ext)
    dr.text((cx - (tb[2] - tb[0]) // 2, cy - (tb[3] - tb[1]) // 2 - 6), ext_lbl, fill=accent, font=f_ext)

    # Category pill
    f_kind = _load_ui_font(26)
    kb = dr.textbbox((0, 0), kind_lbl, font=f_kind)
    kw, kh = kb[2] - kb[0], kb[3] - kb[1]
    px0, py0 = cx - kw // 2 - 20, 452
    dr.rounded_rectangle([px0, py0, px0 + kw + 40, py0 + kh + 18], radius=14, fill=(32, 40, 54), outline=accent, width=2)
    dr.text((cx - kw // 2, py0 + 7), kind_lbl, fill=(235, 240, 248), font=f_kind)

    # Wrapped filename
    f_name = _load_ui_font(30)
    lines = textwrap.wrap(src.stem, width=28)[:3]
    y = 530
    for line in lines:
        lb = dr.textbbox((0, 0), line, font=f_name)
        dr.text((cx - (lb[2] - lb[0]) // 2, y), line, fill=(235, 240, 248), font=f_name)
        y += 42

    # Footer metadata
    f_sub = _load_ui_font(22)
    foot = f"{src.suffix.lower()} · {sz_lbl} · archived in Source Masters"
    fb = dr.textbbox((0, 0), foot, font=f_sub)
    dr.text((cx - (fb[2] - fb[0]) // 2, H - 84), foot, fill=(140, 152, 170), font=f_sub)

    im.save(dst, "PNG", icc_profile=srgb_icc, optimize=True)
    return True


def _render_video_proxy(src: Path, dst: Path, srgb_icc: bytes) -> bool:
    """Grab a representative poster frame via ffmpeg and stamp a subtle VIDEO badge."""
    for seek in ("00:00:00.5", "00:00:00"):
        try:
            r = subprocess.run(
                ["ffmpeg", "-y", "-ss", seek, "-i", str(src), "-frames:v", "1", "-vf", "scale='min(1600,iw)':-2", str(dst)],
                capture_output=True, timeout=20,
            )
            if r.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
                with Image.open(dst) as im:
                    rgb = im.convert("RGB")
                    dr = ImageDraw.Draw(rgb)
                    lbl = f"▶ {src.suffix.lstrip('.').upper()}"
                    f = _load_ui_font(max(18, min(32, rgb.width // 28)))
                    tb = dr.textbbox((0, 0), lbl, font=f)
                    tw, th = tb[2] - tb[0], tb[3] - tb[1]
                    pad = 12
                    dr.rounded_rectangle([16, 16, 16 + tw + 2 * pad, 16 + th + 2 * pad], radius=8, fill=(15, 18, 24), outline=(244, 114, 182), width=2)
                    dr.text((16 + pad, 16 + pad - 2), lbl, fill=(244, 114, 182), font=f)
                    rgb.save(dst, "PNG", icc_profile=srgb_icc, optimize=True)
                return True
        except Exception:
            pass
    return False


def _render_hdr_proxy(src: Path, dst: Path, srgb_icc: bytes) -> bool:
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    import cv2
    raw = cv2.imread(str(src), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    tmp_tif = None
    if raw is None:
        # Use OpenImageIO to extract channels 0,1,2 to a temp float TIFF (handles multi-channel RenderMan EXRs)
        tmp_tif = dst.parent / f".{os.getpid()}_oiio.tif"
        try:
            r = subprocess.run(
                ["oiiotool", "--wildcardoff", str(src), "--ch", "0,1,2", "-d", "float", "-o", str(tmp_tif)],
                capture_output=True, timeout=25,
            )
            if r.returncode == 0 and tmp_tif.exists():
                raw = cv2.imread(str(tmp_tif), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        except Exception:
            raw = None
        finally:
            if tmp_tif and tmp_tif.exists():
                tmp_tif.unlink()
    if raw is None:
        try:
            r = subprocess.run(
                ["oiiotool", "--wildcardoff", str(src), "--ch", "0,1,2", "--clamp:min=0", "--colorconvert", "linear", "sRGB", "-d", "uint8", "-o", str(dst)],
                capture_output=True, timeout=25,
            )
            return r.returncode == 0 and dst.exists()
        except Exception:
            return False
    img = raw.astype(np.float32)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=2)
    elif img.shape[2] >= 3:
        img = img[:, :, :3][:, :, ::-1]  # BGR -> RGB
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    img = np.maximum(img, 0.0)
    lum = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    pos = lum[lum > 1e-6]
    if pos.size > 0:
        key = float(np.percentile(pos, 50))
        hi = float(np.percentile(pos, 99.5))
        if hi > 1.0:
            exposure = 0.18 / max(key, 1e-4)
            scaled = img * exposure
            img = scaled / (1.0 + scaled)
        elif hi > 0:
            img = np.clip(img / max(hi, 1e-5), 0.0, 1.0)
    srgb = np.where(img <= 0.0031308, 12.92 * img, 1.055 * np.power(np.clip(img, 0.0, 1.0), 1.0 / 2.4) - 0.055)
    out = (np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    im = Image.fromarray(out, mode="RGB")
    im.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
    im.save(dst, "PNG", icc_profile=srgb_icc, optimize=True)
    return True


def _render_sips_proxy(src: Path, dst: Path, try_ql: bool = False) -> bool:
    if not try_ql:
        try:
            r = subprocess.run(
                ["sips", "-s", "format", "png", "-Z", "2400", str(src), "--out", str(dst)],
                capture_output=True, timeout=25,
            )
            if r.returncode == 0 and dst.exists():
                return True
        except Exception:
            pass
    tmp_dir = dst.parent / ".ql_tmp"
    tmp_dir.mkdir(exist_ok=True)
    ok = False
    try:
        subprocess.run(
            ["qlmanage", "-t", "-s", "2048", "-o", str(tmp_dir), str(src)],
            capture_output=True, timeout=12,
        )
        ql_out = tmp_dir / (src.name + ".png")
        if ql_out.exists():
            shutil.move(str(ql_out), str(dst))
            ok = True
    except Exception:
        ok = False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return ok


def _render_pdf_proxy(src: Path, dst: Path) -> bool:
    prefix = dst.with_suffix("")
    try:
        r = subprocess.run(
            ["pdftoppm", "-png", "-r", "150", "-f", "1", "-l", "1", "-singlefile", str(src), str(prefix)],
            capture_output=True, timeout=25,
        )
        return r.returncode == 0 and dst.exists()
    except Exception:
        return False


def stage_inbox_masters(target: Path, dry_run: bool, lf) -> dict:
    """For _Inbox targets:
      1) Move orphaned .xmp/.aae sidecars (no sibling media file) -> _Inbox/_Trash/
      2) Render gallery-ready sRGB PNG proxies for .exr/.hdr/.dng/.arw/.psd/.pxd/.pdf,
         archive untouched originals -> Archives/Source Masters/{HDR,RAW,PSD,PDF}/,
         and stamp XMP:Source + XMP:Description pointers onto each PNG proxy.
    """
    stats = {"orphaned_sidecars": 0, "proxies_created": 0, "proxy_failed": 0}
    try:
        target.resolve().relative_to(cfg.inbox_dir.resolve())
    except ValueError:
        return stats

    srgb_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    files = list(walk_files(target))

    # 1) Orphaned sidecars
    non_sidecar_stems_by_dir: dict[Path, set[str]] = collections.defaultdict(set)
    for p in files:
        if p.suffix.lower() not in SIDECAR_EXTS:
            non_sidecar_stems_by_dir[p.parent].add(p.stem.lower())
    for p in files:
        if not p.exists() or p.suffix.lower() not in SIDECAR_EXTS:
            continue
        if p.stem.lower() not in non_sidecar_stems_by_dir[p.parent]:
            dst = unique_path(TRASH_DIR, p.stem, p.suffix)
            if not dry_run:
                TRASH_DIR.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(dst))
                log_event(lf, "trash_orphan_sidecar", p, dst)
            stats["orphaned_sidecars"] += 1

    # 2) Visual source masters -> Archives/Source Masters/ + PNG proxy with XMP pointer
    for p in files:
        if not p.exists() or not is_local(p):
            continue
        ext = p.suffix.lower()
        if ext not in MASTER_EXT_GROUP:
            continue
        grp = MASTER_EXT_GROUP[ext]
        master_dir = MASTERS_DIR / grp
        master_dst = unique_path(master_dir, p.stem, p.suffix)
        proxy_dst = unique_path(p.parent, p.stem, ".png")
        if dry_run:
            stats["proxies_created"] += 1
            continue
        if grp == "HDR":
            ok = _render_hdr_proxy(p, proxy_dst, srgb_icc)
        elif grp == "PDF":
            ok = _render_pdf_proxy(p, proxy_dst)
        elif grp == "Video":
            ok = _render_video_proxy(p, proxy_dst, srgb_icc) or _render_placeholder_card(p, proxy_dst, grp, srgb_icc)
        elif grp in ("Audio", "3D", "Docs", "RawData"):
            ok = _render_placeholder_card(p, proxy_dst, grp, srgb_icc)
        else:
            ok = _render_sips_proxy(p, proxy_dst, try_ql=(ext == ".pxd")) or _render_placeholder_card(p, proxy_dst, grp, srgb_icc)
        if not ok or not proxy_dst.exists():
            if proxy_dst.exists():
                proxy_dst.unlink()
            stats["proxy_failed"] += 1
            continue
        master_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(master_dst))
        master_rel = str(master_dst.relative_to(ROOT))
        tag = ext.lstrip(".")
        subprocess.run([
            "exiftool", "-q", "-overwrite_original",
            f"-XMP:Title={p.stem}",
            f"-XMP:Description=Source master ({tag.upper()}): {master_rel}",
            f"-XMP:Source={master_rel}",
            "-XMP:Subject+=source-master",
            f"-XMP:Subject+={tag}",
            str(proxy_dst),
        ], capture_output=True)
        log_event(lf, f"archive_master_{tag}", p, master_dst, f"proxy:{proxy_dst.relative_to(ROOT)}")
        stats["proxies_created"] += 1

    return stats


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inbox_keep_rank(p: Path) -> tuple:
    fn = p.name.lower()
    is_generic = int(fn.startswith(GENERIC_PREFIXES))
    return (is_generic, len(p.parts), len(p.name), str(p))


def _rgb_for_phash(im: Image.Image) -> Image.Image:
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return im.convert("RGB")


def stage_dedup_target(target: Path, dry_run: bool, lf) -> dict:
    """Fast lossless/safe dedup:
      1) Intra-target exact SHA-256 dedup (size-bucketed, keeps cleanest filename).
      2) When target is inside _Inbox, exact-visual (pHash == 0) check against the
         indexed library: moves _Inbox copy to _Inbox/_Duplicates/ only if the library
         already holds an equal-or-higher-resolution copy.
    """
    stats = {
        "intra_sha256_dups": 0,
        "lib_phash0_dups": 0,
        "lib_higher_res_kept": 0,
        "skipped_cloud": 0,
    }
    files = list(walk_files(target))

    # 1) Intra-target exact SHA-256 dedup
    by_size: dict[int, list[Path]] = collections.defaultdict(list)
    local_files: list[Path] = []
    for p in files:
        if not p.exists():
            continue
        if not is_local(p):
            stats["skipped_cloud"] += 1
            continue
        local_files.append(p)
        try:
            sz = p.lstat().st_size
            if sz > 0:
                by_size[sz].append(p)
        except OSError:
            pass

    removed: set[Path] = set()
    for sz, group in by_size.items():
        if len(group) < 2:
            continue
        by_hash: dict[str, list[Path]] = collections.defaultdict(list)
        for p in group:
            try:
                by_hash[_sha256_file(p)].append(p)
            except OSError:
                pass
        for h, dups in by_hash.items():
            if len(dups) < 2:
                continue
            dups.sort(key=_inbox_keep_rank)
            keeper = dups[0]
            keeper_rel = str(keeper.relative_to(ROOT))
            for dup in dups[1:]:
                dst = unique_path(DUP_DIR, dup.stem, dup.suffix)
                if not dry_run:
                    DUP_DIR.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dup), str(dst))
                    log_event(lf, "move_exact_inbox_dup", dup, dst, f"kept:{keeper_rel}")
                removed.add(dup)
                stats["intra_sha256_dups"] += 1

    # 2) Against-library pHash == 0 check (only when target is _Inbox or a subfolder of _Inbox)
    in_inbox = False
    try:
        target.resolve().relative_to(cfg.inbox_dir.resolve())
        in_inbox = True
    except ValueError:
        in_inbox = False

    if in_inbox and cfg.db_path.exists() and cfg.phash_path.exists():
        conn = sqlite3.connect(cfg.db_path)
        db_rows = conn.execute("SELECT rel_path, thumb_name, width, height FROM images").fetchall()
        conn.close()

        pd = np.load(cfg.phash_path, allow_pickle=True)
        thumb_to_hash = {str(tn): bytes(b) for tn, b in zip(pd["thumb_names"], pd["hash_bytes"])}

        lib_by_phash: dict[bytes, list[tuple[str, int]]] = collections.defaultdict(list)
        for rp, tn, w, h in db_rows:
            hb = thumb_to_hash.get(tn)
            if hb is not None:
                lib_by_phash[hb].append((rp, (w or 0) * (h or 0)))

        for p in local_files:
            if p in removed or not p.exists():
                continue
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                with Image.open(p) as im:
                    rgb = _rgb_for_phash(im)
                    w, h = rgb.size
                    # Skip solid/blank images so they don't collide at pHash == 0
                    if max(ImageStat.Stat(rgb).stddev) <= 2.0:
                        continue
                    hb = np.packbits(imagehash.phash(rgb).hash.flatten().astype(np.uint8)).tobytes()
            except Exception:
                continue

            matches = lib_by_phash.get(hb)
            if not matches:
                continue
            best_rel, best_px = max(matches, key=lambda x: x[1])
            my_px = w * h
            if best_px > 0 and best_px >= my_px:
                dst = unique_path(DUP_DIR, p.stem, p.suffix)
                if not dry_run:
                    DUP_DIR.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(p), str(dst))
                    log_event(lf, "move_lib_phash0_dup", p, dst, f"lib:{best_rel} ({best_px}>={my_px})")
                stats["lib_phash0_dups"] += 1
            else:
                stats["lib_higher_res_kept"] += 1

    return stats


def run_step(label: str, cmd: list[str], dry_run: bool):
    print(f"{label}: {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def flush_log_buffer(buf: io.StringIO):
    payload = buf.getvalue()
    if not payload:
        return
    for attempt in range(3):
        try:
            with LOG_PATH.open("a", encoding="utf-8") as lf:
                lf.write(payload)
            return
        except OSError as e:
            if e.errno == 11 and attempt < 2:  # EDEADLK on Google Drive FileProvider
                time.sleep(0.5 * (attempt + 1))
                continue
            fallback = cfg.cache_dir / LOG_PATH.name
            try:
                fallback.parent.mkdir(parents=True, exist_ok=True)
                with fallback.open("a", encoding="utf-8") as ff:
                    ff.write(payload)
                print(f"[warn] {LOG_PATH} hit {e}; wrote {payload.count(chr(10))} log line(s) to {fallback}", flush=True)
            except OSError as e2:
                print(f"[warn] failed to write ingest log ({e}; fallback {e2})", flush=True)
            return


def main():
    ap = argparse.ArgumentParser(description="Unified Pictures library ingest & maintenance pipeline")
    ap.add_argument("target", nargs="?", default="_Inbox", help="Target directory relative to Pictures root (default: _Inbox)")
    ap.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
    ap.add_argument("--hydrate", action="store_true", help="Hydrate cloud-only files in target before sniffing/converting")
    ap.add_argument("--force-thumbs", action="store_true", help="Force regeneration of WebP thumbnails in build_index.py")
    ap.add_argument("--tag", action="store_true", help="Run local VLM semantic_tagger.py (--apply --rename-generic --skip-tagged)")
    ap.add_argument("--skip-tag", action="store_true", help="Skip VLM tagging/renaming even on _Inbox")
    ap.add_argument("--embed", action="store_true", help="Run embed_index.py to update CLIP embeddings")
    ap.add_argument("--dedup", action="store_true", help="Run dedup_scan.py to refresh duplicates.json")
    ap.add_argument("--all", action="store_true", help="Enable --tag, --embed, and --dedup")
    ap.add_argument("--skip-index", action="store_true", help="Skip build_index.py step")
    args = ap.parse_args()

    target = (ROOT / args.target).resolve()
    if not target.exists():
        print(f"ERROR: target does not exist: {target}", file=sys.stderr)
        sys.exit(1)

    is_inbox = False
    try:
        target.relative_to(cfg.inbox_dir.resolve())
        is_inbox = True
    except ValueError:
        is_inbox = False

    py = sys.executable
    mode = "DRY RUN" if args.dry_run else "APPLY"
    print(f"=== ingest_pipeline ({mode}) on {args.target} ===", flush=True)

    log_buf = io.StringIO()
    s1 = stage_extensions(target, args.dry_run, args.hydrate, log_buf)
    print(f"[1/5] Extensions & hygiene: {s1}", flush=True)

    s2 = stage_convert_nonxmp(target, args.dry_run, log_buf)
    print(f"[2/5] Non-XMP (.bmp/.pict -> .png): {s2}", flush=True)

    s2a = stage_inbox_masters(target, args.dry_run, log_buf)
    print(f"[2a/5] Inbox sidecars & source masters (HDR/RAW/PSD/PDF -> PNG proxy): {s2a}", flush=True)

    s2b = stage_dedup_target(target, args.dry_run, log_buf)
    print(f"[2b/5] Inbox/target dedup (SHA-256 + library pHash==0): {s2b}", flush=True)

    flush_log_buffer(log_buf)

    run_tag = (args.tag or args.all or is_inbox) and not args.skip_tag
    if run_tag:
        run_step(
            "[3/5] VLM tagging, AI description & generic rename",
            [py, str(TOOLS_DIR / "semantic_tagger.py"), args.target, "--apply", "--rename-generic", "--skip-tagged"],
            args.dry_run,
        )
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
