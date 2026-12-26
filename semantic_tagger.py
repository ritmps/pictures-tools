#!/usr/bin/env python3
"""Local Apple Silicon VLM (mlx-vlm) semantic tagger & renamer.

- Runs Qwen2.5-VL-7B-Instruct-4bit locally via MLX.
- Writes lossless XMP/IPTC metadata via exiftool (preserving any existing fields & merging keywords).
- Renames ONLY generic-named files to clean `<short-slug>.<ext>` (no artist prefix, collision-safe).
- Fully resumable: streams every result to _Tools/logs/semantic_<tag>.jsonl and skips already-done paths.

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/semantic_tagger.py Artists --apply --rename-generic
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
for _k in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
    os.environ.pop(_k, None)

from PIL import Image
Image.MAX_IMAGE_PIXELS = 500_000_000
import pillow_heif

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import cfg
from rename_from_xmp import REDDIT_V0_RE, make_slug, match_generic

pillow_heif.register_heif_opener()

ROOT = cfg.root
LOG_DIR = cfg.log_dir
LOG_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
IMAGE_EXTS = {".jpg", ".png", ".gif", ".webp", ".tif", ".heic", ".avif"}
SKIP_INBOX_SUBS = {"_Inbox/_Duplicates", "_Inbox/_Broken", "_Inbox/_Trash"}


def is_local(p: Path) -> bool:
    try:
        st = p.lstat()
        return st.st_size > 0 and st.st_blocks > 0
    except OSError:
        return False


def is_generic_name(stem: str) -> bool:
    return match_generic(stem) is not None

def slugify(text: str, max_len: int = 55) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].strip("-") or "untitled"

def make_proxy(src: Path, tmp_dir: Path, max_dim: int = 768) -> Path:
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        out = tmp_dir / "proxy.jpg"
        im.save(out, "JPEG", quality=85)
        return out

def extract_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"raw": text}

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

PROMPT_TEMPLATE = """You are an art historian and visual archivist cataloging a personal visual reference library.
Context:
- Folder path: {folder}
- Original filename: {filename}

Analyze this image and return ONLY a valid JSON object (no markdown fences, no extra text) with these exact keys:
{{
  "artist": "Artist name (use folder name if it is an artist folder and matches, or identify if in _Misc; empty string if unknown)",
  "title": "Recognized artwork title if known, otherwise a concise 3-6 word descriptive title",
  "description": "1-2 concise sentences describing subject matter, composition, color palette, and visual style",
  "medium": "one of: painting, drawing, print, sculpture, photography, cartoon, illustration, collage, architecture, graphic-design, digital, mixed-media, other",
  "style": ["1 to 3 style/movement tags in lowercase"],
  "subjects": ["3 to 6 concrete visual subject/motif tags in lowercase (e.g. eye, hands, portrait, architecture, surreal, monochrome)"],
  "era": "approximate decade or period if discernible (e.g. 1960s, 17th century, contemporary), else empty string",
  "suggested_slug": "short lowercase kebab-case filename slug (3-5 words, NO artist name, NO file extension)"
}}"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", default="Artists", nargs="?")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sample", type=int, default=0, help="Process at most N files")
    parser.add_argument("--apply", action="store_true", help="Write XMP/IPTC metadata via exiftool")
    parser.add_argument("--rename-generic", action="store_true", help="Also rename generic-named files (requires --apply)")
    parser.add_argument("--skip-tagged", action="store_true", help="Skip files that already have XMP:Description embedded")
    parser.add_argument("--max-dim", type=int, default=768)
    args = parser.parse_args()

    target = (ROOT / args.target).resolve()
    tag = args.target.replace("/", "_")
    mode_tag = "applied" if args.apply else "dryrun"
    out_jsonl = LOG_DIR / f"semantic_{mode_tag}_{tag}.jsonl"

    # Load already-processed paths for resume support (only when not checking live XMP via --skip-tagged)
    done_paths = set()
    if not args.skip_tagged and out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    done_paths.add(rec.get("path"))
                    if rec.get("final_path"):
                        done_paths.add(rec["final_path"])
                except json.JSONDecodeError:
                    pass

    all_imgs = []
    for dp, dns, fns in os.walk(target):
        rel_dir = Path(dp).relative_to(ROOT)
        rel_dir_s = "" if rel_dir == Path(".") else str(rel_dir)
        if rel_dir_s in SKIP_INBOX_SUBS:
            dns[:] = []
            continue
        dns[:] = sorted(
            d for d in dns
            if not d.startswith(".")
            and (f"{rel_dir_s}/{d}" if rel_dir_s else d) not in SKIP_INBOX_SUBS
        )
        for fn in sorted(fns):
            if fn.startswith("."):
                continue
            p = Path(dp) / fn
            if p.suffix.lower() in IMAGE_EXTS and is_local(p):
                rel = str(p.relative_to(ROOT))
                if rel not in done_paths:
                    all_imgs.append(p)

    files = all_imgs[: args.sample] if args.sample > 0 else all_imgs
    print(f"Target: {args.target} | Candidates: {len(files)} (resume-skipped: {len(done_paths)})", flush=True)
    if not files:
        print("Nothing to do.", flush=True)
        return

    et = None
    existing_meta: dict[str, dict] = {}
    if args.apply or args.skip_tagged:
        import exiftool
        et = exiftool.ExifToolHelper()
        et.__enter__()

    tagged_ok = 0
    renamed_ok = 0
    already_ok = 0
    errors = 0

    try:
        # Batch-inspect embedded XMP/IPTC before loading the 7B VLM
        if et is not None and files:
            try:
                ex_batch = et.get_tags(
                    [str(p) for p in files],
                    tags=[
                        "XMP:Creator", "XMP:Title", "XMP:Description",
                        "IPTC:Caption-Abstract", "XMP:Subject", "IPTC:Keywords",
                    ],
                )
                for p, ex in zip(files, ex_batch):
                    existing_meta[str(p)] = ex or {}
            except Exception:
                pass

        # Fast path: when --skip-tagged is set, skip VLM for files that already have
        # both description and tags (and rename generic filenames directly from XMP if possible)
        need_vlm: list[Path] = []
        with out_jsonl.open("a", encoding="utf-8") as logf:
            for p in files:
                ex = existing_meta.get(str(p), {})
                has_desc = bool(str(ex.get("XMP:Description") or ex.get("IPTC:Caption-Abstract") or "").strip())
                has_tags = bool(ex.get("XMP:Subject") or ex.get("IPTC:Keywords"))
                generic_kind = match_generic(p.stem)

                if args.skip_tagged and has_desc and has_tags:
                    if args.apply and args.rename_generic and generic_kind:
                        if generic_kind == "reddit_v0_strip":
                            slug = REDDIT_V0_RE.match(p.stem).group(1).strip("-")[:65]
                        else:
                            slug = make_slug(
                                str(ex.get("XMP:Title") or ""),
                                str(ex.get("XMP:Description") or ex.get("IPTC:Caption-Abstract") or ""),
                            )
                        if slug:
                            new_name = pick_unique_name(p.parent, slug, p.suffix.lower(), p.name)
                            if new_name != p.name:
                                dst = p.with_name(new_name)
                                try:
                                    rel = str(p.relative_to(ROOT))
                                    os.rename(p, dst)
                                    final_path = str(dst.relative_to(ROOT))
                                    renamed_ok += 1
                                    logf.write(json.dumps({
                                        "path": rel,
                                        "final_path": final_path,
                                        "generic_name": True,
                                        "generic_kind": generic_kind,
                                        "xmp_written": False,
                                        "renamed_from_xmp": True,
                                    }) + "\n")
                                    logf.flush()
                                    print(f"[xmp-rename] {rel} -> {final_path}", flush=True)
                                except OSError as e:
                                    errors += 1
                                    print(f"[warn] rename failed for {p.name}: {e}", flush=True)
                            already_ok += 1
                            continue
                        # Generic filename with unusable existing title/desc: fall through to VLM for a clean slug
                    else:
                        already_ok += 1
                        continue

                need_vlm.append(p)

        if not need_vlm:
            print(
                f"All {already_ok} file(s) already have description & tags "
                f"(renamed={renamed_ok}, errors={errors}); skipping VLM load.",
                flush=True,
            )
            return

        print(f"Need VLM: {len(need_vlm)} (already tagged/described: {already_ok}, pre-renamed: {renamed_ok})", flush=True)
        print(f"Loading local MLX VLM: {args.model}", flush=True)
        t0 = time.time()
        from mlx_vlm import load, generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config

        model, processor = load(args.model)
        config = load_config(args.model)
        print(f"Model loaded in {time.time() - t0:.1f}s.", flush=True)

        start_ts = time.time()
        with tempfile.TemporaryDirectory() as td, out_jsonl.open("a", encoding="utf-8") as logf:
            tmp_dir = Path(td)
            for idx, p in enumerate(need_vlm, 1):
                rel = str(p.relative_to(ROOT))
                folder = str(p.parent.relative_to(ROOT))
                t1 = time.time()

                try:
                    proxy = make_proxy(p, tmp_dir, max_dim=args.max_dim)
                    prompt_text = PROMPT_TEMPLATE.format(folder=folder, filename=p.name)
                    formatted = apply_chat_template(processor, config, prompt_text, num_images=1)
                    output = generate(model, processor, formatted, [str(proxy)], max_tokens=280, temperature=0.1, verbose=False)
                    raw_text = output.text if hasattr(output, "text") else str(output)
                    meta = extract_json(raw_text)
                except Exception as e:
                    meta = {"error": str(e)}
                    errors += 1

                generic_kind = match_generic(p.stem)
                generic_flag = generic_kind is not None
                final_path = rel
                xmp_written = False
                write_err = None

                if args.apply and isinstance(meta, dict) and "error" not in meta and "raw" not in meta:
                    try:
                        # Reuse pre-read tags (or fetch fresh if missing) to preserve non-empty fields & merge keywords
                        ex = existing_meta.get(str(p))
                        if ex is None:
                            ex_list = et.get_tags(
                                [str(p)],
                                tags=["XMP:Creator", "XMP:Title", "XMP:Description", "IPTC:Caption-Abstract", "XMP:Subject", "IPTC:Keywords"],
                            )
                            ex = ex_list[0] if ex_list else {}

                        new_kw = []
                        if meta.get("medium"):
                            new_kw.append(meta["medium"])
                        new_kw.extend(meta.get("style") or [])
                        new_kw.extend(meta.get("subjects") or [])
                        if meta.get("era"):
                            new_kw.append(meta["era"])

                        existing_kw = []
                        for kfield in ("XMP:Subject", "IPTC:Keywords"):
                            v = ex.get(kfield)
                            if isinstance(v, list):
                                existing_kw.extend(str(x) for x in v)
                            elif isinstance(v, str) and v.strip():
                                existing_kw.append(v)

                        merged_kw = list(dict.fromkeys(
                            k.strip().lower() for k in (existing_kw + new_kw) if k and str(k).strip()
                        ))

                        tags_to_set = {}
                        if meta.get("artist") and not ex.get("XMP:Creator"):
                            tags_to_set["XMP:Creator"] = meta["artist"]
                            tags_to_set["IPTC:By-line"] = meta["artist"]
                        if meta.get("title") and not ex.get("XMP:Title"):
                            tags_to_set["XMP:Title"] = meta["title"]
                        if meta.get("description") and not (ex.get("XMP:Description") or ex.get("IPTC:Caption-Abstract")):
                            tags_to_set["XMP:Description"] = meta["description"]
                            tags_to_set["IPTC:Caption-Abstract"] = meta["description"]
                        if merged_kw:
                            tags_to_set["XMP:Subject"] = merged_kw
                            tags_to_set["IPTC:Keywords"] = merged_kw

                        if tags_to_set:
                            et.set_tags([str(p)], tags=tags_to_set, params=["-overwrite_original", "-q"])
                            xmp_written = True
                            tagged_ok += 1
                    except Exception as e:
                        write_err = str(e)
                        errors += 1

                    # Rename ONLY generic/random-string filenames to <slug>.<ext> (no artist prefix)
                    if args.rename_generic and generic_flag:
                        if generic_kind == "reddit_v0_strip":
                            slug = REDDIT_V0_RE.match(p.stem).group(1).strip("-")[:65]
                        elif meta.get("suggested_slug"):
                            slug = slugify(meta["suggested_slug"], max_len=55)
                        else:
                            slug = make_slug(str(meta.get("title") or ""), str(meta.get("description") or "")) or ""
                        if slug:
                            new_name = pick_unique_name(p.parent, slug, p.suffix.lower(), p.name)
                            if new_name != p.name:
                                dst = p.with_name(new_name)
                                try:
                                    os.rename(p, dst)
                                    final_path = str(dst.relative_to(ROOT))
                                    renamed_ok += 1
                                except OSError as e:
                                    write_err = f"rename: {e}"
                                    errors += 1

                rec = {
                    "path": rel,
                    "final_path": final_path,
                    "generic_name": generic_flag,
                    "generic_kind": generic_kind,
                    "xmp_written": xmp_written,
                    "write_err": write_err,
                    "elapsed_s": round(time.time() - t1, 2),
                    "meta": meta,
                }
                logf.write(json.dumps(rec) + "\n")
                logf.flush()

                if idx % 25 == 0 or idx == len(need_vlm) or idx <= 5:
                    elapsed = time.time() - start_ts
                    rate = elapsed / idx
                    eta_min = (rate * (len(need_vlm) - idx)) / 60.0
                    print(
                        f"[{idx}/{len(need_vlm)}] ({rate:.1f}s/img, ETA {eta_min:.1f}m) "
                        f"tagged={tagged_ok} renamed={renamed_ok} err={errors} | {final_path}",
                        flush=True,
                    )
    finally:
        if et is not None:
            et.__exit__(None, None, None)

    print(f"\nDONE: vlm_processed={len(need_vlm)}, already_ok={already_ok}, tagged={tagged_ok}, renamed={renamed_ok}, errors={errors}", flush=True)
    print(f"Log: {out_jsonl}", flush=True)

if __name__ == "__main__":
    main()
