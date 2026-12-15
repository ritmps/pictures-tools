#!/usr/bin/env python3
"""Targeted local MLX VLM repair pass for all indexed images lacking usable XMP Title/Description.

- Finds indexed images where both title and description are empty (or un-sluggable).
- Runs Qwen2.5-VL-7B-Instruct-4bit offline on M4 Pro.
- Writes lossless XMP/IPTC via exiftool, renames generic/hashed filenames, and updates
  index.sqlite + embeddings.npz in place.
"""
import json
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
for _k in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
    os.environ.pop(_k, None)

import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = 500_000_000
import pillow_heif

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rename_from_xmp as rfx
import semantic_tagger as st

pillow_heif.register_heif_opener()

ROOT = Path(".").resolve()
CACHE = Path.home() / ".cache" / "pictures-index"
DB_PATH = CACHE / "index.sqlite"
EMB_PATH = CACHE / "embeddings.npz"
LOG_FILE = ROOT / "_Tools" / "logs" / "repair_untagged.jsonl"

def main():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT rel_path, filename, title, description, keywords FROM images ORDER BY rel_path"
    ).fetchall()
    conn.close()

    targets = []
    for rel, fn, title, desc, kws in rows:
        p = ROOT / rel
        if not p.is_file():
            continue
        t = (title or "").strip()
        d = (desc or "").strip()
        if not t and not d:
            targets.append(p)
        elif rfx.match_generic(p.stem) and not rfx.make_slug(t, d):
            targets.append(p)

    print(f"Found {len(targets)} untagged / un-sluggable images to repair.", flush=True)
    if not targets:
        return

    print(f"Loading local MLX VLM: {st.DEFAULT_MODEL}", flush=True)
    t0 = time.time()
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    import exiftool

    model, processor = load(st.DEFAULT_MODEL)
    config = load_config(st.DEFAULT_MODEL)
    print(f"Model loaded in {time.time() - t0:.1f}s.", flush=True)

    repaired = 0
    renamed = 0
    errors = 0
    rename_map = {}
    start_ts = time.time()

    conn = sqlite3.connect(DB_PATH)
    with exiftool.ExifToolHelper() as et, tempfile.TemporaryDirectory() as td, LOG_FILE.open("a", encoding="utf-8") as logf:
        tmp_dir = Path(td)
        for idx, p in enumerate(targets, 1):
            rel = str(p.relative_to(ROOT))
            folder = str(p.parent.relative_to(ROOT))
            try:
                proxy = st.make_proxy(p, tmp_dir, max_dim=768)
                prompt_text = st.PROMPT_TEMPLATE.format(folder=folder, filename=p.name)
                formatted = apply_chat_template(processor, config, prompt_text, num_images=1)
                output = generate(model, processor, formatted, [str(proxy)], max_tokens=280, temperature=0.1, verbose=False)
                raw_text = output.text if hasattr(output, "text") else str(output)
                meta = st.extract_json(raw_text)
            except Exception as e:
                meta = {"error": str(e)}
                errors += 1

            final_path = rel
            write_err = None
            if isinstance(meta, dict) and "error" not in meta and "raw" not in meta:
                kws = []
                if meta.get("medium"): kws.append(meta["medium"])
                kws.extend(meta.get("style") or [])
                kws.extend(meta.get("subjects") or [])
                if meta.get("era"): kws.append(meta["era"])
                kws = list(dict.fromkeys(k.strip().lower() for k in kws if k and str(k).strip()))

                tags = {}
                if meta.get("artist"):
                    tags["XMP:Creator"] = meta["artist"]
                    tags["IPTC:By-line"] = meta["artist"]
                if meta.get("title"):
                    tags["XMP:Title"] = meta["title"]
                if meta.get("description"):
                    tags["XMP:Description"] = meta["description"]
                    tags["IPTC:Caption-Abstract"] = meta["description"]
                if kws:
                    tags["XMP:Subject"] = kws
                    tags["IPTC:Keywords"] = kws

                if tags:
                    try:
                        et.set_tags([str(p)], tags=tags, params=["-overwrite_original", "-q"])
                        repaired += 1
                    except Exception as e:
                        write_err = str(e)
                        errors += 1

                # Rename if generic/hashed
                if rfx.match_generic(p.stem):
                    slug = st.slugify(meta.get("suggested_slug") or meta.get("title") or "", max_len=55)
                    if slug and slug != "untitled":
                        new_name = rfx.pick_unique_name(p.parent, slug, p.suffix.lower(), p.name)
                        if new_name != p.name:
                            dst = p.with_name(new_name)
                            try:
                                os.rename(p, dst)
                                final_path = str(dst.relative_to(ROOT))
                                rename_map[rel] = final_path
                                renamed += 1
                            except OSError as e:
                                write_err = f"rename: {e}"

                # Update index.sqlite live
                conn.execute(
                    """UPDATE images SET rel_path=?, filename=?, artist=?, title=?, description=?,
                       medium=?, era=?, keywords=? WHERE rel_path=?""",
                    (
                        final_path, Path(final_path).name,
                        str(meta.get("artist") or ""), str(meta.get("title") or ""),
                        str(meta.get("description") or ""), str(meta.get("medium") or ""),
                        str(meta.get("era") or ""), ", ".join(kws), rel,
                    ),
                )
                conn.commit()

            logf.write(json.dumps({"src": rel, "dst": final_path, "err": write_err, "meta": meta}) + "\n")
            logf.flush()
            if idx % 20 == 0 or idx == len(targets) or idx <= 3:
                rate = (time.time() - start_ts) / idx
                eta = (rate * (len(targets) - idx)) / 60.0
                print(f"[{idx}/{len(targets)}] ({rate:.1f}s/img, ETA {eta:.1f}m) repaired={repaired} renamed={renamed} err={errors} | {final_path}", flush=True)

    conn.close()

    if rename_map and EMB_PATH.exists():
        d = np.load(EMB_PATH, allow_pickle=True)
        paths = [rename_map.get(str(x), str(x)) for x in d["rel_paths"]]
        np.savez_compressed(EMB_PATH, rel_paths=np.array(paths, dtype=object), folders=d["folders"], vectors=d["vectors"])
        print(f"Updated {len(rename_map)} paths in embeddings.npz", flush=True)

    print(f"DONE: repaired={repaired}/{len(targets)}, renamed={renamed}, errors={errors}", flush=True)

if __name__ == "__main__":
    main()
