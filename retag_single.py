#!/usr/bin/env python3
"""Run local Apple Silicon MLX VLM (Qwen2.5-VL) on a single image, write XMP/IPTC, and update index.sqlite.

Runs as a short-lived subprocess so the 7B VLM weights are released immediately after tagging.
Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/retag_single.py <rel_path> [--hint "optional user hint"]
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
for _k in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
    os.environ.pop(_k, None)

from PIL import Image
Image.MAX_IMAGE_PIXELS = 500_000_000
import pillow_heif

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import cfg
import semantic_tagger as st

pillow_heif.register_heif_opener()


def main():
    ap = argparse.ArgumentParser(description="Re-tag a single image with local MLX VLM")
    ap.add_argument("rel_path", help="Relative path inside Pictures root")
    ap.add_argument("--hint", default="", help="Optional hint (e.g. subject or artist name)")
    args = ap.parse_args()

    p = (cfg.root / args.rel_path).resolve()
    if not str(p).startswith(str(cfg.root)) or not p.is_file():
        print(json.dumps({"ok": False, "error": f"File not found: {args.rel_path}"}))
        sys.exit(1)

    folder = str(p.parent.relative_to(cfg.root))
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    model, processor = load(st.DEFAULT_MODEL)
    config = load_config(st.DEFAULT_MODEL)

    with tempfile.TemporaryDirectory() as td:
        proxy = st.make_proxy(p, Path(td), max_dim=768)
        prompt_text = st.PROMPT_TEMPLATE.format(folder=folder, filename=p.name)
        if args.hint.strip():
            prompt_text += f"\nAdditional user hint: {args.hint.strip()}"
        formatted = apply_chat_template(processor, config, prompt_text, num_images=1)
        output = generate(model, processor, formatted, [str(proxy)], max_tokens=280, temperature=0.1, verbose=False)
        raw_text = output.text if hasattr(output, "text") else str(output)
        meta = st.extract_json(raw_text)

    if not isinstance(meta, dict) or "error" in meta or "raw" in meta:
        print(json.dumps({"ok": False, "error": f"VLM parse failed: {raw_text[:200]}"}))
        sys.exit(1)

    # Merge new VLM keywords with any existing keywords in SQLite so manual tags aren't lost
    conn = sqlite3.connect(cfg.db_path)
    row = conn.execute("SELECT keywords FROM images WHERE rel_path = ?", (args.rel_path,)).fetchone()
    existing_kws = [k.strip().lower() for k in (row[0] or "").split(",") if k.strip()] if row else []

    new_kws = []
    if meta.get("medium"): new_kws.append(meta["medium"])
    new_kws.extend(meta.get("style") or [])
    new_kws.extend(meta.get("subjects") or [])
    if meta.get("era"): new_kws.append(meta["era"])
    if args.hint.strip():
        new_kws.append(args.hint.strip())
    merged_kws = list(dict.fromkeys(
        k.strip().lower() for k in (existing_kws + new_kws) if k and str(k).strip()
    ))

    artist = str(meta.get("artist") or "").strip()
    title = str(meta.get("title") or "").strip()
    desc = str(meta.get("description") or "").strip()
    medium = str(meta.get("medium") or "").strip()
    era = str(meta.get("era") or "").strip()

    cmd = ["exiftool", "-q", "-overwrite_original"]
    if artist:
        cmd.extend([f"-XMP:Creator={artist}", f"-IPTC:By-line={artist}"])
    if title:
        cmd.append(f"-XMP:Title={title}")
    if desc:
        cmd.extend([f"-XMP:Description={desc}", f"-IPTC:Caption-Abstract={desc}"])
    if merged_kws:
        cmd.extend(["-XMP:Subject=", "-IPTC:Keywords="])
        for kw in merged_kws:
            cmd.extend([f"-XMP:Subject+={kw}", f"-IPTC:Keywords+={kw}"])
    cmd.append(str(p))
    subprocess.run(cmd, capture_output=True)

    kw_str = ", ".join(merged_kws)
    conn.execute(
        """UPDATE images SET artist=?, title=?, description=?, medium=?, era=?, keywords=?
           WHERE rel_path=?""",
        (artist, title, desc, medium, era, kw_str, args.rel_path),
    )
    conn.commit()
    conn.close()

    print(json.dumps({
        "ok": True,
        "artist": artist,
        "title": title,
        "description": desc,
        "medium": medium,
        "era": era,
        "keywords": kw_str,
    }))


if __name__ == "__main__":
    main()
