# `pictures-tools` — Visual Reference Library & 2AFC CLIP Explorer

Lightweight, taxonomy-agnostic local curation, CLIP visual search, deduplication, and 2AFC guided exploration toolkit for personal or research image libraries.

## Quick Start (Any Image Folder)

```bash
git clone git@github.com:ritmps/pictures-tools.git
cd pictures-tools
uv sync                       # or: uv sync --extra vlm  (Apple Silicon VLM tagging)
```

Optional CLI dependencies: `exiftool` (`brew install exiftool`), plus `swiftc` if using macOS Google Drive FileProvider hydration (`hydrate.swift`).

### Zero-Config Usage
Run directly from any folder of images — folder trees, centroids, and search adapt automatically to your directory hierarchy:

```bash
cd ~/MyImages
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/build_index.py .
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/embed_index.py
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/gallery_server.py
# -> open http://127.0.0.1:8765
```

## Configuration (`pictures-tools.json`)

To point the tools at a custom root folder, cache directory, port, or exclusion list without `cd`ing around, copy [pictures-tools.example.json](pictures-tools.example.json) to `pictures-tools.json`:

```json
{
  "library_root": "~/Pictures",
  "cache_dir": "~/.cache/pictures-index",
  "inbox_dir": "_Inbox",
  "log_dir": "_Tools/logs",
  "port": 8765,
  "skip_top": ["_Tools", "_Inbox"],
  "exclude_prefixes": ["Datasets/Calibration"],
  "clip_model": "ViT-B-32",
  "clip_pretrained": "laion2b_s34b_b79k",
  "vlm_model": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
}
```

**Config lookup order** (first found wins):
1. `$PICTURES_TOOLS_CONFIG` environment variable
2. `./pictures-tools.json` (current working directory)
3. `<repo-or-tools-dir>/pictures-tools.json`
4. `~/.config/pictures-tools/config.json`

You can also override paths on the fly with `PICTURES_ROOT` and `PICTURES_CACHE` environment variables.

## Local Cache Layout (`cache_dir`)
- `index.sqlite` — SQLite + FTS5 metadata index
- `thumbs/` — 480px EXIF-transposed WebP thumbnails (transparent PNGs composited on white)
- `embeddings.npz` — float16 CLIP (`ViT-B-32`) visual embeddings
- `folder_centroids.npz` — normalized per-folder visual prototypes for auto-filing
- `phashes.npz` & `duplicates.json` — 64-bit pHash cache and global duplicate clusters

## Core Scripts
- `config.py` — Lightweight JSON/env config loader shared by all scripts.
- `ingest_pipeline.py <subdir> [--dry-run] [--hydrate] [--tag] [--embed] [--dedup] [--all] [--force-thumbs]` — Unified post-dump meta-script: normalizes extensions (`.jpeg`/`.jpg.jpeg` → `.jpg`, lowercase), sniffs extensionless files (moving exact sibling dups → `_Inbox/_Duplicates/`, broken HTML/Safari `bplist` stubs → `_Inbox/_Broken/`), converts non-XMP `.bmp`/`.pict` → lossless `.png`, and optionally runs VLM tagging, indexing, CLIP embedding, and dedup.
- `build_index.py <subdir> [--force-thumbs]` — Incrementally updates `index.sqlite` and EXIF-transposed WebP thumbnails.
- `embed_index.py` — Computes CLIP visual embeddings (MPS / CUDA / CPU) and updates `folder_centroids.npz`.
- `dedup_scan.py [--phash-max 4]` — Exact all-pairs 64-bit pHash scan across thumbnails (`duplicates.json`).
- `semantic_tagger.py <subdir> [--sample N] [--apply] [--rename-generic]` — Runs `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` locally on Apple Silicon to write lossless XMP/IPTC metadata and rename generic filenames.
- `auto_filer.py <image_or_folder> [--top 3]` — Suggests top-3 target folders using blended CLIP centroid + kNN voting.
- `audit_folder.py <subdir>` — Audits formats, resolutions, XMP/IPTC coverage, filename quality, and duplicates.
- `hydrate.swift` — macOS helper (`swiftc -O hydrate.swift -o ~/.venvs/pictures-tools/bin/gdrive-hydrate`) for Google Drive FileProvider on-demand hydration.
- `make-macos-app.sh [LIBRARY_ROOT] [APP_OUT_PATH]` — Builds a native double-clickable macOS app / folder droplet (`~/Applications/Pictures Gallery.app`) that starts `gallery_server.py` if needed and opens `http://127.0.0.1:8765` (dragging any folder onto the app switches the server to that folder).
- `gallery_server.py` — Local dark masonry browser at `http://127.0.0.1:8765`:
  - Full-text & CLIP visual search, tag chips, folder/subfolder filter, infinite scroll, lightbox with cached-thumb fallback, Reveal in Finder, and live refiling.
  - **Brainstorm** (`b`): seeded deterministic shuffle across the active filter/scope with infinite scroll.
  - **Explore (2AFC)** (`2`): keyboard-driven paired comparison (`a` Left, `s` Neither/escape, `d` Right, `z` Undo, `g` Show Matches, `r` Restart) steering through 512-D CLIP space within the active selection, with 2D PCA trajectory analysis and JSON export (`logs/trajectories/`).
  - **Inbox / Auto-File** (`3`), **Likely Misfiled** (`4`), and **Duplicates** (`5`) curation tabs.
  - Press **`?`** anywhere for the full keyboard shortcut overlay.
