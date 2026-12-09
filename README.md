# Pictures Library Curation Toolkit (`_Tools/`)

Scripts, logs, and local visual-search/curation tools for the personal visual reference library.

## Environment
- **Python venv (outside Google Drive):** `~/.venvs/pictures-tools` (`va pictures-tools` to activate)
- **CLI dependencies:** `exiftool`, `vips`, `magick`, `sips`, `file`, `~/.venvs/pictures-tools/bin/gdrive-hydrate`
- **Local index & thumbnail cache (outside Google Drive):** `~/.cache/pictures-index/`
  - `index.sqlite` — SQLite + FTS5 metadata index
  - `thumbs/` — 480px WebP thumbnails for instant offline masonry browsing
  - `embeddings.npz` — float16 CLIP (`ViT-B-32`) visual embeddings
  - `folder_centroids.npz` — normalized per-folder visual prototypes for auto-filing

## Scripts

### Phase 1 — Hygiene & Normalization
- `hydrate.swift` → compiled to `~/.venvs/pictures-tools/bin/gdrive-hydrate`
  - Uses macOS `FileManager.startDownloadingUbiquitousItem(at:)` (and `--evict`) to hydrate/evict Google Drive FileProvider placeholders cleanly from CLI scripts.
- `phase1a_cleanup.py` — Removes `.dtrash`, `_Sorter`, DigiKam DBs, `.Bridge*` dotfiles, and 0-byte images (logged to `logs/phase1a_deleted.txt`).
- `phase1b_normalize_exts.py` — Normalizes extensions to canonical lowercase (`.jpg`, `.tif`, `.png`, etc.) with collision protection (logged to `logs/phase1b_renames.jsonl`).
- `phase1c_sniff_noext.py [subdir]` — Auto-hydrates extensionless files, sniffs MIME/magic bytes, and appends canonical extensions.
- `phase1c_convert_legacy.py [subdir]` — Converts legacy `.pict`/`.fpx` to verified lossless `.png` (note: check `logs/pict_restore_from_gdrive_trash.txt` for QuickDraw PICTs that macOS `sips` rendered blank).

### Phase 2 — Taxonomy & Audit
- `audit_folder.py <subdir>` — Full audit (formats, resolutions, existing XMP/IPTC, filename quality, exact SHA-256 & perceptual pHash duplicates).
- `artists_cleanup.py` — Normalized `Artists/` subfolders to `First Last`, archived stray Safari URL `bplist`s, and removed exact SHA-256 duplicates.
- `migrate_taxonomy.py [--apply] [--skip-artists]` — Migrates the 47-folder root into the clean 10-bucket taxonomy (`Art`, `Graphic Design`, `Comics & Humor`, `Media`, `World`, `Science & Teaching`, `Assets & Libraries`, `Archives`, `Personal`, plus `_Inbox` and `_Tools`).
- `pinterest_ingest.py [--embed-only | --apply] [--board <name>]` — Reads `pinterest-scraper/downloads/` JSON sidecars (title, auto_alt_text, source URL, board) and embeds them into XMP/IPTC, optionally merging into mainline folders with SHA-256 dedup.

### Phase 3 — Local VLM Tagging, Visual Browser & Auto-Filing
- `semantic_tagger.py <subdir> [--sample N] [--apply] [--rename-generic]`
  - Runs `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` locally on Apple Silicon.
  - Writes lossless XMP/IPTC (`XMP:Creator`, `XMP:Title`, `XMP:Description`, `XMP:Subject`, `IPTC:Keywords`), preserving existing fields and merging keywords.
  - Renames **generic filenames only** to `<short-slug>.<ext>`. Resumable via `logs/semantic_applied_<subdir>.jsonl`.
- `ingest_pipeline.py <subdir> [--dry-run] [--hydrate] [--tag] [--embed] [--dedup] [--all] [--force-thumbs]` — Unified post-dump meta-script: normalizes extensions (`.jpeg`/`.jpg.jpeg` → `.jpg`, lowercase), sniffs extensionless files (appending canonical ext, moving exact sibling dups → `_Inbox/_Duplicates/`, broken HTML/Safari `bplist` stubs → `_Inbox/_Broken/`), converts non-XMP `.bmp`/`.pict` → lossless `.png`, and optionally runs VLM tagging, indexing, CLIP embedding, and dedup.
- `build_index.py <subdir> [--force-thumbs]` — Incrementally updates `~/.cache/pictures-index/index.sqlite` and EXIF-transposed WebP thumbnails.
- `embed_index.py` — Computes CLIP (`ViT-B-32`) visual embeddings on MPS and updates `folder_centroids.npz`.
- `dedup_scan.py` — Scans for exact SHA-256 and perceptual pHash duplicate clusters (`duplicates.json`).
- `auto_filer.py <image_or_folder> [--top 3]` — Suggests top-3 target folders for unsorted/binge downloads using blended CLIP centroid + kNN voting.
- `gallery_server.py` — Local Pinterest-style dark masonry browser at `http://127.0.0.1:8765`:
  - Full-text & CLIP visual search, tag chips, folder/subfolder filter, infinite scroll, lightbox, Reveal in Finder, and live refiling.
  - **Brainstorm** mode: seeded deterministic shuffle across the current filter/scope with infinite scroll.
  - **Explore (2AFC)** mode: keyboard-driven paired comparison (`A` Left, `S` Neither/escape, `D` Right, `Z` Undo, `G` Show Matches) steering through 512-D CLIP space within the active selection, with 2D PCA trajectory analysis and JSON export (`logs/trajectories/`).
  - **Inbox / Auto-File**, **Likely Misfiled**, and **Duplicates** curation tabs.

## Quick Commands
```bash
va pictures-tools
python _Tools/ingest_pipeline.py _Inbox --dry-run   # preview post-dump hygiene
python _Tools/ingest_pipeline.py Art/Artists --all  # full hygiene -> tag -> index -> embed -> dedup
python _Tools/build_index.py Art/Artists
python _Tools/embed_index.py
python _Tools/gallery_server.py          # -> http://127.0.0.1:8765
python _Tools/auto_filer.py _Inbox/To\ Sort --limit 25
```
