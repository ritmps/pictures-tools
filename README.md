# `pictures-tools` — Visual Reference Library, Perceptual Browser & 2AFC CLIP Explorer

A fast, taxonomy-agnostic local curation and exploration toolkit for personal or research image libraries (tested up to 25,000+ images). Works on any nested folder of images—folder trees, CLIP centroids, color palettes, and search adapt automatically to your directory hierarchy.

![Pictures Gallery Browser with OKLab Perceptual Sidebar](assets/screenshot-gallery.jpg)

## Highlights
- **Dark Masonry Browser** (`http://127.0.0.1:8765`, localhost-only by default; set `PICTURES_BIND_ALL=1` for LAN/Tailscale) with stable shortest-column layout (zero scroll reshuffling), infinite scroll, collapsible left sidebar (`[`), mobile-scrollable Tools menu, and full-size **Lightbox** (`Z`) with **1:1 actual-pixel zoom**.
- **Multi-Modal Search & Similarity:** Full-text SQLite FTS5 (`Keyword / Tag`), 512-D **CLIP** natural-language visual search (`Visual (CLIP)`), and **More Like This** (`m`) / **Match Palette** with a 3-way **`CLIP` / `Palette` / `Blend`** sidebar toggle (weighted symmetric Chamfer OKLab ΔE across 3-swatch palettes).
- **Chromaticity Plot (`3`) & OKLab Perceptual Explorer:** Interactive **CIE 1931 *xy*** (2° spectral locus, sRGB gamut triangle, D65 whitepoint), **OKLab *(a, b)***, and **OKLCH *Hue × Lightness*** scatter plots with hover previews and click-to-find-nearest; plus sidebar Hue × Lightness canvas, Chroma (`B&W / Color / Vivid`), Lightness key (`Dark / Mid / Light`), Aspect, Complexity, and CLIP Centroid Typicality.
- **2AFC Guided Explore (`2`):** Keyboard-driven paired comparison (`a` Left, `s` Neither, `d` Right, `z` Undo, `g` Show Matches) steering through 512-D CLIP space with 2D PCA trajectory analysis.
- **Inbox Preflight & Auto-File (`4`):** Mandatory `_Inbox` preflight runs extension hygiene, master archival, dedup, local VLM tagging/AI descriptions (when missing), and random-string/generic filename renaming before CLIP-assisted filing.
- **CLIP-Gated Visual Deduplication (`5`):** Exact all-pairs 64-bit pHash scan with CLIP similarity gating and persistent **Not Duplicates (Keep All)** memory.
- **Live Detail Curation, AI Upscaling & Multi-Select:** Inline Title/Artist/Description editing (`e`), `+ Tag` (`t`) / `×` tag removal, manual `Rename` (`r`), `Auto-Rename` (`a`), single-image local VLM `Re-tag` (`v`), local Apple Silicon MPS tiled AI **Upscale** (`2× / 4×` via `spandrel` with `4x_NMKD-Siax_200k` and `RealESRGAN_x4plus_anime_6B`, archiving originals and preserving XMP/IPTC), and `Option`/`⌘`+Click multi-select for batch tagging & moving.
- **Analysis Artifacts:** 12k × 12k 2D UMAP visual atlases (`clip_atlas.py`) and Mathematica / GraphML folder-centroid semantic networks (`export_centroid_graph.py`).

---

## Prerequisites

1. **Python & [`uv`](https://docs.astral.sh/uv/):**
   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Optional CLI tools** (recommended on macOS via Homebrew):
   ```bash
   brew install exiftool          # Required for writing XMP/IPTC tags, inline Edit/Tag, and VLM tagging
   brew install openimageio ffmpeg poppler  # Optional: auto-proxy EXR/HDR, video, and PDF files in _Inbox
   ```

---

## Quick Start (5 Minutes on Any Image Folder)

### 1. Clone and install dependencies
```bash
git clone https://github.com/ritmps/pictures-tools.git
cd pictures-tools
uv sync
```
Optional extras:
```bash
uv sync --extra atlas          # Adds umap-learn for 2D UMAP visual atlases
uv sync --extra vlm            # Adds mlx-vlm + pyexiftool for local Apple Silicon VLM tagging
uv sync --extra hdr            # Adds opencv-python-headless for EXR/HDR tonemapping
```

### 2. Index, embed, and launch on your image folder
Point at any directory of images (e.g., `~/Pictures`):
```bash
cd ~/Pictures

# 1. Build SQLite + FTS5 metadata index and 480px WebP thumbnails
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/build_index.py .

# 2. Compute 512-D CLIP embeddings & per-folder centroids (uses Apple Silicon MPS / CUDA / CPU)
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/embed_index.py

# 3. Compute OKLab dominant palettes, CIE xy, lightness, chroma & complexity (~15–30s)
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/perceptual_index.py

# 4. (Optional) Scan for visual duplicates
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/dedup_scan.py

# 5. Launch the local web gallery
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/gallery_server.py
```
Open **http://127.0.0.1:8765** in your browser. Press **`?`** anywhere for the full keyboard shortcut overlay.

> **Tip:** All caches (`index.sqlite`, `thumbs/`, `embeddings.npz`, `folder_centroids.npz`, `perceptual.npz`, `duplicates.json`) are stored locally in `~/.cache/pictures-index/`—never inside your image folder, so cloud-synced folders (Google Drive, iCloud, Dropbox) stay clean.

---

## Everyday Workflow & Shortcuts

- **Moving / Tagging / Renaming inside the browser:** Updates `index.sqlite`, FTS5, and embedded XMP/IPTC immediately. When CLIP embeddings drift out of sync, an **amber dot** appears on **`Tools ▾`**—click **Tools ▾ → Update CLIP Embeddings** at the end of a session to catch up in seconds.
- **Adding new images:** Drop them into an `_Inbox/` subfolder inside your library root and open the **Inbox** tab (`3`). Run **Tools ▾ → Ingest & Clean `_Inbox`** first if you have mixed extensions (`.jpeg`, extensionless files), HDR/EXR/RAW/PSD/PDF masters, or video/audio files.
- **Multi-select batch actions:** Hold **`Option` (or `⌘`) + Click** on Gallery cards (or **`Shift + Click`** for a range) to open the floating bottom bar for **+ Tag All** and **Move All**.
- **Detail Modal shortcuts:** `←`/`→` step · `e` edit title/artist/description · `t` add tag · `r` rename · `a` auto-rename from metadata · `v` re-tag with local VLM · `m` More Like This · `c` copy path · `f` reveal in Finder · `Esc` close.
- **Pane-reactive Brainstorm (`b`):** Shuffles the active Gallery selection (or try **Stratified** in the sidebar for balanced round-robin across folders), Inbox queue, or Duplicate clusters.

---

## Configuration (`pictures-tools.json`)

Copy [pictures-tools.example.json](pictures-tools.example.json) to `pictures-tools.json` to customize your library root, cache directory, excluded folders, or models without `cd`ing around:

```json
{
  "library_root": "~/Pictures",
  "cache_dir": "~/.cache/pictures-index",
  "inbox_dir": "_Inbox",
  "log_dir": "_Tools/logs",
  "port": 8765,
  "skip_top": ["_Tools", "_Inbox", "Archives", "Assets"],
  "exclude_prefixes": [],
  "clip_model": "ViT-B-32",
  "clip_pretrained": "laion2b_s34b_b79k",
  "vlm_model": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
}
```

**Config lookup order** (first found wins):
1. `$PICTURES_TOOLS_CONFIG` environment variable
2. `./pictures-tools.json` (current working directory)
3. `<repo-dir>/pictures-tools.json`
4. `~/.config/pictures-tools/config.json`

You can also override paths on the fly with `PICTURES_ROOT` and `PICTURES_CACHE`.

---

## Optional: Visual Atlases & Mathematica Network Export

```bash
# 2D UMAP scatter map, 12k organic micro-thumbnail galaxy, and 12k zero-overlap packed mosaic
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/clip_atlas.py

# Export MST-connected folder-centroid semantic graph (.wl for Mathematica + .graphml)
uv run --project /path/to/pictures-tools python /path/to/pictures-tools/export_centroid_graph.py
```
Outputs are written to `~/.cache/pictures-index/atlas/`.

## Optional: macOS Native App Droplet
```bash
./make-macos-app.sh ~/Pictures ~/Applications/"Pictures Gallery.app"
```
Double-clicking the app starts `gallery_server.py` if needed and opens `http://127.0.0.1:8765`. Dragging any other image folder onto the app switches the server to that folder.

---

## Core Scripts Reference
| Script | Purpose |
|---|---|
| `gallery_server.py` | Local dark masonry web server, search, sidebar filters, Inbox, Dups, 2AFC Explore, and Tools runner |
| `build_index.py <dir> [--force-thumbs]` | Incrementally builds `index.sqlite` (FTS5) and 480px EXIF-transposed WebP thumbnails |
| `embed_index.py` | Computes 512-D CLIP embeddings (`embeddings.npz`) and folder centroids (`folder_centroids.npz`) |
| `perceptual_index.py [--force]` | Computes chroma-scaled OKLab 3-color palettes, CIE $xy$, lightness, chroma, complexity, and aspect (`perceptual.npz` + SQLite) |
| `upscale_image.py <path> [--model art\|anime] [--scale 2\|4]` | Local MPS/CUDA tiled AI super-resolution via `spandrel` (`4x_NMKD-Siax_200k` / `RealESRGAN_x4plus_anime_6B`), archiving originals and preserving XMP/IPTC |
| `dedup_scan.py [--phash-max 4] [--min-clip 0.85]` | All-pairs 64-bit pHash + CLIP-gated duplicate clustering (`duplicates.json`) |
| `ingest_pipeline.py <dir> [--dry-run]` | Normalizes extensions, sniffs extensionless files, archives HDR/RAW/PSD/PDF/Video/Audio masters, dedups, and runs mandatory VLM tagging/description/generic-renaming on `_Inbox` |
| `semantic_tagger.py` / `repair_untagged.py` / `retag_single.py` | Local Apple Silicon MLX VLM (`Qwen2.5-VL`) XMP/IPTC taggers |
| `stamp_folder_xmp.py` / `rename_from_xmp.py` | Batch folder-hierarchy XMP stamping and metadata-based generic filename renaming |
| `clip_atlas.py` / `export_centroid_graph.py` | 2D UMAP micro-thumbnail atlases and Mathematica/GraphML centroid network exporters |
| `backup_curation.py [--restore]` | Cloud-safe portable backup & restore of `dup_ignored.json` and gzipped metadata catalog snapshot |
| `audit_folder.py` / `auto_filer.py` | CLI folder health audit and CLIP auto-filing suggester |
