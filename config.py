"""Lightweight JSON-backed configuration loader for pictures-tools.

Search order (first found wins):
  1. $PICTURES_TOOLS_CONFIG environment variable
  2. ./pictures-tools.json (in current working directory)
  3. <script_dir>/pictures-tools.json
  4. ~/.config/pictures-tools/config.json

Zero config is required: if no file is found, sensible defaults apply using
the current working directory as `library_root`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULTS = {
    "library_root": ".",
    "cache_dir": "~/.cache/pictures-index",
    "inbox_dir": "_Inbox",
    "log_dir": "_Tools/logs",
    "port": 8765,
    "skip_top": ["_Tools", "_Inbox"],
    "exclude_prefixes": [],
    "hydrate_bin": "~/.venvs/pictures-tools/bin/gdrive-hydrate",
    "clip_model": "ViT-B-32",
    "clip_pretrained": "laion2b_s34b_b79k",
    "vlm_model": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
    "sync_host": "mini",
}


def _find_config_file() -> Path | None:
    env_p = os.environ.get("PICTURES_TOOLS_CONFIG")
    candidates = []
    if env_p:
        candidates.append(Path(env_p).expanduser())
    candidates.extend([
        Path.cwd() / "pictures-tools.json",
        Path(__file__).resolve().parent / "pictures-tools.json",
        Path.home() / ".config" / "pictures-tools" / "config.json",
    ])
    for p in candidates:
        if p.is_file():
            return p
    return None


@dataclass(frozen=True)
class Config:
    config_path: Path | None
    root: Path
    cache_dir: Path
    thumbs_dir: Path
    db_path: Path
    emb_path: Path
    centroid_path: Path
    phash_path: Path
    dup_path: Path
    inbox_dir: Path
    log_dir: Path
    port: int
    skip_top: frozenset[str]
    exclude_prefixes: tuple[str, ...]
    hydrate_bin: Path
    clip_model: str
    clip_pretrained: str
    vlm_model: str
    sync_host: str


def load_config() -> Config:
    raw = dict(DEFAULTS)
    cfg_file = _find_config_file()
    if cfg_file is not None:
        try:
            user = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(user, dict):
                raw.update({k: v for k, v in user.items() if v is not None})
        except Exception as e:
            print(f"[config] Warning: failed to parse {cfg_file}: {e}")

    # Allow env override for library root / cache dir
    if os.environ.get("PICTURES_ROOT"):
        raw["library_root"] = os.environ["PICTURES_ROOT"]
    if os.environ.get("PICTURES_CACHE"):
        raw["cache_dir"] = os.environ["PICTURES_CACHE"]
    if os.environ.get("PICTURES_SYNC_HOST"):
        raw["sync_host"] = os.environ["PICTURES_SYNC_HOST"]

    root = Path(raw["library_root"]).expanduser().resolve()
    cache_dir = Path(raw["cache_dir"]).expanduser().resolve()

    def _rel_or_abs(val: str) -> Path:
        p = Path(val).expanduser()
        return p.resolve() if p.is_absolute() else (root / p).resolve()

    inbox_dir = _rel_or_abs(raw["inbox_dir"])
    log_dir = _rel_or_abs(raw["log_dir"])
    hydrate_bin = Path(raw["hydrate_bin"]).expanduser()

    return Config(
        config_path=cfg_file,
        root=root,
        cache_dir=cache_dir,
        thumbs_dir=cache_dir / "thumbs",
        db_path=cache_dir / "index.sqlite",
        emb_path=cache_dir / "embeddings.npz",
        centroid_path=cache_dir / "folder_centroids.npz",
        phash_path=cache_dir / "phashes.npz",
        dup_path=cache_dir / "duplicates.json",
        inbox_dir=inbox_dir,
        log_dir=log_dir,
        port=int(raw["port"]),
        skip_top=frozenset(raw["skip_top"]),
        exclude_prefixes=tuple(raw["exclude_prefixes"]),
        hydrate_bin=hydrate_bin,
        clip_model=str(raw["clip_model"]),
        clip_pretrained=str(raw["clip_pretrained"]),
        vlm_model=str(raw["vlm_model"]),
        sync_host=str(raw["sync_host"]),
    )


cfg = load_config()
