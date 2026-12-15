#!/usr/bin/env python3
"""Portable, cloud-safe curation backup & restore for pictures-tools.

Exports ONLY irreplaceable / lightweight curation state (never binary thumbs or live SQLite WAL files)
into <log_dir>/../backups/ (e.g. Pictures/_Tools/backups/):
  - dup_ignored.json         (all 'Not Duplicates' pairs from SQLite)
  - catalog_snapshot.json.gz (gzipped metadata manifest of all indexed images)

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/backup_curation.py            # create/update backup
  ~/.venvs/pictures-tools/bin/python _Tools/backup_curation.py --restore  # restore dup_ignored into index.sqlite
"""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from config import cfg


def default_backup_dir() -> Path:
    return cfg.log_dir.parent / "backups"


def do_backup(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(f"file:{cfg.db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    # 1. Export dup_ignored (if table exists)
    has_ign = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dup_ignored'"
    ).fetchone() is not None
    ignored = []
    if has_ign:
        ignored = [
            {"path_a": r["path_a"], "path_b": r["path_b"], "created_at": r["created_at"]}
            for r in conn.execute("SELECT path_a, path_b, created_at FROM dup_ignored ORDER BY path_a, path_b")
        ]

    ign_path = out_dir / "dup_ignored.json"
    ign_payload = {
        "exported_at": datetime.now().isoformat(),
        "count": len(ignored),
        "pairs": ignored,
    }
    ign_path.write_text(json.dumps(ign_payload, indent=2), encoding="utf-8")

    # 2. Export compressed metadata catalog snapshot
    has_perc = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='perceptual'"
    ).fetchone() is not None
    if has_perc:
        rows = conn.execute("""
            SELECT i.rel_path, i.folder, i.filename, i.width, i.height, i.artist, i.title,
                   i.description, i.medium, i.era, i.keywords, p.dom_hex, p.palette_json
            FROM images i LEFT JOIN perceptual p ON p.rel_path = i.rel_path
            ORDER BY i.rel_path
        """).fetchall()
    else:
        rows = conn.execute("""
            SELECT rel_path, folder, filename, width, height, artist, title,
                   description, medium, era, keywords
            FROM images ORDER BY rel_path
        """).fetchall()
    conn.close()

    snap_path = out_dir / "catalog_snapshot.json.gz"
    snap_payload = {
        "exported_at": datetime.now().isoformat(),
        "count": len(rows),
        "images": [dict(r) for r in rows],
    }
    with gzip.open(snap_path, "wt", encoding="utf-8") as gz:
        json.dump(snap_payload, gz, separators=(",", ":"))

    print(f"Backed up {len(ignored):,} ignored duplicate pair(s) -> {ign_path} ({ign_path.stat().st_size/1024:.1f} KiB)")
    print(f"Backed up {len(rows):,} image metadata records -> {snap_path} ({snap_path.stat().st_size/1024:.1f} KiB)")


def do_restore(out_dir: Path):
    ign_path = out_dir / "dup_ignored.json"
    if not ign_path.exists():
        raise SystemExit(f"No backup found at {ign_path}")
    data = json.loads(ign_path.read_text(encoding="utf-8"))
    pairs = data.get("pairs", [])
    conn = sqlite3.connect(cfg.db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS dup_ignored (
            path_a TEXT NOT NULL,
            path_b TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (path_a, path_b)
        )
    """)
    restored = 0
    for item in pairs:
        pa, pb = item["path_a"], item["path_b"]
        if pa > pb:
            pa, pb = pb, pa
        conn.execute(
            "INSERT OR IGNORE INTO dup_ignored (path_a, path_b, created_at) VALUES (?, ?, ?)",
            (pa, pb, item.get("created_at") or datetime.now().isoformat()),
        )
        restored += 1
    conn.commit()
    total = conn.execute("SELECT COUNT(*) FROM dup_ignored").fetchone()[0]
    conn.close()
    print(f"Restored {restored:,} pair(s) from {ign_path} ({total:,} total in dup_ignored).")


def main():
    ap = argparse.ArgumentParser(description="Backup or restore portable curation state (dup_ignored + metadata snapshot)")
    ap.add_argument("--out-dir", type=str, default="", help="Backup directory (default: <log_dir>/../backups)")
    ap.add_argument("--restore", action="store_true", help="Restore dup_ignored.json into index.sqlite")
    args = ap.parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else default_backup_dir()
    if args.restore:
        do_restore(out_dir)
    else:
        do_backup(out_dir)


if __name__ == "__main__":
    main()
