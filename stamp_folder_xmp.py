#!/usr/bin/env python3
"""Batch-stamp XMP:HierarchicalSubject (and leaf folder keyword) across the library.

Matches the exact convention used by gallery_server.py:_sync_folder_xmp():
  - XMP:HierarchicalSubject = "Top|Sub|SubSub" (pipe-delimited folder path)
  - Merges lowercase leaf folder name into XMP:Subject and IPTC:Keywords
    (skipping generic container names like _Misc, Art, World, etc.).

Fast & idempotent:
  - Groups files by folder and inspects existing tags in batched exiftool calls.
  - Skips files that already have the exact HierarchicalSubject (and leaf keyword).
  - Writes updates in per-folder chunks using exiftool -@ argfiles, falling back
    to per-file writes if a chunk hits a corrupt/unsupported image.

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/stamp_folder_xmp.py --dry-run
  ~/.venvs/pictures-tools/bin/python _Tools/stamp_folder_xmp.py --apply
  ~/.venvs/pictures-tools/bin/python _Tools/stamp_folder_xmp.py --apply --bucket Art
"""
import argparse
import collections
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(".").resolve()
DB_PATH = Path.home() / ".cache" / "pictures-index" / "index.sqlite"
LOG_FILE = ROOT / "_Tools" / "logs" / "stamp_folder_xmp.jsonl"

SKIP_LEAF_TAGS = {
    "_misc", "misc", "_trash", "_duplicates", "to sort", "_inbox", "_tools",
    "_panels",
    "art", "world", "media", "personal", "archives",
    "animation", "comics", "graphic design", "humor", "scitech", "taxa",
}

CHUNK_SIZE = 100


def _as_list(val) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x) for x in val]
    return [str(val)]


def read_existing_tags(paths: list[Path]) -> dict[str, tuple[list[str], list[str]]]:
    """Return {abs_path_str: (hier_list, subject_list)} via a single batched exiftool call."""
    out: dict[str, tuple[list[str], list[str]]] = {}
    for i in range(0, len(paths), 200):
        chunk = paths[i : i + 200]
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            for p in chunk:
                tf.write(str(p) + "\n")
            argfile = tf.name
        try:
            proc = subprocess.run(
                [
                    "exiftool", "-j", "-q", "-m",
                    "-XMP:HierarchicalSubject", "-XMP:Subject",
                    "-@", argfile,
                ],
                capture_output=True,
                text=True,
            )
            if proc.stdout.strip():
                data = json.loads(proc.stdout)
                for item in data:
                    src = item.get("SourceFile")
                    if src:
                        hier = _as_list(item.get("HierarchicalSubject"))
                        subj = [s.strip().lower() for s in _as_list(item.get("Subject"))]
                        out[src] = (hier, subj)
        except Exception:
            pass
        finally:
            Path(argfile).unlink(missing_ok=True)
    return out


def build_exiftool_tag_args(hier: str, leaf: str) -> list[str]:
    args = [f"-XMP:HierarchicalSubject={hier}"]
    if leaf and leaf not in SKIP_LEAF_TAGS:
        args.extend([
            f"-XMP:Subject-={leaf}", f"-XMP:Subject+={leaf}",
            f"-IPTC:Keywords-={leaf}", f"-IPTC:Keywords+={leaf}",
        ])
    return args


def write_chunk(paths: list[Path], hier: str, leaf: str) -> tuple[int, list[tuple[Path, str]]]:
    """Write tags to a chunk of files in one exiftool call; fall back per-file on error."""
    tag_args = build_exiftool_tag_args(hier, leaf)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
        for p in paths:
            tf.write(str(p) + "\n")
        argfile = tf.name
    try:
        proc = subprocess.run(
            ["exiftool", "-overwrite_original", "-q", "-m", *tag_args, "-@", argfile],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return len(paths), []
    finally:
        Path(argfile).unlink(missing_ok=True)

    # Fallback: isolate failing files one by one
    ok = 0
    errs: list[tuple[Path, str]] = []
    for p in paths:
        proc = subprocess.run(
            ["exiftool", "-overwrite_original", "-q", "-m", *tag_args, str(p)],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            ok += 1
        else:
            msg = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
            errs.append((p, msg))
    return ok, errs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Write XMP tags (default is dry-run)")
    parser.add_argument("--bucket", default="", help="Only process a single top-level bucket")
    parser.add_argument("--prefix", default="", help="Only process rel_path starting with this prefix")
    args = parser.parse_args()

    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT rel_path, folder, top_bucket FROM images ORDER BY folder, rel_path"
    ).fetchall()
    conn.close()

    by_folder: dict[str, list[Path]] = collections.defaultdict(list)
    for rel, folder, top in rows:
        if args.bucket and top != args.bucket:
            continue
        if args.prefix and not rel.startswith(args.prefix):
            continue
        p = ROOT / rel
        if p.is_file():
            by_folder[folder].append(p)

    folders = sorted(by_folder.keys())
    total_files = sum(len(v) for v in by_folder.values())
    print(f"Scanning {total_files:,} files across {len(folders):,} folders (apply={args.apply})...", flush=True)

    t0 = time.time()
    already_ok = 0
    to_update_total = 0
    stamped = 0
    errors = 0
    processed_files = 0

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logf = LOG_FILE.open("a", encoding="utf-8") if args.apply else None

    try:
        for f_idx, folder in enumerate(folders, 1):
            paths = by_folder[folder]
            rel_parts = list(Path(folder).parts)
            if not rel_parts or rel_parts[0] in ("_Inbox", "_Tools"):
                continue
            hier = "|".join(rel_parts)
            leaf = rel_parts[-1].strip().lower()
            need_leaf = bool(leaf and leaf not in SKIP_LEAF_TAGS)

            existing = read_existing_tags(paths)
            todo: list[Path] = []
            for p in paths:
                cur_hier, cur_subj = existing.get(str(p), ([], []))
                hier_ok = (len(cur_hier) == 1 and cur_hier[0] == hier)
                leaf_ok = (not need_leaf) or (leaf in cur_subj)
                if hier_ok and leaf_ok:
                    already_ok += 1
                else:
                    todo.append(p)

            to_update_total += len(todo)

            if args.apply and todo:
                for i in range(0, len(todo), CHUNK_SIZE):
                    chunk = todo[i : i + CHUNK_SIZE]
                    ok, errs = write_chunk(chunk, hier, leaf)
                    stamped += ok
                    errors += len(errs)
                    for ep, msg in errs:
                        logf.write(json.dumps({
                            "rel": str(ep.relative_to(ROOT)),
                            "hier": hier,
                            "err": msg,
                        }) + "\n")
                if logf:
                    logf.flush()

            processed_files += len(paths)
            if f_idx % 25 == 0 or f_idx == len(folders):
                elapsed = time.time() - t0
                rate = processed_files / max(elapsed, 0.1)
                print(
                    f"[{f_idx}/{len(folders)} folders | {processed_files:,}/{total_files:,} files | "
                    f"{rate:.0f} files/s] ok={already_ok:,} todo={to_update_total:,} "
                    f"stamped={stamped:,} err={errors}",
                    flush=True,
                )
    finally:
        if logf:
            logf.close()

    if args.apply and stamped > 0:
        conn = sqlite3.connect(DB_PATH)
        db_updated = 0
        for folder in folders:
            leaf = Path(folder).name.strip().lower()
            if not leaf or leaf in SKIP_LEAF_TAGS:
                continue
            f_rows = conn.execute(
                "SELECT rel_path, keywords FROM images WHERE folder=?", (folder,)
            ).fetchall()
            for rel, kw_str in f_rows:
                kws = [k.strip() for k in (kw_str or "").split(",") if k.strip()]
                if leaf not in {k.lower() for k in kws}:
                    kws.append(leaf)
                    conn.execute("UPDATE images SET keywords=? WHERE rel_path=?", (", ".join(kws), rel))
                    db_updated += 1
        if db_updated > 0:
            conn.execute("INSERT INTO images_fts(images_fts) VALUES('rebuild')")
            conn.commit()
        conn.close()
        print(f"Synced leaf keywords into {db_updated:,} SQLite rows (FTS5 rebuilt).", flush=True)

    elapsed = time.time() - t0
    mode = "APPLIED" if args.apply else "DRY-RUN"
    print(
        f"\n=== {mode} complete in {elapsed/60:.1f} min ===\n"
        f"  Already up-to-date: {already_ok:,}\n"
        f"  Needed stamping:    {to_update_total:,}\n"
        f"  Stamped:            {stamped:,}\n"
        f"  Errors:             {errors}",
        flush=True,
    )


if __name__ == "__main__":
    main()
