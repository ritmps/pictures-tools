#!/usr/bin/env python3
"""Export the Pictures folder-centroid CLIP semantic network for Mathematica (.wl & .graphml).

Builds a mutual/union k-NN + MST-connected cosine similarity graph over all folder centroids
in ~/.cache/pictures-index/folder_centroids.npz, enriched with 2D UMAP folder median coords
from clip_atlas_coords.npz (if present).

Outputs (in ~/.cache/pictures-index/atlas/):
  - folder_centroids_graph.wl       (load with: g = Get["~/.cache/pictures-index/atlas/folder_centroids_graph.wl"])
  - folder_centroids_graph.graphml  (load with: Import["~/.cache/pictures-index/atlas/folder_centroids_graph.graphml"])

Usage:
  ~/.venvs/pictures-tools/bin/python _Tools/export_centroid_graph.py [--k 4] [--min-sim 0.72]
"""
from __future__ import annotations

import argparse
import collections
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from config import cfg

BUCKET_RGB = {
    "Graphic Design": (0.376, 0.647, 0.980),
    "World":          (0.204, 0.827, 0.600),
    "SciTech":        (0.984, 0.749, 0.141),
    "Media":          (0.957, 0.447, 0.714),
    "Art":            (0.753, 0.518, 0.988),
    "Comics":         (0.973, 0.443, 0.443),
    "Animation":      (0.176, 0.831, 0.749),
    "Taxa":           (0.639, 0.902, 0.208),
    "Funny":          (0.984, 0.573, 0.235),
}
FALLBACK_RGB = [
    (0.220, 0.741, 0.973), (0.980, 0.800, 0.082), (0.957, 0.247, 0.369),
    (0.655, 0.545, 0.980), (0.290, 0.871, 0.502), (0.984, 0.573, 0.235),
    (0.910, 0.475, 0.976), (0.176, 0.831, 0.749),
]
DEFAULT_RGB = (0.580, 0.639, 0.722)


def bucket_rgb(bucket: str) -> tuple[float, float, float]:
    if bucket in BUCKET_RGB:
        return BUCKET_RGB[bucket]
    return FALLBACK_RGB[sum(ord(c) for c in bucket) % len(FALLBACK_RGB)]


def wl_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_mst_edges(sim: np.ndarray) -> set[tuple[int, int]]:
    """Maximum spanning tree over cosine similarity so the graph has no isolated islands."""
    n = sim.shape[0]
    if n <= 1:
        return set()
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    best_sim = sim[0].copy()
    best_src = np.zeros(n, dtype=int)
    best_sim[0] = -2.0
    mst = set()
    for _ in range(n - 1):
        v = int(np.argmax(best_sim))
        u = int(best_src[v])
        a, b = (u, v) if u < v else (v, u)
        mst.add((a, b))
        in_tree[v] = True
        best_sim[v] = -2.0
        # Update candidates
        row = sim[v]
        better = (~in_tree) & (row > best_sim)
        best_sim[better] = row[better]
        best_src[better] = v
    return mst


def load_umap_folder_medians(atlas_dir: Path) -> dict[str, tuple[float, float]]:
    cp = atlas_dir / "clip_atlas_coords.npz"
    if not cp.exists():
        return {}
    d = np.load(cp, allow_pickle=True)
    paths = [str(p) for p in d["rel_paths"]]
    xy = d["xy"].astype(np.float32)
    by_folder: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for rp, (x, y) in zip(paths, xy):
        folder = str(Path(rp).parent)
        by_folder[folder].append((float(x), float(y)))
    out = {}
    for f, pts in by_folder.items():
        arr = np.array(pts, dtype=np.float32)
        out[f] = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))
    return out


def main():
    ap = argparse.ArgumentParser(description="Export CLIP folder-centroid network for Mathematica")
    ap.add_argument("--k", type=int, default=4, help="Nearest neighbors per folder (default 4)")
    ap.add_argument("--min-sim", type=float, default=0.72, help="Min cosine similarity for non-MST k-NN edges (default 0.72)")
    ap.add_argument("--out-dir", type=str, default=str(cfg.cache_dir / "atlas"), help="Output directory")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cd = np.load(cfg.centroid_path, allow_pickle=True)
    folders = [str(f) for f in cd["folders"]]
    vecs = cd["centroids"].astype(np.float32)
    counts = [int(c) for c in cd["counts"]]
    n = len(folders)

    # Normalize & compute pairwise cosine similarity
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-8)
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -1.0)

    # Build edge set: MST (guarantees connectivity) + top-k neighbors above min_sim
    edge_pairs: set[tuple[int, int]] = build_mst_edges(sim)
    for i in range(n):
        top_k = np.argsort(sim[i])[-args.k:][::-1]
        for j in top_k:
            j = int(j)
            if sim[i, j] >= args.min_sim:
                a, b = (i, j) if i < j else (j, i)
                edge_pairs.add((a, b))

    edges = sorted(edge_pairs, key=lambda ab: -float(sim[ab[0], ab[1]]))
    umap_meds = load_umap_folder_medians(out_dir)

    # Fallback 2D coords via PCA if a folder isn't in clip_atlas_coords.npz
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pca2 = centered @ vt[:2].T
    # Normalize PCA2 to same scale as UMAP if needed
    coords_2d = []
    for i, f in enumerate(folders):
        if f in umap_meds:
            coords_2d.append(umap_meds[f])
        else:
            coords_2d.append((float(pca2[i, 0] * 10.0), float(pca2[i, 1] * 10.0)))

    # 1) Write Mathematica .wl file
    wl_path = out_dir / "folder_centroids_graph.wl"
    lines: list[str] = [
        "(* Pictures CLIP Folder-Centroid Semantic Network *)",
        f"(* Generated from {n} folder centroids, {len(edges)} edges (k={args.k}, minSim={args.min_sim}, MST-connected) *)",
        "(* Usage in Mathematica: *)",
        f'(*   net = Get["{wl_path}"]; *)',
        "(*   net[\"Graph\"]            (* UMAP-positioned, bucket-colored, count-sized *) *)",
        "(*   net[\"GraphSpring\"]      (* Spring-electrical force-directed layout *) *)",
        "(*   FindGraphCommunities[net[\"Graph\"]] *)",
        "",
        "Module[{verts, edges, weights, dists, meta, vCoords, vStyles, vSizes, vLabels, bucketColors, edgeStyles},",
        "  bucketColors = <|",
    ]
    active_buckets = sorted({f.split("/", 1)[0] for f in folders})
    for b in active_buckets:
        r, g, bl = bucket_rgb(b)
        lines.append(f'    {wl_str(b)} -> RGBColor[{r:.3f}, {g:.3f}, {bl:.3f}],')
    lines[-1] = lines[-1].rstrip(",")
    lines.append("  |>;")

    lines.append("  verts = {")
    lines.append("    " + ",\n    ".join(wl_str(f) for f in folders))
    lines.append("  };")

    lines.append("  meta = <|")
    meta_rows = []
    for i, (f, cnt, (ux, uy)) in enumerate(zip(folders, counts, coords_2d)):
        bucket = f.split("/", 1)[0]
        leaf = f.split("/")[-1]
        meta_rows.append(
            f'    {wl_str(f)} -> <|"Bucket" -> {wl_str(bucket)}, "Leaf" -> {wl_str(leaf)}, '
            f'"Count" -> {cnt}, "UMAP2D" -> {{{ux:.4f}, {uy:.4f}}}|>'
        )
    lines.append(",\n".join(meta_rows))
    lines.append("  |>;")

    lines.append("  edges = {")
    edge_strs = [f"    UndirectedEdge[{wl_str(folders[a])}, {wl_str(folders[b])}]" for a, b in edges]
    lines.append(",\n".join(edge_strs))
    lines.append("  };")

    weights = [float(sim[a, b]) for a, b in edges]
    dists = [max(1e-4, 1.0 - w) for w in weights]
    lines.append("  weights = {" + ", ".join(f"{w:.4f}" for w in weights) + "};")
    lines.append("  dists = {" + ", ".join(f"{d:.4f}" for d in dists) + "};")

    lines.append("  vCoords = Table[f -> meta[f, \"UMAP2D\"], {f, verts}];")
    lines.append(
        "  vStyles = Table[f -> Lookup[bucketColors, meta[f, \"Bucket\"], RGBColor[0.58, 0.64, 0.72]], {f, verts}];"
    )
    lines.append(
        "  vSizes = Table[f -> Scaled[0.004 + 0.0045 * Log[10, 1 + meta[f, \"Count\"]]], {f, verts}];"
    )
    lines.append(
        "  vLabels = Table[f -> If[meta[f, \"Count\"] >= 120, Placed[Style[meta[f, \"Leaf\"], 9, White], Tooltip], Placed[Style[f <> \" (\" <> ToString[meta[f, \"Count\"]] <> \")\", 10], Tooltip]], {f, verts}];"
    )
    lines.append(
        "  edgeStyles = MapThread[#1 -> Directive[Opacity[Clip[0.12 + 0.55*(#2 - 0.65)/0.35, {0.08, 0.65}]], GrayLevel[0.75], AbsoluteThickness[0.6 + 1.4*Clip[(#2 - 0.70)/0.30, {0, 1}]]] &, {edges, weights}];"
    )
    lines.append("  <|")
    lines.append('    "Vertices" -> verts,')
    lines.append('    "Edges" -> edges,')
    lines.append('    "EdgeWeights" -> weights,')
    lines.append('    "EdgeDistances" -> dists,')
    lines.append('    "VertexMeta" -> meta,')
    lines.append('    "BucketColors" -> bucketColors,')
    lines.append('    "Graph" -> Graph[verts, edges, EdgeWeight -> weights, VertexCoordinates -> vCoords, VertexStyle -> vStyles, VertexSize -> vSizes, VertexLabels -> Table[f -> Placed[f <> " (" <> ToString[meta[f, "Count"]] <> ")", Tooltip], {f, verts}], EdgeStyle -> edgeStyles, Background -> RGBColor[0.043, 0.051, 0.063], ImageSize -> 1000],')
    lines.append('    "GraphSpring" -> Graph[verts, edges, EdgeWeight -> dists, GraphLayout -> "SpringElectricalEmbedding", VertexStyle -> vStyles, VertexSize -> vSizes, VertexLabels -> Table[f -> Placed[f <> " (" <> ToString[meta[f, "Count"]] <> ")", Tooltip], {f, verts}], EdgeStyle -> edgeStyles, Background -> RGBColor[0.043, 0.051, 0.063], ImageSize -> 1000]')
    lines.append("  |>")
    lines.append("]")
    wl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2) Write standard GraphML file
    gml_path = out_dir / "folder_centroids_graph.graphml"
    ns = "http://graphml.graphdrawing.org/xmlns"
    ET.register_namespace("", ns)
    root = ET.Element(f"{{{ns}}}graphml")
    for kid, kfor, kname, ktype in [
        ("d0", "node", "bucket", "string"),
        ("d1", "node", "leaf", "string"),
        ("d2", "node", "count", "int"),
        ("d3", "node", "umap_x", "double"),
        ("d4", "node", "umap_y", "double"),
        ("d5", "edge", "similarity", "double"),
        ("d6", "edge", "distance", "double"),
    ]:
        ET.SubElement(root, f"{{{ns}}}key", id=kid, **{"for": kfor, "attr.name": kname, "attr.type": ktype})

    g_el = ET.SubElement(root, f"{{{ns}}}graph", id="PicturesCentroids", edgedefault="undirected")
    for f, cnt, (ux, uy) in zip(folders, counts, coords_2d):
        n_el = ET.SubElement(g_el, f"{{{ns}}}node", id=f)
        for kid, val in [("d0", f.split("/", 1)[0]), ("d1", f.split("/")[-1]), ("d2", str(cnt)), ("d3", f"{ux:.4f}"), ("d4", f"{uy:.4f}")]:
            d_el = ET.SubElement(n_el, f"{{{ns}}}data", key=kid)
            d_el.text = val

    for idx, (a, b) in enumerate(edges):
        w = float(sim[a, b])
        e_el = ET.SubElement(g_el, f"{{{ns}}}edge", id=f"e{idx}", source=folders[a], target=folders[b])
        d5 = ET.SubElement(e_el, f"{{{ns}}}data", key="d5")
        d5.text = f"{w:.4f}"
        d6 = ET.SubElement(e_el, f"{{{ns}}}data", key="d6")
        d6.text = f"{max(1e-4, 1.0 - w):.4f}"

    ET.ElementTree(root).write(gml_path, encoding="utf-8", xml_declaration=True)
    print(f"Exported {n} folder centroids, {len(edges)} edges (k={args.k}, min_sim={args.min_sim}):")
    print(f"  Mathematica .wl : {wl_path} ({wl_path.stat().st_size/1024:.1f} KiB)")
    print(f"  GraphML         : {gml_path} ({gml_path.stat().st_size/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
