"""Validated hybrid association and competition CSV output."""
import csv
import gc
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

SUBMISSION_COLUMNS = ["id", "dataset", "row_type", "node_id", "t", "z", "y", "x",
                      "source_id", "target_id"]


def hybrid_edges(coords, transformer_edges, scale, confidence=0.60, fill_um=4.0):
    """Keep confident neural links, then the original greedy distance completion.

    Only distances up to fill_um need enumeration: longer links cannot change
    which shorter links a distance-sorted greedy assignment selects.
    Distance matching is done before excluding neural endpoints, matching the
    previously validated algorithm (not a new association strategy).
    """
    n = len(coords)
    chosen = {}
    for src, dst, prob, _ in transformer_edges:
        if not np.isfinite([src, dst, prob]).all():
            raise ValueError("Nonfinite transformer edge")
        if src != int(src) or dst != int(dst):
            raise ValueError("Noninteger transformer endpoint")
        src, dst = int(src), int(dst)
        if not (0 <= src < n and 0 <= dst < n):
            raise ValueError("Transformer endpoint is outside detection array")
        if coords[dst, 0] != coords[src, 0] + 1:
            raise ValueError("Transformer returned a nonconsecutive edge")
        if prob >= confidence:
            chosen[(src, dst)] = max(float(prob), chosen.get((src, dst), -1.0))
    # The organizer already enforces these constraints; enforce them again at
    # the boundary so a changed artifact cannot create a merge or third child.
    parent_count, child_count = Counter(), Counter()
    result = []
    for (src, dst), prob in sorted(chosen.items(), key=lambda x: -x[1]):
        if parent_count[dst] or child_count[src] >= 2:
            continue
        result.append((src, dst))
        parent_count[dst] += 1
        child_count[src] += 1
    times = coords[:, 0].astype(np.int64)
    scale = np.asarray(scale, dtype=np.float32)
    for t in np.unique(times):
        src_ids = np.flatnonzero(times == t)
        dst_ids = np.flatnonzero(times == t + 1)
        if not len(dst_ids):
            continue
        src_xyz = coords[src_ids, 1:].astype(np.float32) * scale
        dst_xyz = coords[dst_ids, 1:].astype(np.float32) * scale
        neighborhoods = cKDTree(dst_xyz).query_ball_point(src_xyz, r=fill_um)
        candidates = []
        for i, neighbors in enumerate(neighborhoods):
            for j in neighbors:
                distance = float(np.linalg.norm(src_xyz[i] - dst_xyz[j]))
                candidates.append((distance, int(src_ids[i]), int(dst_ids[j])))
        candidates.sort(key=lambda item: item[0])
        used_src, used_dst = set(), set()
        for distance, src, dst in candidates:
            if src in used_src or dst in used_dst:
                continue
            used_src.add(src)
            used_dst.add(dst)
            if distance <= fill_um and not child_count[src] and not parent_count[dst]:
                result.append((src, dst))
                child_count[src] += 1
                parent_count[dst] += 1
    return np.asarray(result, dtype=np.int64).reshape(-1, 2)


def validate_graph(coords, edges, shape):
    coords, edges = np.asarray(coords), np.asarray(edges)
    if coords.ndim != 2 or coords.shape[1] != 4 or not len(coords):
        raise ValueError("Expected nonempty N×4 detection coordinates")
    if not np.isfinite(coords).all() or not np.equal(coords, np.rint(coords)).all():
        raise ValueError("Coordinates must be finite integers")
    if (coords < 0).any() or (coords >= np.asarray(shape)).any():
        raise ValueError("Detection outside video bounds")
    if len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError("Duplicate detections at the same time and position")
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("Expected E×2 edge endpoints")
    if len(edges):
        if not np.isfinite(edges).all() or not np.equal(edges, np.rint(edges)).all():
            raise ValueError("Edge endpoints must be finite integers")
        if (edges < 0).any() or (edges >= len(coords)).any():
            raise ValueError("Edge references nonexistent node")
        edges = edges.astype(np.int64)
        if not np.all(coords[edges[:, 1], 0] == coords[edges[:, 0], 0] + 1):
            raise ValueError("Edge must join consecutive timepoints")
        if len(np.unique(edges, axis=0)) != len(edges):
            raise ValueError("Duplicate edge")
        if np.bincount(edges[:, 1]).max() > 1 or np.bincount(edges[:, 0]).max() > 2:
            raise ValueError("A cell has multiple parents or more than two children")


def write_dataset(writer, name, coords, edges, offset):
    for i, (t, z, y, x) in enumerate(coords):
        writer.writerow((offset + i, name, "node", i + 1, int(t), int(z), int(y), int(x), -1, -1))
    offset += len(coords)
    for i, (src, dst) in enumerate(edges):
        writer.writerow((offset + i, name, "edge", -1, -1, -1, -1, -1, int(src) + 1, int(dst) + 1))
    return offset + len(edges)


def audit_csv(path, expected_counts):
    """Scan the full CSV in bounded chunks, not just the preview rows."""
    counts, rows = Counter(), 0
    for part in pd.read_csv(path, chunksize=200_000):
        if list(part.columns) != SUBMISSION_COLUMNS or part.isna().any().any():
            raise ValueError("CSV columns or missing values are invalid")
        if not np.array_equal(part["id"].to_numpy(), np.arange(rows, rows + len(part))):
            raise ValueError("CSV row IDs are not consecutive")
        numeric = part.drop(columns=["dataset", "row_type"]).to_numpy()
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.rint(numeric)).all():
            raise ValueError("CSV contains invalid numeric values")
        nodes = part["row_type"] == "node"
        edges = part["row_type"] == "edge"
        if not (nodes | edges).all():
            raise ValueError("Unexpected row type")
        if not (part.loc[nodes, ["source_id", "target_id"]] == -1).all().all():
            raise ValueError("Node placeholders are invalid")
        if not (part.loc[edges, ["node_id", "t", "z", "y", "x"]] == -1).all().all():
            raise ValueError("Edge placeholders are invalid")
        counts.update(part.groupby(["dataset", "row_type"]).size().to_dict())
        rows += len(part)
    expected = {k: v for k, v in expected_counts.items() if v}
    if dict(counts) != expected:
        raise ValueError("CSV dataset coverage or node/edge totals do not match predictions")
    return rows


def generate_submission(paths, api, model, device, cfg, window_size, downsample,
                        output_dir, confidence=0.60, fill_um=4.0):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(map(Path, paths))
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("No test datasets, or duplicate dataset names")
    partial = output_dir / "submission.csv.partial"
    final = output_dir / "submission.csv"
    counts, summaries, offset = {}, [], 0
    started = time.perf_counter()
    with partial.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUBMISSION_COLUMNS)
        for index, path in enumerate(paths, start=1):
            tic = time.perf_counter()
            print(f"[{index}/{len(paths)}] {path.stem}", flush=True)
            ds = api.open_dataset(path, normalize=False, load_image=False)
            with torch.inference_mode():
                coords, raw_edges = api.predict_video(
                    model, path.with_suffix(""), device, cfg,
                    window_size=window_size, downsample=downsample,
                )
            coords = np.asarray(coords)
            edges = hybrid_edges(coords, raw_edges, ds.scale, confidence, fill_um)
            validate_graph(coords, edges, ds.image_shape)
            offset = write_dataset(writer, path.stem, coords, edges, offset)
            handle.flush()
            counts[(path.stem, "node")] = len(coords)
            counts[(path.stem, "edge")] = len(edges)
            children = np.bincount(edges[:, 0], minlength=len(coords))
            seconds = time.perf_counter() - tic
            summaries.append(dict(dataset=path.stem, nodes=len(coords), edges=len(edges),
                                  divisions=int((children == 2).sum()), seconds=round(seconds, 2)))
            elapsed = time.perf_counter() - started
            remaining = elapsed / index * (len(paths) - index)
            print(f"  nodes={len(coords):,}; edges={len(edges):,}; {seconds:.1f}s; "
                  f"estimated remaining={remaining/60:.1f} min", flush=True)
            pd.DataFrame(summaries).to_csv(output_dir / "inference_summary.csv", index=False)
            del coords, edges, raw_edges
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if audit_csv(partial, counts) != offset:
        raise ValueError("Final CSV row count differs from generated predictions")
    partial.replace(final)
    print(f"SUBMISSION READY: {final}\n{len(paths)} datasets; {offset:,} rows; "
          f"{final.stat().st_size/1024**2:.2f} MiB", flush=True)
    return summaries
