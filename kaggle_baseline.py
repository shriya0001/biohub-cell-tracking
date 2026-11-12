"""Fast, training-free baseline for the BioHub 3D cell tracking competition.

Designed to run inside a Kaggle notebook with the competition data attached.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree


VOXEL_UM = np.array([1.625, 0.40625, 0.40625], dtype=np.float32)


def find_competition_root(input_root: str | Path = "/kaggle/input") -> Path:
    """Locate the attached competition directory without hard-coding its slug."""
    input_root = Path(input_root)
    candidates = []
    for sample_csv in input_root.rglob("sample_submission.csv"):
        root = sample_csv.parent
        if (root / "test").is_dir():
            candidates.append(root)
    if not candidates:
        raise FileNotFoundError(
            "Could not find sample_submission.csv beside a test directory under "
            f"{input_root}. Attach the competition data to this notebook."
        )
    if len(candidates) > 1:
        print("Multiple possible inputs found; using:", candidates[0])
    return candidates[0]


def open_video(path: Path):
    """Open the sole image array in one .zarr sample."""
    return zarr.open_array(str(path / "0"), mode="r")


def _robust_scale(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """Smooth a frame and return it with a robust noise estimate."""
    image = frame.astype(np.float32, copy=False)
    smooth = gaussian_filter(image, sigma=(0.75, 1.25, 1.25), mode="nearest")

    # Estimate noise from a spatially thinned sample. This is much cheaper than
    # sorting all four million voxels and stays stable across intensity ranges.
    sample = smooth[::2, ::4, ::4].ravel()
    median = float(np.median(sample))
    mad = float(np.median(np.abs(sample - median)))
    robust_sigma = max(1.4826 * mad, 1.0)
    return smooth, robust_sigma


def detect_cells(frame: np.ndarray) -> np.ndarray:
    """Return integer (z, y, x) cell-centre candidates for one 3D frame."""
    smooth, noise = _robust_scale(frame)
    sampled = smooth[::2, ::4, ::4]
    background = float(np.median(sampled))

    # Nuclei are several XY pixels wide and usually persist through adjacent Z
    # planes. The footprint is intentionally anisotropic in voxel coordinates.
    local_max = smooth == maximum_filter(smooth, size=(3, 7, 7), mode="nearest")
    threshold = background + 2.75 * noise
    coords = np.argwhere(local_max & (smooth >= threshold))

    if len(coords) == 0:
        return np.empty((0, 3), dtype=np.int16)

    # Remove weak isolated maxima using local contrast against a broader blur.
    broad = gaussian_filter(smooth, sigma=(2.0, 4.0, 4.0), mode="nearest")
    contrast = smooth[tuple(coords.T)] - broad[tuple(coords.T)]
    keep = contrast >= max(0.75 * noise, 1.0)
    coords = coords[keep]

    # Refine each maximum with an intensity-weighted 3x5x5 centroid. Integer
    # output is required by the competition format.
    refined = []
    zmax, ymax, xmax = smooth.shape
    for z, y, x in coords:
        z0, z1 = max(0, z - 1), min(zmax, z + 2)
        y0, y1 = max(0, y - 2), min(ymax, y + 3)
        x0, x1 = max(0, x - 2), min(xmax, x + 3)
        patch = smooth[z0:z1, y0:y1, x0:x1].copy()
        patch -= broad[z, y, x]
        np.maximum(patch, 0, out=patch)
        total = float(patch.sum())
        if total <= 0:
            refined.append((z, y, x))
            continue
        zz, yy, xx = np.indices(patch.shape)
        rz = int(np.clip(np.rint((patch * (zz + z0)).sum() / total), 0, zmax - 1))
        ry = int(np.clip(np.rint((patch * (yy + y0)).sum() / total), 0, ymax - 1))
        rx = int(np.clip(np.rint((patch * (xx + x0)).sum() / total), 0, xmax - 1))
        refined.append((rz, ry, rx))

    return np.unique(np.asarray(refined, dtype=np.int16), axis=0)


def link_frames(
    previous: np.ndarray,
    current: np.ndarray,
    previous_ids: np.ndarray,
    current_ids: np.ndarray,
    max_distance_um: float = 9.0,
) -> list[tuple[int, int]]:
    """Greedily solve a gated one-to-one physical-distance assignment."""
    if len(previous) == 0 or len(current) == 0:
        return []
    prev_um = previous.astype(np.float32) * VOXEL_UM
    curr_um = current.astype(np.float32) * VOXEL_UM
    tree = cKDTree(curr_um)
    neighbours = tree.query_ball_point(prev_um, r=max_distance_um)
    candidates = []
    for i, js in enumerate(neighbours):
        for j in js:
            distance = float(np.linalg.norm(prev_um[i] - curr_um[j]))
            candidates.append((distance, i, j))
    candidates.sort()
    used_prev, used_curr, links = set(), set(), []
    for _, i, j in candidates:
        if i not in used_prev and j not in used_curr:
            used_prev.add(i)
            used_curr.add(j)
            links.append((int(previous_ids[i]), int(current_ids[j])))
    return links


def process_video(path: Path, max_frames: int | None = None):
    """Detect and track one test video, returning node and edge records."""
    video = open_video(path)
    frame_count = video.shape[0] if max_frames is None else min(video.shape[0], max_frames)
    nodes, edges = [], []
    next_id = 1
    previous_coords = previous_ids = None

    for t in range(frame_count):
        coords = detect_cells(np.asarray(video[t]))
        ids = np.arange(next_id, next_id + len(coords), dtype=np.int64)
        next_id += len(coords)
        nodes.extend((int(node_id), t, int(z), int(y), int(x))
                     for node_id, (z, y, x) in zip(ids, coords))
        if previous_coords is not None:
            edges.extend(link_frames(previous_coords, coords, previous_ids, ids))
        previous_coords, previous_ids = coords, ids
    return nodes, edges


def build_submission(
    input_root: str | Path = "/kaggle/input",
    output_path: str | Path = "/kaggle/working/submission.csv",
    max_datasets: int | None = None,
    max_frames: int | None = None,
) -> pd.DataFrame:
    """Run inference over test data and write a valid submission file."""
    root = find_competition_root(input_root)
    test_paths = sorted((root / "test").glob("*.zarr"))
    if max_datasets is not None:
        test_paths = test_paths[:max_datasets]
    if not test_paths:
        raise FileNotFoundError(f"No .zarr samples found in {root / 'test'}")

    rows = []
    started = time.time()
    for index, path in enumerate(test_paths, 1):
        sample_started = time.time()
        nodes, edges = process_video(path, max_frames=max_frames)
        dataset = path.stem
        rows.extend([dataset, "node", node_id, t, z, y, x, -1, -1]
                    for node_id, t, z, y, x in nodes)
        rows.extend([dataset, "edge", -1, -1, -1, -1, -1, source, target]
                    for source, target in edges)
        elapsed = time.time() - sample_started
        print(f"[{index}/{len(test_paths)}] {dataset}: "
              f"{len(nodes):,} nodes, {len(edges):,} edges, {elapsed:.1f}s")

    columns = ["dataset", "row_type", "node_id", "t", "z", "y", "x",
               "source_id", "target_id"]
    submission = pd.DataFrame(rows, columns=columns)
    submission.insert(0, "id", np.arange(len(submission), dtype=np.int64))
    validate_submission(submission, [path.stem for path in test_paths])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    print(f"Wrote {len(submission):,} rows to {output_path}")
    print(f"Total runtime: {(time.time() - started) / 60:.1f} minutes")
    return submission


def validate_submission(df: pd.DataFrame, expected_datasets: list[str]) -> None:
    expected_columns = ["id", "dataset", "row_type", "node_id", "t", "z", "y", "x",
                        "source_id", "target_id"]
    assert list(df.columns) == expected_columns
    assert df["id"].tolist() == list(range(len(df)))
    assert set(df["dataset"]) == set(expected_datasets)
    assert set(df["row_type"]) <= {"node", "edge"}
    for dataset, group in df.groupby("dataset"):
        node_rows = group[group.row_type == "node"]
        edge_rows = group[group.row_type == "edge"]
        node_ids = set(node_rows.node_id.astype(int))
        assert node_rows.node_id.is_unique
        assert (node_rows[["t", "z", "y", "x"]] >= 0).all().all()
        assert (node_rows[["source_id", "target_id"]] == -1).all().all()
        assert (edge_rows[["node_id", "t", "z", "y", "x"]] == -1).all().all()
        assert set(edge_rows.source_id.astype(int)) <= node_ids
        assert set(edge_rows.target_id.astype(int)) <= node_ids
        assert not edge_rows.target_id.duplicated().any(), f"Multiple parents in {dataset}"


if __name__ == "__main__":
    build_submission(
        input_root=os.environ.get("BIOCELL_INPUT", "/kaggle/input"),
        output_path=os.environ.get("BIOCELL_OUTPUT", "/kaggle/working/submission.csv"),
    )
