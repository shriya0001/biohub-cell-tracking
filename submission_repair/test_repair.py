import ast
import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from graph_output import (SUBMISSION_COLUMNS, audit_csv, hybrid_edges,
                          validate_graph, write_dataset)
from offline_setup import discover_inputs, plan_image_dependencies

SCALE = np.array([1.625, .40625, .40625], dtype=np.float32)


def original_link_functions():
    path = Path(__file__).parent / "original_final_cell.py"
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in {"create_distance_edges", "create_hybrid_edges"}]
    scope = dict(np=np, cKDTree=cKDTree, PHYSICAL_SCALE=SCALE,
                 TRANSFORMER_THRESHOLD=.6, DISTANCE_FILL_UM=4.)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


def test_distance_optimization_preserves_existing_strategy():
    old = original_link_functions()
    rng = np.random.default_rng(42)
    for _ in range(30):
        coords = np.column_stack([np.repeat(np.arange(3), 30),
                                  rng.integers([0, 0, 0], [8, 32, 32], size=(90, 3))])
        # Valid neural edges, including a division and edges below the threshold.
        raw = [(i, i + 30, .9 if i % 2 else .5, 0.) for i in range(60)]
        raw.append((0, 31, .8, 0.))
        # Remove the conflicting second parent so source graph is valid.
        raw = [x for x in raw if x[:2] != (1, 31)]
        reference = old["create_hybrid_edges"](raw, old["create_distance_edges"](coords, 12.))
        actual = hybrid_edges(coords, raw, SCALE)
        assert set(map(tuple, actual)) == {(int(s), int(t)) for s, t, _, _ in reference}


def test_real_smoke_graph_matches_original():
    arrays = np.load(Path(__file__).parent / "smoke_predictions.npz")
    old = original_link_functions()
    result = old["create_hybrid_edges"](arrays["raw_edges"],
                                         old["create_distance_edges"](arrays["coords"], 12.))
    actual = hybrid_edges(arrays["coords"], arrays["raw_edges"], SCALE)
    assert set(map(tuple, actual)) == {(int(s), int(t)) for s, t, _, _ in result}


def test_graph_validation_and_csv_with_division(tmp_path):
    coords = np.array([[0, 1, 1, 1], [1, 1, 1, 2], [1, 1, 2, 1]])
    edges = np.array([[0, 1], [0, 2]])
    validate_graph(coords, edges, (2, 4, 4, 4))
    path = tmp_path / "submission.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUBMISSION_COLUMNS)
        offset = write_dataset(writer, "unseen_embryo_001", coords, edges, 0)
        write_dataset(writer, "unseen_embryo_002", coords, np.empty((0, 2), dtype=int), offset)
    assert audit_csv(path, {("unseen_embryo_001", "node"): 3,
                           ("unseen_embryo_001", "edge"): 2,
                           ("unseen_embryo_002", "node"): 3,
                           ("unseen_embryo_002", "edge"): 0}) == 8
    text = path.read_text().replace("7,unseen", "9,unseen")
    path.write_text(text)
    with pytest.raises(ValueError, match="consecutive"):
        audit_csv(path, {})


@pytest.mark.parametrize("bad", [np.array([[0, 0]]), np.array([[0, 9]]),
                                     np.array([[0, 1], [0, 1]]), np.array([[.5, 1]])])
def test_reject_bad_edges(bad):
    coords = np.array([[0, 1, 1, 1], [1, 1, 1, 2]])
    with pytest.raises(ValueError):
        validate_graph(coords, bad, (2, 4, 4, 4))


def test_no_merges_or_three_children():
    coords = np.array([[0, 1, 1, 1], [0, 1, 1, 2],
                       [1, 1, 2, 1], [1, 1, 2, 2], [1, 1, 2, 3]])
    for edges in [np.array([[0, 2], [1, 2]]), np.array([[0, 2], [0, 3], [0, 4]])]:
        with pytest.raises(ValueError):
            validate_graph(coords, edges, (2, 4, 4, 4))
    raw = [(0, 2, .9, 0), (1, 2, .8, 0), (0, 3, .8, 0), (0, 4, .7, 0)]
    validate_graph(coords, hybrid_edges(coords, raw, SCALE), (2, 4, 4, 4))


@pytest.mark.parametrize("nested", [False, True])
def test_both_kaggle_directory_layouts(tmp_path, nested):
    comp = tmp_path / ("competitions/" if nested else "") / "biohub-cell-tracking-during-development"
    (comp / "test/new_embryo_123.zarr").mkdir(parents=True)
    bundle = tmp_path / ("datasets/other-owner/" if nested else "") / "cellmot-baseline-artifacts/cellmot-baseline-artifacts"
    for name in ["weights/unet_transformer/split_0/edge_predictor_best.pth",
                 "repo/scripts/predict_unet_transformer.py"]:
        p = bundle / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    (bundle / "wheels").mkdir()
    assert discover_inputs(tmp_path) == (bundle, comp)


def test_dependency_plan_never_upgrades_numpy(tmp_path, monkeypatch):
    import offline_setup as setup
    real_distribution = setup.metadata.distribution

    def distribution(name):
        if name == "zarr":
            raise setup.metadata.PackageNotFoundError(name)
        return real_distribution(name)

    monkeypatch.setattr(setup.metadata, "distribution", distribution)
    wheel = tmp_path / "zarr-3.2.1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("zarr-3.2.1.dist-info/METADATA",
                         "Name: zarr\nVersion: 3.2.1\nRequires-Dist: numpy>=999\n")
    with pytest.raises(RuntimeError, match="protected"):
        plan_image_dependencies(tmp_path)


def test_actual_dependency_plan_uses_compatible_installed_versions():
    plan = plan_image_dependencies(Path(__file__).parent / "bundle/wheels")
    assert plan == {}
