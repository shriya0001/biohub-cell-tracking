"""Load the organizer's inference definitions without training/graph imports.

Definitions are taken from the attached, BSD-3-Clause CellMOT source.
No learned parameters, model architecture, or prediction functions are changed.
"""
import ast
import hashlib
import importlib.util
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr
from tqdm.auto import tqdm


def import_model_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_definitions(path, names, namespace):
    """Compile only named definitions; skip training and graph-package imports."""
    tree = ast.parse(path.read_text(), filename=str(path))
    selected, found = [], set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            defined = {node.name}
        elif isinstance(node, ast.Assign):
            defined = {x.id for x in node.targets if isinstance(x, ast.Name)}
        else:
            continue
        if defined & set(names):
            selected.append(node)
            found.update(defined)
    missing = set(names) - found
    if missing:
        raise RuntimeError(f"Unsupported artifact source {path.name}: missing {missing}")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future] + selected, type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)


def open_image_dataset(ds_path, normalize=False, load_image=False, downsample=None):
    """Metadata-only equivalent of organizer open_dataset for image inference."""
    if normalize or load_image:
        raise ValueError("This adapter supports metadata-only image inference.")
    stem = Path(ds_path)
    path = stem if stem.suffix == ".zarr" else stem.with_suffix(".zarr")
    group = zarr.open_group(str(path), mode="r")
    attrs = dict(group.attrs)
    scale = (1.625, 0.40625, 0.40625)
    if "multiscales" in attrs:
        transform = attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]
        if transform["type"] != "scale":
            raise ValueError(f"Unsupported spatial transform in {path}")
        scale = tuple(transform["scale"][-3:])
    shape = tuple(group["0"].shape)
    if downsample is not None:
        shape = shape[:1] + tuple((s + d - 1) // d for s, d in zip(shape[1:], downsample))
    return types.SimpleNamespace(
        zarr_path=path, image_shape=shape, scale=scale,
        quantiles=attrs.get("image_statistics", {}).get("quantiles", {}),
    )


def load_inference_api(bundle):
    repo = Path(bundle) / "repo"
    model_dir = repo / "src" / "tracking_cellmot" / "models"
    temporal = import_model_file("cellmot_temporal", model_dir / "temporal_unet.py")
    transformer = import_model_file("cellmot_transformer", model_dir / "simple_node_transformer.py")
    api = types.ModuleType("cellmot_inference")
    sys.modules[api.__name__] = api
    api.__dict__.update(
        np=np, torch=torch, nn=nn, F=F, zarr=zarr, json=json, Path=Path,
        dataclass=dataclass, tqdm=tqdm, INTERACTIVE=False,
        TemporalUNet3D=temporal.TemporalUNet3D,
        SimpleNodeTransformer=transformer.SimpleNodeTransformer,
        open_dataset=open_image_dataset,
    )
    training_path = repo / "scripts" / "train_unet_transformer.py"
    prediction_path = repo / "scripts" / "predict_unet_transformer.py"
    load_definitions(training_path,
                     {"_POS_EMBED_DIM", "extract_pos_features", "UNetNodeTransformer"}, api.__dict__)
    load_definitions(prediction_path,
                     {"PredictConfig", "_DEFAULT_CONFIG", "load_model", "_load_frame",
                      "pool_kernel_from_um", "_detect_cells_pooled", "predict_video"}, api.__dict__)
    source_files = [training_path, prediction_path, model_dir / "temporal_unet.py",
                    model_dir / "simple_node_transformer.py"]
    api.source_hashes = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in source_files}
    return api
