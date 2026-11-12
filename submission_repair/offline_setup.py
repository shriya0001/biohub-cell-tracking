"""Offline setup limited to image-reading dependencies; never alter core libraries."""
import importlib
import importlib.metadata as metadata
import json
import subprocess
import sys
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

CORE_PACKAGES = ("numpy", "scipy", "pandas", "polars", "torch", "numba", "scikit-learn")
INSTALL_ALLOWLIST = {"zarr", "numcodecs", "donfig", "google-crc32c", "deprecated",
                     "wrapt", "typing-extensions", "packaging", "pyyaml"}


def core_versions():
    result = {}
    for name in CORE_PACKAGES:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def discover_inputs(input_root):
    """Search directory names only, stopping before any microscopy chunks."""
    root = Path(input_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Kaggle input directory is missing: {root}")
    queue, bundles, competitions = [(root, 0)], [], []
    while queue:
        path, depth = queue.pop(0)
        if (path / "weights/unet_transformer/split_0/edge_predictor_best.pth").is_file():
            if (path / "repo/scripts/predict_unet_transformer.py").is_file() and (path / "wheels").is_dir():
                bundles.append(path)
                continue
        if path.name == "biohub-cell-tracking-during-development" and (path / "test").is_dir():
            competitions.append(path)
            continue
        if depth < 5:
            for child in sorted(path.iterdir()):
                if child.is_dir() and child.suffix not in {".zarr", ".geff"}:
                    if child.name not in {"train", "test", "wheels", "repo", ".git"}:
                        queue.append((child, depth + 1))
    if not bundles:
        raise FileNotFoundError("Add Input → cellmot-baseline-artifacts is required (weights, repo and wheels).")
    if len(competitions) != 1:
        raise FileNotFoundError("Attach the Biohub competition data once; could not identify a unique test folder.")
    bundles.sort(key=lambda p: ("thibautgoldsborough" not in str(p), str(p)))
    return bundles[0], competitions[0]


def plan_image_dependencies(wheel_dir):
    """Resolve only the small image-reader dependency tree against current versions."""
    compatible_tags = set(sys_tags())
    wheel_index = {}
    for path in Path(wheel_dir).glob("*.whl"):
        name, version, _, tags = parse_wheel_filename(path.name)
        if name not in INSTALL_ALLOWLIST or not tags & compatible_tags:
            continue
        with zipfile.ZipFile(path) as archive:
            member = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            info = Parser().parsestr(archive.read(member).decode())
        wheel_index.setdefault(name, []).append((version, info, path))
    pending = [Requirement("zarr>=3.0.10,<4"), Requirement("numcodecs==0.15.1")]
    constraints, resolved = {}, {}
    while pending:
        req = pending.pop(0)
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(req.name)
        constraints.setdefault(name, []).append(req.specifier)
        accepts = lambda version: all(version in s for s in constraints[name])
        if name in resolved and accepts(resolved[name][0]):
            continue
        candidate = None
        try:
            installed = metadata.distribution(name)
            version = Version(installed.version)
            if accepts(version):
                candidate = (version, installed.metadata, None)
        except metadata.PackageNotFoundError:
            pass
        if candidate is None:
            if name not in INSTALL_ALLOWLIST:
                raise RuntimeError(f"Need {req}, but {name} is protected. Use a compatible Kaggle image; "
                                   "this notebook will not replace the numerical stack.")
            options = [item for item in wheel_index.get(name, []) if accepts(item[0])]
            if not options:
                raise RuntimeError(f"No compatible offline wheel for {req}. "
                                   f"Python {sys.version.split()[0]}; expected bundle supports Python 3.12.")
            candidate = max(options, key=lambda item: item[0])
        resolved[name] = candidate
        # Core dependencies are stable leaves. Follow metadata for the reader only.
        if name in INSTALL_ALLOWLIST:
            pending.extend(Requirement(r) for r in candidate[1].get_all("Requires-Dist", []))
    return {name: item[2] for name, item in resolved.items() if item[2] is not None}


def prepare_image_dependencies(bundle):
    before = core_versions()
    plan = plan_image_dependencies(Path(bundle) / "wheels")
    module_names = {"google-crc32c": "google_crc32c", "typing-extensions": "typing_extensions",
                    "pyyaml": "yaml"}
    for name in plan:
        module = module_names.get(name, name.replace("-", "_"))
        if module in sys.modules:
            raise RuntimeError(f"{module} was already imported with an incompatible version. "
                               "Start a fresh session and run this notebook from the top.")
    if plan:
        target = Path(tempfile.mkdtemp(prefix="cellmot-image-deps-"))
        print("Installing only image dependencies:", ", ".join(sorted(plan)), flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                        "--disable-pip-version-check", "--no-cache-dir", "--target", str(target),
                        *[str(p) for p in plan.values()]], check=True)
        sys.path.insert(0, str(target))
        importlib.invalidate_caches()
    if core_versions() != before:
        raise RuntimeError("Core library versions changed unexpectedly; restart the runtime.")
    # Checks imports and a real compression round-trip in the same process.
    import numpy as np
    import numcodecs
    import zarr
    codec = numcodecs.Blosc(cname="zstd")
    example = np.arange(64, dtype=np.uint16)
    decoded = np.frombuffer(codec.decode(codec.encode(example)), dtype=np.uint16)
    if not np.array_equal(example, decoded):
        raise RuntimeError("Image codec self-test failed")
    if int(zarr.__version__.split(".")[0]) != 3:
        raise RuntimeError("Zarr v3 is required")
    print("Offline image reader verified. Core packages preserved:", before, flush=True)
    return before
