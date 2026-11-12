"""Build a standalone uploadable notebook from the tested repair modules."""
import ast
import json
from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parent
cells = []

def markdown(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    ast.parse(text)
    cells.append(nbf.v4.new_code_cell(text.strip() + "\n"))

markdown("""
# Shriya — repaired offline cell-tracking submission

This notebook runs the pretrained 3D U-Net and relationship transformer, retains
neural edges with confidence ≥0.60, and completes missing links within 4.0 µm.
It preserves the previously selected model and thresholds. It does not retrain the
rejected relationship MLP during submission.

**Before running:** attach the **Biohub competition dataset** and
**thibautgoldsborough/cellmot-baseline-artifacts** (the mbotejoseph mirror also
works), enable **GPU T4 ×2** or another CUDA GPU, and turn **Internet off**.
Use a **fresh session**, then run every cell in order. This replaces the submitted
notebook; do not append it below the old installation cells.

The offline installer reads wheel metadata and installs only compatible image
reader dependencies into a temporary folder. It never replaces NumPy, SciPy,
Pandas, Polars, PyTorch, Numba, or scikit-learn. Training and graph-evaluation
packages are not needed for submission inference.

After a clean **Save Version → Save & Run All**, the output must contain
`submission.csv`, `inference_summary.csv`, and `run_manifest.json`. Only a completed
Kaggle scoring run establishes submission success. The previous local 0.65527
edge score is not a full competition score or a prediction of leaderboard rank.
""")

setup = (root / "offline_setup.py").read_text()
first, second = setup.split("def plan_image_dependencies", 1)
markdown("""## 1. Find the attached data and pretrained assets
Search only directory names; never enumerate thousands of image chunk files.
The four visible sample names are not hard-coded.""")
code(first + '''
INPUT_ROOT = Path("/kaggle/input")
BUNDLE_ROOT, COMPETITION_ROOT = discover_inputs(INPUT_ROOT)
TEST_DIR = COMPETITION_ROOT / "test"
TEST_VIDEOS = sorted(TEST_DIR.glob("*.zarr"))
if not TEST_VIDEOS:
    raise FileNotFoundError(f"No test Zarr videos in {TEST_DIR}")
print("Python:", sys.version.split()[0])
print("Artifact:", BUNDLE_ROOT)
print("Competition:", COMPETITION_ROOT)
print("Discovered test videos:", len(TEST_VIDEOS))
print("First names:", [p.stem for p in TEST_VIDEOS[:5]])
''')

markdown("""## 2. Set up the offline image reader
Check the exact bundled wheel requirements before installation. No graph-library
installation, package upgrades in the system environment, or internet access.""")
code("def plan_image_dependencies" + second + '''
ORIGINAL_CORE_VERSIONS = prepare_image_dependencies(BUNDLE_ROOT)
''')

markdown("""## 3. Check GPU, video metadata, and a real image chunk
Fail early with a specific message if the GPU, quantiles, or image inputs are
missing. Only one raw frame is loaded for the decoder check.""")
code('''
import gc
import hashlib
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
import zarr
from scipy.spatial import cKDTree

if not torch.cuda.is_available():
    raise RuntimeError("Enable a CUDA GPU in Kaggle Settings, restart the session, then Run All.")
DEVICE = torch.device("cuda:0")
torch.cuda.set_device(DEVICE)
torch.manual_seed(42)
np.random.seed(42)
for name, module in [("numpy", np), ("pandas", pd), ("torch", torch)]:
    if module.__version__ != ORIGINAL_CORE_VERSIONS[name]:
        raise RuntimeError(f"Mixed {name} installation. Restart into a clean session.")
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__, "NumPy:", np.__version__, "Zarr:", zarr.__version__)

for path in TEST_VIDEOS:
    group = zarr.open_group(str(path), mode="r")
    array = group["0"]
    quantiles = dict(group.attrs).get("image_statistics", {}).get("quantiles", {})
    if len(array.shape) != 4 or array.shape[0] < 2 or min(array.shape[1:]) < 4:
        raise ValueError(f"Unsupported image shape for {path.name}: {array.shape}")
    low, high = quantiles.get("0.001"), quantiles.get("0.999")
    if low is None or high is None or not np.isfinite([low, high]).all() or high <= low:
        raise ValueError(f"Missing or invalid normalization quantiles: {path.name}")
first_frame = np.asarray(zarr.open_group(str(TEST_VIDEOS[0]), mode="r")["0"][0])
print("All video metadata checked:", len(TEST_VIDEOS))
print("First frame decoded:", first_frame.shape, first_frame.dtype,
      "range", int(first_frame.min()), int(first_frame.max()))
del first_frame
gc.collect()
''')

markdown("""## 4. Load only the organizer's prediction code
The model and prediction functions are read unchanged from the attached source.
Training, GEFF graph export, and metric imports are excluded. A metadata-only
image adapter supplies the same shape, voxel scale, and normalization quantiles.
Source hashes are saved with the run for reproducibility.""")
code((root / "inference_adapter.py").read_text() + '''
inference = load_inference_api(BUNDLE_ROOT)
print("Prediction code loaded without graph packages.")
print("Source files:", list(inference.source_hashes))
''')

markdown("""## 5. Load the checkpoint and freeze the submission settings
Use the saved model's temporal window and downsampling settings. This cell loads
pretrained weights; it does not train a new network.""")
code('''
CHECKPOINT = BUNDLE_ROOT / "weights/unet_transformer/split_0/edge_predictor_best.pth"
if not (CHECKPOINT.parent / "config.json").is_file():
    raise FileNotFoundError("The model config.json must be attached alongside the checkpoint.")
model, WINDOW_SIZE, DOWNSAMPLE = inference.load_model(CHECKPOINT, DEVICE)
model.eval()
for parameter in model.parameters():
    parameter.requires_grad_(False)
if WINDOW_SIZE != 2:
    raise RuntimeError("This validated submission expects the two-frame baseline checkpoint.")

CONFIG = inference.PredictConfig(
    det_threshold=0.99, det_tta=True, pool_kernel_um=5.0,
    edge_activation="softmax", threshold=0.5, use_ilp=False,
    max_parents_per_node=1, max_children_per_node=2,
)
NEURAL_CONFIDENCE = 0.60
DISTANCE_FILL_UM = 4.0
OUTPUT_DIR = Path("/kaggle/working")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
manifest = {
    "started_utc": datetime.now(timezone.utc).isoformat(),
    "test_datasets": [p.stem for p in TEST_VIDEOS],
    "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
    "source_sha256": inference.source_hashes,
    "core_versions": ORIGINAL_CORE_VERSIONS,
    "zarr_version": zarr.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "window_size": WINDOW_SIZE, "downsample": list(DOWNSAMPLE),
    "prediction_config": vars(CONFIG),
    "neural_confidence": NEURAL_CONFIDENCE, "distance_fill_um": DISTANCE_FILL_UM,
    "status": "inference_pending",
}
(OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
print("Model parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
print("Window:", WINDOW_SIZE, "Downsample:", DOWNSAMPLE)
print("GPU allocated:", round(torch.cuda.memory_allocated()/1024**3, 3), "GiB")
print("Model ready; submission settings frozen.")
''')

graph = (root / "graph_output.py").read_text()
graph_helpers, run_function = graph.split("def generate_submission", 1)
markdown("""## 6. Define hybrid links and strict output checks
Preserve confident neural divisions; complete unlinked cells with short physical
distance links. Enforce unique detections, valid temporal edges, one parent and
at most two children. CSV writing uses integer coordinates and IDs.""")
code(graph_helpers)

markdown("""## 7. Define streaming inference
Each video is processed independently. The CSV is first written as a temporary
file, then checked in full and renamed to `submission.csv` only after every
discovered test dataset completes. No training annotations are read.""")
code("def generate_submission" + run_function)

markdown("""## 8. Generate and audit the submission
Run on **all** discovered test videos. Keep this cell enabled in the committed
notebook. Hidden-test reruns discover their own dataset names automatically.""")
code('''
RUN_STARTED = time.perf_counter()
summaries = generate_submission(
    TEST_VIDEOS, inference, model, DEVICE, CONFIG, WINDOW_SIZE, DOWNSAMPLE,
    OUTPUT_DIR, confidence=NEURAL_CONFIDENCE, fill_um=DISTANCE_FILL_UM,
)
manifest.update(status="completed", elapsed_seconds=round(time.perf_counter()-RUN_STARTED, 2),
                total_nodes=sum(s["nodes"] for s in summaries),
                total_edges=sum(s["edges"] for s in summaries),
                completed_utc=datetime.now(timezone.utc).isoformat())
if core_versions() != ORIGINAL_CORE_VERSIONS:
    raise RuntimeError("A core dependency changed during execution.")
(OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
display(pd.DataFrame(summaries))
display(pd.read_csv(OUTPUT_DIR / "submission.csv", nrows=5))
print("RUN ALL COMPLETED — submit the completed version's submission.csv.")
''')

markdown("""## Provenance and interpretation
The pretrained model and inference definitions come from the organizers'
[CellMOT repository](https://github.com/royerlab/kaggle-cell-tracking-competition)
and attached artifact, under its BSD-3-Clause license. The source files are used
from the original bundle, where their license is retained.

This is the submission repair. The original research notebook remains the record
of the MLP experiment, baseline comparison, and single-video threshold selection.
No claim of a higher leaderboard score is made without a scored Kaggle run.
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.13"},
}
nbf.validate(notebook)
output = root.parent / "shriya_submission_fixed.ipynb"
nbf.write(notebook, output)
print(output)
print(len([c for c in cells if c.cell_type == "code"]), "code cells; notebook schema and syntax valid")
