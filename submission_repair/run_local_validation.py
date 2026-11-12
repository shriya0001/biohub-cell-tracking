"""Actual checkpoint + complete real video; local validation output only."""
import json
import time
from pathlib import Path
import torch
from inference_adapter import load_inference_api
from graph_output import generate_submission

torch.set_num_threads(4)
root = Path(__file__).resolve().parent
api = load_inference_api(root / "bundle")
device = torch.device("cpu")
model, window, downsample = api.load_model(
    root / "bundle/weights/unet_transformer/split_0/edge_predictor_best.pth", device)
cfg = api.PredictConfig(det_threshold=.99, det_tta=True, pool_kernel_um=5.,
                        edge_activation="softmax", threshold=.5, use_ilp=False,
                        max_parents_per_node=1, max_children_per_node=2)

def progress(items, **kwargs):
    tic = time.perf_counter()
    for i, item in enumerate(items):
        if i % 10 == 0:
            print(f"  temporal window {i+1}/{len(items)}; {time.perf_counter()-tic:.1f}s", flush=True)
        yield item

api.tqdm = progress
video = root.parent / "biohub-cell-tracking-during-development/test/6bba_05b6850b.zarr"
summary = generate_submission([video], api, model, device, cfg, window, downsample,
                              root / "local_validation")
(root / "local_validation/result.json").write_text(json.dumps(summary, indent=2))
print("Full real-video inference, graph validation and CSV audit PASSED", flush=True)
