"""Generate notebook text and check syntax/schema only. Never execute its cells."""
import ast
import hashlib
import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "shriya_submission_fixed.ipynb"
baseline_hash = hashlib.sha256(BASELINE.read_bytes()).hexdigest()
base = nbf.read(BASELINE, as_version=4)
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    ast.parse(text)
    cells.append(nbf.v4.new_code_cell(text.strip() + "\n"))


def definitions(path, names):
    source = path.read_text()
    selected = []
    found = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            defined = {node.name}
        elif isinstance(node, ast.Assign):
            defined = {n.id for n in node.targets if isinstance(n, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined = {node.target.id}
        else:
            continue
        if defined & names:
            selected.append(ast.get_source_segment(source, node))
            found |= defined
    assert names <= found, names - found
    return "\n\n".join(selected)


md(r"""
# Shriya v2 — train a new association model, require a full-score improvement

**Second notebook; keep `shriya_submission_fixed.ipynb` as submission 1.**
This continues its frozen detector, repaired offline setup, and CSV validation.
It actually trains two small neural link models using detector-generated candidates,
image appearance, physical motion, density, and transformer confidence. It does
not retrain the 3D detector. Labels without relevant annotation are ignored.
An additional baseline-plus-cleanup control identifies improvements that come
from detection filtering alone; such a result is not called a neural-model gain.

**Kaggle settings:** attach the Biohub competition data and
`thibautgoldsborough/cellmot-baseline-artifacts` (or the mbotejoseph mirror),
enable a CUDA GPU, turn Internet off, start a fresh session, and Run All.
Upload this whole notebook; do not paste it below the old notebook's installers.

**Acceptance criterion:** score = weighted adjusted edge Jaccard + 0.1 ×
micro division Jaccard. Per video,
`adjusted = max(0, edge_J * (1 - 0.1*(predicted_nodes-estimated_nodes)/estimated_nodes))`.
The node estimate comes from GEFF metadata, **not the sparse annotated-node count**.
Scores are not capped at 1. Node matching and division scoring are recomputed
after optional removal of isolated interior detections.

The model must improve the combined score by at least **0.002 absolute** on tuning
and on a fresh, frozen audit; cross-embryo audit must also improve and neither
embryo may regress under the final ensemble. Otherwise this notebook emits the
repaired baseline. An experiment error also produces a clearly reported baseline
fallback. A fallback is not a second improved model.

**No training or inference was executed locally to prepare this notebook.**
All results below must be produced by your Kaggle run. A validation gain does not
guarantee a leaderboard gain or successful hidden execution.
""")

# Preserve exactly the existing five setup/inference code cells and their headings.
count = 0
for cell in base.cells[1:]:
    if cell.cell_type == "code":
        count += 1
        code(cell.source)
        if count == 5:
            break
    else:
        md(cell.source)

md("""## 6. Preserve the repaired baseline and output checks
The first submission's hybrid decoder remains the comparator and fallback.
Every output graph must satisfy the same parent/child, coordinate and CSV checks.""")
graph_source = (ROOT / "graph_output.py").read_text()
graph_helpers, stream_source = graph_source.split("def generate_submission", 1)
code(graph_helpers)

md("""## 7. Define sparse-aware matching and the lightweight graph adapter
No new graph-library installation is required. This adapter targets valid,
consecutive-frame lineages with one parent and at most two children. Matching
mirrors the bundled tracksdata reciprocal-distance assignment and sparse fallback.
GT IDs are remapped consistently; local division subgraphs retain those IDs.""")
code((ROOT / "v2_metric_adapter.py").read_text())

division_names = {
    "DivisionCounts", "DivisionScores", "extract_divisions", "_matched_division_nodes",
    "_is_strongly_connected_division", "_bipartite_max_matching", "score_divisions",
    "_gt_weak_component_ids", "_branch_component_evidence", "_pred_division_fork_sets",
    "evaluate_divisions",
}
metric_names = {"EvaluationResult", "ADJUSTMENT_ALPHA", "SCORE_DIVISION_WEIGHT", "COUNT_COLUMNS",
                "_jaccard", "per_sample_metrics", "summarise"}
official = "from __future__ import annotations\n\n" + definitions(
    ROOT / "reference/division_metrics.py", division_names) + "\n\n" + definitions(
    ROOT / "reference/metrics.py", metric_names)
ast.parse(official)
hashes = {name: hashlib.sha256((ROOT / "reference" / name).read_bytes()).hexdigest()
          for name in ("metrics.py", "division_metrics.py",
                       "tracksdata/tracksdata/metrics/_matching.py",
                       "tracksdata/tracksdata/metrics/_ctc_metrics.py")}
implementation_sha = hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in
    ("v2_metric_adapter.py", "v2_model.py", "v2_experiment.py", "build_v2_notebook.py"))).hexdigest()
md("""## 8. Load the pinned organizer division and aggregation functions
The embedded function bodies are unchanged from the organizer sources retrieved
on 2026-09-30. Only graph access/matching uses the adapter above. This avoids the
dependency failure while preserving local directed division tests, one-to-one
fork pairing, sparse false-positive rules, and official aggregation.

Sources: [metric implementation](https://github.com/royerlab/kaggle-cell-tracking-competition/blob/main/src/tracking_cellmot/metrics.py),
[division implementation](https://github.com/royerlab/kaggle-cell-tracking-competition/blob/main/src/tracking_cellmot/division_metrics.py).
The adapter has not undergone broad parity testing against the installed official
graph package. The Kaggle sanity checks below cover perfect/missed divisions,
edge errors, node overcount and weighted aggregation; Kaggle remains authoritative.""")
code("METRIC_SOURCE_HASHES = " + repr(hashes) + "\nV2_IMPLEMENTATION_SHA = " + repr(implementation_sha) +
     "\n\n# Pinned organizer function source; printed neither downloaded nor installed at runtime.\n" +
     "OFFICIAL_METRIC_SOURCE = " + repr(official) +
     '\nexec(compile(OFFICIAL_METRIC_SOURCE, "<pinned-organizer-metrics>", "exec"), globals())\n' +
     'manifest.update(metric_sha256=METRIC_SOURCE_HASHES, v2_implementation_sha256=V2_IMPLEMENTATION_SHA)\n' +
     'print("Pinned metric coefficients:", ADJUSTMENT_ALPHA, SCORE_DIVISION_WEIGHT)\n')

model_source = (ROOT / "v2_model.py").read_text()
features, model_defs = model_source.split("class LinkMLP", 1)
md("""## 9. Define image, motion and candidate-link features
Read one image frame at a time. Use physical distances, local intensity summaries,
competition among nearby cells, previous-frame motion and transformer confidence.
Enumerate up to eight nearby targets per source within 12 µm and retain every
existing transformer candidate. The 7 µm metric tolerance is not a movement gate.
Only annotated continuation evidence supplies negatives; unknown links are ignored.""")
code(features)
md("""## 10. Define actual neural training and constrained graph decoding
Each embryo supplies a separate 23→64→32→1 MLP trained for 30 epochs with weighted
binary cross-entropy. Features are standardized using that model's training data.
Training loss is diagnostic; it never selects the submission.

The decoder blends learned and pretrained/distance confidence, creates one-to-one
continuations, then allows a second child only with strong pair confidence and
plausible daughter geometry. A finite set of 16 settings tests blending, link and
division thresholds, and isolated-node removal. A seventeenth candidate applies
only isolated-node cleanup to the original baseline edges. No estimated node count is used
to choose detections during inference.""")
code("class LinkMLP" + model_defs)

experiment = (ROOT / "v2_experiment.py").read_text()
setup_helpers, remaining = experiment.split("def train_both_models", 1)
train_helpers, remaining = ("def train_both_models" + remaining).split("def tune_candidates", 1)
tune_helpers, remaining = ("def tune_candidates" + remaining).split("def audit_frozen_candidate", 1)
audit_helpers, checks = ("def audit_frozen_candidate" + remaining).split("def metric_self_checks", 1)

md("""## 11. Set the experiment budget, partitions and cache
Use 16 complete training videos: per embryo, four train, two tune and two audit.
Each partition includes videos with and without annotated divisions. Freeze the
split with seed 20260930; exclude visible test copies and the earlier development
video. Metadata is used only to stratify; audit scores remain unseen during tuning.

This is a bounded first experiment, not a statistically conclusive study. Only two
embryos are available. The pretrained detector's training provenance is not known
to be disjoint; cross-embryo claims apply to the new link scorer, not the full detector.
Caches contain predictions/features, not full image volumes.""")
code(setup_helpers)

md("""## 12. Check the metric and freeze the video split
These small metric checks run on Kaggle before development inference. A failed
experiment check disables v2 and leaves the baseline submission path available.""")
code("def metric_self_checks" + checks + '''
try:
    metric_self_checks()
    SPLITS = make_splits()
    display(SPLITS[["dataset", "embryo", "split", "has_division", "gt_edges"]])
    print(SPLITS.groupby(["embryo", "split"]).size())
except Exception as error:
    record_experiment_failure("metric/split preparation", error)
''')

md("""## 13. Train the two link models
Generate and cache predictions for the eight training videos, then train real
PyTorch models. `supervision.csv` reports positive/negative/ignored candidate counts
and recall of annotated edges within detector-generated candidates. The two models
remain separate so the opposite-embryo model can be evaluated without scorer leakage.""")
code(train_helpers + '''
LINK_MODELS = {}
if EXPERIMENT["ok"]:
    try:
        LINK_MODELS = train_both_models(SPLITS)
        display(pd.read_csv(OUTPUT_DIR / "training_history.csv").groupby("model").tail(1))
    except Exception as error:
        record_experiment_failure("neural training", error)
''')

md("""## 14. Tune using the full combined score, then freeze one candidate
Score four tuning videos. For embryo A use only the model trained on embryo B,
and vice versa. Recompute matching after node pruning and use each video's actual
GEFF total-node estimate. Select once on aggregated **combined score**, then save
`frozen_candidate.json` before any audit scoring.""")
code(tune_helpers + '''
FROZEN = None
if EXPERIMENT["ok"]:
    try:
        FROZEN = tune_candidates(SPLITS, LINK_MODELS)
        print("Frozen settings:", FROZEN)
    except Exception as error:
        record_experiment_failure("full-score tuning", error)
''')

md("""## 15. Audit the frozen candidate and decide the submission model
Evaluate four untouched videos. Compare baseline, the final two-model probability
ensemble, and opposite-embryo predictions. Accept only if tuning, ensemble audit,
and cross-embryo audit each beat baseline by ≥0.002 combined score, with no ensemble
regression in either embryo and annotated divisions in both audit subsets.

No retraining or alternative threshold search follows this audit. If it fails,
keep the baseline; do not repeatedly tune against these audit videos. The evidence
is `audit_scores.csv` plus per-video TP/FP/FN and node counts in `audit_per_video.csv`.
The same frozen models and ensemble are used for test inference. If the cleanup
control wins, `kind=baseline_cleanup` identifies it explicitly: the two candidate
audit columns are identical and no gain is attributed to the trained models.""")
code(audit_helpers + '''
if EXPERIMENT["ok"]:
    try:
        AUDIT = audit_frozen_candidate(SPLITS, LINK_MODELS, FROZEN)
    except Exception as error:
        record_experiment_failure("frozen audit", error)
print("Submission selection:", EXPERIMENT)
''')

md("""## 16. Define final streaming inference
Use the audited method (ensemble or cleanup control) only when every gate passed;
otherwise use submission 1's hybrid decoder. This path never reads test labels or estimated test node counts.
Discover all test videos dynamically, validate each graph, audit the full CSV and
rename the temporary file only after completion. Do not disable this step.""")
selection_code = '''
def selected_graph(path, coords, raw_edges, scale):
    if not EXPERIMENT["use_improvement"]:
        return coords, hybrid_edges(coords, raw_edges, scale, NEURAL_CONFIDENCE, DISTANCE_FILL_UM)
    if not np.allclose(scale, METRIC_SCALE):
        raise ValueError("Unexpected test voxel scale")
    if EXPERIMENT["settings"]["kind"] == "baseline_cleanup":
        edges = hybrid_edges(coords, raw_edges, scale, NEURAL_CONFIDENCE, DISTANCE_FILL_UM)
        return prune_isolated_nodes(coords, edges)
    pairs, features = candidate_features(path, coords, raw_edges)
    probability = np.mean([link_probabilities(m, features) for m in LINK_MODELS.values()], axis=0)
    return decode_candidate(coords, pairs, features, probability, EXPERIMENT["settings"])
'''
stream = "def generate_submission" + stream_source
old = "edges = hybrid_edges(coords, raw_edges, ds.scale, confidence, fill_um)"
assert stream.count(old) == 1
stream = stream.replace(old, "coords, edges = selected_graph(path, coords, raw_edges, ds.scale)")
code(selection_code + "\n" + stream)

md("""## 17. Generate submission 2 and save the evidence
Complete **Save Version → Save & Run All**. Submit only a successful version whose
output contains `submission.csv`. `selection.json` states whether this is v2 or the
baseline fallback; a generated CSV alone does not establish Kaggle scoring success.
The development stage adds 16 full videos plus feature extraction to baseline
runtime; no hidden-test runtime guarantee is made.""")
code('''
manifest.update(experiment=EXPERIMENT, status="inference_running")
(OUTPUT_DIR / "selection.json").write_text(json.dumps(EXPERIMENT, indent=2))
(OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
try:
    summary = generate_submission(TEST_VIDEOS, inference, model, DEVICE, CONFIG,
                                  WINDOW_SIZE, DOWNSAMPLE, OUTPUT_DIR,
                                  NEURAL_CONFIDENCE, DISTANCE_FILL_UM)
    manifest.update(status="csv_ready", finished_utc=datetime.now(timezone.utc).isoformat())
    display(pd.DataFrame(summary))
    print("Selected:", EXPERIMENT["selected_method"])
except Exception as error:
    manifest.update(status="inference_failed", error=f"{type(error).__name__}: {error}")
    raise
finally:
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
''')

md("""## Read the result before selecting final submissions

- **`use_improvement: true`**: v2 passed the predefined local combined-score gates.
  Compare its actual Kaggle score with the repaired baseline after both score.
  Check `selected_method`: `neural` uses the new models; `baseline_cleanup` uses
  only temporal detection filtering and must not be reported as a training gain.
- **`use_improvement: false`**: no new improvement is established. Read `reason`,
  `checks`, and any `experiment_error.txt`; this CSV uses the baseline.
- Keep `audit_scores.csv`, `audit_per_video.csv`, `selection.json` and the training
  history with your experiment record. Share these outputs for the next iteration.

The [competition rules](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/rules)
allow up to two final submissions. Explicitly select your two successful entries;
do not rely on an assumption that public-score ordering identifies the private best.
No leaderboard improvement is claimed by this notebook before scoring.
""")

license_text = (ROOT / "reference/LICENSE").read_text()
tracks_license = license_text.replace("Copyright (c) 2026, Thibaut Goldsborough",
                                     "Copyright (c) 2025-present, Jordao Bragantini <jordao.bragantini@czbiohub.org>")
md("## Source attribution and licenses\n\nOrganizer metric functions: CellMOT, BSD-3-Clause. "
   "Matching adapter derived from tracksdata, BSD-3-Clause. "
   "Source hashes are recorded in the run manifest.\n\n```text\n" + license_text +
   "\n```\n\nMatching source license notice:\n\n```text\n" + tracks_license + "\n```")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = dict(base.metadata)
nbf.validate(notebook)
output = ROOT.parent / "shriya_model_improvement_v2.ipynb"
nbf.write(notebook, output)
assert hashlib.sha256(BASELINE.read_bytes()).hexdigest() == baseline_hash
print(output)
print(f"{sum(c.cell_type == 'code' for c in cells)} code cells; syntax/schema checked; NO cells executed.")
print("Original baseline unchanged:", baseline_hash)
