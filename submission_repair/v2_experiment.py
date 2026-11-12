"""Reproducible training, cross-embryo tuning, and a single frozen audit."""
import traceback

SPLIT_SEED = 20260930
MIN_COMBINED_GAIN = 0.002
# Historical development and visible test copies are not fresh validation.
EXCLUDED_DEVELOPMENT = {"44b6_0113de3b", "44b6_0b24845f", "6bba_05b6850b",
                        "6bba_05db0fb1", "6bba_1d0d8384"}
EXPERIMENT = {"ok": True, "use_improvement": False, "selected_method": "baseline", "reason": "not evaluated"}


def record_experiment_failure(stage, error):
    EXPERIMENT.update(ok=False, use_improvement=False, selected_method="baseline",
                      reason=f"{stage} failed: {type(error).__name__}: {error}")
    (OUTPUT_DIR / "experiment_error.txt").write_text(traceback.format_exc())
    (OUTPUT_DIR / "selection.json").write_text(json.dumps(EXPERIMENT, indent=2))
    print("EXPERIMENT STOPPED; repaired baseline will be submitted.", EXPERIMENT["reason"], flush=True)
    traceback.print_exc()


def make_splits():
    records = []
    for path in sorted((COMPETITION_ROOT / "train").glob("*.zarr")):
        if path.stem in EXCLUDED_DEVELOPMENT:
            continue
        gt, estimated = load_gt(path.with_suffix(".geff"))
        if len(gt.edges) < 40:
            continue
        records.append(dict(dataset=path.stem, embryo=path.stem.split("_")[0],
                            path=str(path), has_division=bool(gt.dividing_nodes()),
                            gt_nodes=len(gt.ids), gt_edges=len(gt.edges), estimated_nodes=estimated))
    table = pd.DataFrame(records)
    if table.empty or set(table.embryo) != {"44b6", "6bba"}:
        raise ValueError("Expected both training embryos with paired GEFF annotations")
    rng = np.random.default_rng(SPLIT_SEED)
    chosen = []
    for embryo in sorted(table.embryo.unique()):
        for division in (False, True):
            pool = table[(table.embryo == embryo) & (table.has_division == division)]
            if len(pool) < 4:
                raise ValueError(f"Insufficient division-stratified videos for {embryo}")
            selected = pool.iloc[rng.permutation(len(pool))[:4]].to_dict("records")
            for row, split in zip(selected, ("train", "train", "tune", "audit")):
                row["split"] = split
                chosen.append(row)
    result = pd.DataFrame(chosen).sort_values(["split", "embryo", "dataset"]).reset_index(drop=True)
    if result.dataset.duplicated().any():
        raise ValueError("Overlapping development partitions")
    result.to_csv(OUTPUT_DIR / "split_manifest.csv", index=False)
    return result


def prediction_cache(row):
    path = Path(row["path"])
    key = hashlib.sha256(json.dumps(dict(
        implementation=V2_IMPLEMENTATION_SHA, checkpoint=manifest["checkpoint_sha256"],
        source=manifest["source_sha256"], config=vars(CONFIG), path=str(path),
        window=WINDOW_SIZE, downsample=list(DOWNSAMPLE)), sort_keys=True).encode()).hexdigest()[:16]
    cache = OUTPUT_DIR / "development_cache" / f"{path.stem}_{key}.npz"
    if cache.exists():
        return cache
    cache.parent.mkdir(exist_ok=True)
    ds = inference.open_dataset(path, normalize=False, load_image=False)
    if not np.allclose(ds.scale, METRIC_SCALE):
        raise ValueError("Unexpected voxel scale; metric and features must agree")
    started = time.perf_counter()
    with torch.inference_mode():
        coords, raw_edges = inference.predict_video(model, path.with_suffix(""), DEVICE, CONFIG,
                                                    window_size=WINDOW_SIZE, downsample=DOWNSAMPLE)
    coords = np.asarray(coords)
    raw_edges = np.asarray(raw_edges, dtype=np.float64).reshape(-1, 4)
    base = hybrid_edges(coords, raw_edges, ds.scale)
    validate_graph(coords, base, ds.image_shape)
    pairs, features = candidate_features(path, coords, raw_edges)
    partial = cache.with_suffix(".partial")
    with partial.open("wb") as handle:
        np.savez_compressed(handle, coords=coords, raw_edges=raw_edges, baseline=base,
                            pairs=pairs, features=features, shape=ds.image_shape)
    partial.replace(cache)
    print(f"Cached {path.stem}: {len(coords):,} nodes, {len(pairs):,} candidates, "
          f"{time.perf_counter()-started:.1f}s", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def read_cache(row):
    with np.load(prediction_cache(row), allow_pickle=False) as stored:
        return {k: stored[k] for k in stored.files}


def train_both_models(split_table):
    models, histories, supervision = {}, [], []
    for embryo in sorted(split_table.embryo.unique()):
        xs, ys = [], []
        for row in split_table[(split_table.embryo == embryo) &
                               (split_table.split == "train")].to_dict("records"):
            data = read_cache(row)
            gt, _ = load_gt(Path(row["path"]).with_suffix(".geff"))
            labels, coverage = supervised_labels(data["coords"], data["pairs"], gt)
            valid = labels >= 0
            xs.append(data["features"][valid])
            ys.append(labels[valid])
            supervision.append(dict(dataset=row["dataset"], embryo=embryo,
                                     positives=int((labels == 1).sum()),
                                     negatives=int((labels == 0).sum()),
                                     ignored=int((labels < 0).sum()), candidate_edge_recall=coverage))
            print("Supervision:", supervision[-1], flush=True)
        package, history = train_link_model(np.concatenate(xs), np.concatenate(ys),
                                            SPLIT_SEED + len(models), embryo)
        models[embryo] = package
        histories.extend(history)
    pd.DataFrame(histories).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    pd.DataFrame(supervision).to_csv(OUTPUT_DIR / "supervision.csv", index=False)
    return models


def scored_row(row, data, coords, edges, gt, estimated, candidate):
    scores = evaluate_arrays(coords, edges, gt, estimated, tuple(data["shape"]))
    scores.update(dataset=row["dataset"], embryo=row["embryo"], candidate=candidate)
    return scores


def summary_record(rows, candidate, embryo="all"):
    subset = [r for r in rows if r["candidate"] == candidate
              and (embryo == "all" or r["embryo"] == embryo)]
    if not subset:
        raise ValueError("Cannot aggregate an empty evaluation")
    summary = summarise(subset)
    if summary["n_adj"] != len(subset) or not np.isfinite(summary["score"]):
        raise ValueError("Incomplete combined-score evaluation")
    summary.update(candidate=candidate, embryo=embryo,
                   num_pred_nodes=sum(r["num_pred_nodes"] for r in subset),
                   estimated_nodes=sum(r["estimated_nodes"] for r in subset))
    return summary


def tune_candidates(split_table, models):
    rows = []
    for row in split_table[split_table.split == "tune"].to_dict("records"):
        data = read_cache(row)
        gt, estimated = load_gt(Path(row["path"]).with_suffix(".geff"))
        other = next(e for e in models if e != row["embryo"])
        prob = link_probabilities(models[other], data["features"])
        rows.append(scored_row(row, data, data["coords"], data["baseline"], gt, estimated, "baseline"))
        for i, settings in enumerate(CANDIDATE_SETTINGS):
            coords, edges = decode_candidate(data["coords"], data["pairs"], data["features"],
                                             prob, settings, data["baseline"])
            rows.append(scored_row(row, data, coords, edges, gt, estimated, f"candidate_{i:02d}"))
        print("Full-metric tuning finished:", row["dataset"], flush=True)
    summaries = [summary_record(rows, f"candidate_{i:02d}") for i in range(len(CANDIDATE_SETTINGS))]
    for i, summary in enumerate(summaries):
        summary["kind"] = CANDIDATE_SETTINGS[i]["kind"]
    base = summary_record(rows, "baseline")
    base["kind"] = "baseline"
    best = max(summaries, key=lambda r: (r["score"], r["kind"] == "baseline_cleanup"))
    index = int(best["candidate"].split("_")[-1])
    frozen = dict(settings=CANDIDATE_SETTINGS[index], candidate=best["candidate"],
                  tune_baseline=base["score"], tune_candidate=best["score"],
                  min_gain=MIN_COMBINED_GAIN,
                  implementation_sha256=V2_IMPLEMENTATION_SHA,
                  metric_sha256=METRIC_SOURCE_HASHES)
    # Written BEFORE the audit videos are scored. No alternative is tried on audit.
    (OUTPUT_DIR / "frozen_candidate.json").write_text(json.dumps(frozen, indent=2))
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "tuning_per_video.csv", index=False)
    table = pd.DataFrame([base] + summaries).sort_values("score", ascending=False)
    table.to_csv(OUTPUT_DIR / "tuning_scores.csv", index=False)
    display(table[["candidate", "kind", "edge_jaccard", "adj_edge_jaccard", "division_jaccard", "score"]])
    return frozen


def audit_frozen_candidate(split_table, models, frozen):
    rows = []
    for row in split_table[split_table.split == "audit"].to_dict("records"):
        data = read_cache(row)
        gt, estimated = load_gt(Path(row["path"]).with_suffix(".geff"))
        probabilities = {e: link_probabilities(m, data["features"]) for e, m in models.items()}
        other = next(e for e in models if e != row["embryo"])
        ensemble = np.mean(list(probabilities.values()), axis=0)
        rows.append(scored_row(row, data, data["coords"], data["baseline"], gt, estimated, "baseline"))
        for name, prob in (("ensemble", ensemble), ("cross_embryo", probabilities[other])):
            coords, edges = decode_candidate(data["coords"], data["pairs"], data["features"],
                                             prob, frozen["settings"], data["baseline"])
            rows.append(scored_row(row, data, coords, edges, gt, estimated, name))
        print("Frozen audit finished:", row["dataset"], flush=True)
    summaries = [summary_record(rows, c, e) for e in ("all", "44b6", "6bba")
                 for c in ("baseline", "ensemble", "cross_embryo")]
    for summary in summaries:
        summary["kind"] = "baseline" if summary["candidate"] == "baseline" else frozen["settings"]["kind"]
    by = {(r["embryo"], r["candidate"]): r for r in summaries}
    base = by["all", "baseline"]["score"]
    improved = by["all", "ensemble"]["score"]
    cross = by["all", "cross_embryo"]["score"]
    checks = dict(
        tuning_gain=frozen["tune_candidate"] >= frozen["tune_baseline"] + MIN_COMBINED_GAIN,
        heldout_video_gain=improved >= base + MIN_COMBINED_GAIN,
        cross_embryo_gain=cross >= base + MIN_COMBINED_GAIN,
        no_embryo_regression=all(by[e, "ensemble"]["score"] >= by[e, "baseline"]["score"]
                                  for e in ("44b6", "6bba")),
        divisions_present=all(sum(r["division_tp"]+r["division_fn"] for r in rows
                                 if r["candidate"] == "baseline" and r["embryo"] == e) > 0
                              for e in ("44b6", "6bba")),
    )
    accepted = all(checks.values())
    EXPERIMENT.update(ok=True, use_improvement=accepted, checks=checks,
                      baseline_combined=base, candidate_combined=improved,
                      combined_gain=improved-base, cross_embryo_combined=cross,
                      settings=frozen["settings"],
                      selected_method=frozen["settings"]["kind"] if accepted else "baseline",
                      reason="Passed full-metric audit" if accepted else "No improvement verified by all audit gates",
                      models_retrained_after_audit=False)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "audit_per_video.csv", index=False)
    table = pd.DataFrame(summaries)
    table.to_csv(OUTPUT_DIR / "audit_scores.csv", index=False)
    (OUTPUT_DIR / "selection.json").write_text(json.dumps(EXPERIMENT, indent=2))
    display(table[["embryo", "candidate", "kind", "num_pred_nodes", "estimated_nodes",
                   "edge_jaccard", "adj_edge_jaccard", "division_jaccard", "score"]])
    print("VERIFIED VALIDATION GAIN; NEW METHOD SELECTED" if accepted else
          "NO VERIFIED IMPROVEMENT; BASELINE SELECTED", checks, flush=True)
    print("Selected method:", EXPERIMENT["selected_method"],
          "(cleanup control does not use the newly trained scorer)", flush=True)
    return table


def metric_self_checks():
    # Run only in Kaggle. These are sanity checks, not a claim of broad parity testing.
    coords = np.array([[0, 10, 20, 20], [1, 10, 20, 20],
                       [2, 10, 10, 20], [2, 10, 30, 20],
                       [3, 10, 10, 20], [3, 10, 30, 20]], dtype=np.int64)
    edges = np.array([[0, 1], [1, 2], [1, 3], [2, 4], [3, 5]], dtype=np.int64)
    gt = ArrayGraph(coords, edges)
    shape = (4, 64, 256, 256)
    perfect = evaluate_arrays(coords, edges, gt, 6, shape)
    assert perfect["edge_tp"] == 5 and perfect["division_tp"] == 1
    assert np.isclose(summarise([perfect])["score"], 1.1)
    extra = np.vstack((coords, [[1, 50, 200, 200]]))
    excess = evaluate_arrays(extra, edges, gt, 6, shape)
    assert excess["edge_tp"] == 5 and excess["num_pred_nodes"] == 7
    assert np.isclose(excess["adj_edge_jaccard"], 1-0.1/6)
    missing = evaluate_arrays(coords, edges[[0, 1, 3, 4]], gt, 6, shape)
    assert missing["edge_fn"] == 1 and missing["division_fn"] == 1
    assert summarise([missing])["score"] < summarise([perfect])["score"]
    # Aggregate weighting must be edge-denominator weighted, not a plain video mean.
    wrong_edges = edges.copy()
    wrong_edges[-1] = [2, 5]
    wrong = evaluate_arrays(coords, wrong_edges, gt, 6, shape)
    assert (wrong["edge_tp"], wrong["edge_fp"], wrong["edge_fn"]) == (4, 1, 1)
    multi = summarise([perfect, wrong])
    expected = (perfect["adj_edge_jaccard"]*5 + wrong["adj_edge_jaccard"]*6)/11
    assert np.isclose(multi["adj_edge_jaccard"], expected)
    print("Full-metric sanity checks passed, including division and node-count adjustment.")
