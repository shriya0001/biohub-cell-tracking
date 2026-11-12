"""Sparse-supervised neural association on frozen detector outputs."""
from scipy.ndimage import uniform_filter, maximum_filter
from itertools import product

FEATURE_NAMES = [
    "abs_dz_um", "abs_dy_um", "abs_dx_um", "distance_um",
    "source_rank", "target_rank", "source_nearest_margin_um", "target_nearest_margin_um",
    "source_density", "target_density", "motion_residual_um", "has_motion",
    "transformer_probability", "transformer_edge_present",
    "source_center", "target_center", "source_mean", "target_mean",
    "mean_difference", "std_difference", "max_difference", "source_std", "target_std",
]
CANDIDATE_GATE_UM = 12.0  # Movement gate; the evaluation's 7 um is a different tolerance.
MAX_CANDIDATES = 8


def image_features(path, coords):
    group = zarr.open_group(str(path), mode="r")
    q = dict(group.attrs)["image_statistics"]["quantiles"]
    lo, hi = float(q["0.001"]), float(q["0.999"])
    values = np.zeros((len(coords), 4), dtype=np.float32)
    for t in np.unique(coords[:, 0]):
        ids = np.flatnonzero(coords[:, 0] == t)
        frame = np.asarray(group["0"][int(t)], dtype=np.float32)
        frame = np.clip((frame - lo) / (hi - lo), 0, 1)
        # Roughly isotropic physical footprint: 3*1.625 by 9*0.40625 um.
        mean = uniform_filter(frame, size=(3, 9, 9), mode="nearest")
        var = uniform_filter(frame * frame, size=(3, 9, 9), mode="nearest") - mean * mean
        peak = maximum_filter(frame, size=(3, 9, 9), mode="nearest")
        where = tuple(coords[ids, 1:].astype(np.int64).T)
        values[ids] = np.column_stack((frame[where], mean[where],
                                      np.sqrt(np.maximum(var[where], 0)), peak[where]))
    return values


def candidate_features(path, coords, raw_edges):
    xyz = coords[:, 1:].astype(np.float64) * np.asarray(METRIC_SCALE)
    times = coords[:, 0]
    appearances = image_features(path, coords)
    neural = {(int(a), int(b)): float(p) for a, b, p, _ in raw_edges}
    density = np.zeros(len(coords), dtype=np.float32)
    motion = np.zeros_like(xyz)
    has_motion = np.zeros(len(coords), dtype=np.float32)
    for t in np.unique(times):
        ids = np.flatnonzero(times == t)
        density[ids] = np.log1p(cKDTree(xyz[ids]).query_ball_point(
            xyz[ids], r=6.0, return_length=True) - 1)
        prev = np.flatnonzero(times == t - 1)
        if len(prev):
            d, j = cKDTree(xyz[prev]).query(xyz[ids], k=1)
            good = d <= 6.0
            motion[ids[good]] = xyz[ids[good]] - xyz[prev[j[good]]]
            has_motion[ids[good]] = 1
    pairs = set(neural)  # Never discard a baseline transformer edge, even beyond the gate.
    for t in np.unique(times):
        src, dst = np.flatnonzero(times == t), np.flatnonzero(times == t + 1)
        if not len(dst):
            continue
        d, j = cKDTree(xyz[dst]).query(xyz[src], k=min(MAX_CANDIDATES, len(dst)),
                                     distance_upper_bound=CANDIDATE_GATE_UM)
        d, j = np.asarray(d).reshape(len(src), -1), np.asarray(j).reshape(len(src), -1)
        ii, kk = np.where(np.isfinite(d))
        pairs.update((int(src[i]), int(dst[j[i, k]])) for i, k in zip(ii, kk))
    pairs = np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)
    if not len(pairs):
        return pairs, np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
    a, b = pairs.T
    delta = xyz[b] - xyz[a]
    distance = np.linalg.norm(delta, axis=1)
    rank_a, rank_b = np.zeros(len(pairs)), np.zeros(len(pairs))
    min_a, min_b = np.zeros(len(pairs)), np.zeros(len(pairs))
    for endpoint, ranks, nearest in ((a, rank_a, min_a), (b, rank_b, min_b)):
        order = np.lexsort((distance, endpoint))
        boundaries = np.r_[0, np.flatnonzero(np.diff(endpoint[order])) + 1, len(order)]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            idx = order[left:right]
            ranks[idx] = np.arange(len(idx))
            nearest[idx] = distance[idx[0]]
    app_a, app_b = appearances[a], appearances[b]
    prob = np.asarray([neural.get((int(s), int(t)), 0.) for s, t in pairs])
    present = np.asarray([(int(s), int(t)) in neural for s, t in pairs], dtype=float)
    features = np.column_stack((
        np.abs(delta), distance, rank_a, rank_b, distance-min_a, distance-min_b,
        density[a], density[b], np.linalg.norm(delta-motion[a], axis=1), has_motion[a],
        prob, present, app_a[:, 0], app_b[:, 0], app_a[:, 1], app_b[:, 1],
        np.abs(app_a[:, 1]-app_b[:, 1]), np.abs(app_a[:, 2]-app_b[:, 2]),
        np.abs(app_a[:, 3]-app_b[:, 3]), app_a[:, 2], app_b[:, 2],
    )).astype(np.float32)
    if features.shape != (len(pairs), len(FEATURE_NAMES)) or not np.isfinite(features).all():
        raise ValueError("Candidate features are malformed")
    return pairs, features


def supervised_labels(coords, pairs, gt):
    matched = centroid_matches(coords, gt.coords)
    gt_edges = set(map(tuple, gt.edges.tolist()))
    labels = np.full(len(pairs), -1, dtype=np.int8)
    recovered = set()
    for i, (a, b) in enumerate(pairs):
        ga, gb = matched.get(int(a), -1), matched.get(int(b), -1)
        if (ga, gb) in gt_edges:
            labels[i] = 1
            recovered.add((ga, gb))
        elif (ga >= 0 and gt.out_degree(ga)) or (gb >= 0 and gt.predecessors(gb)):
            labels[i] = 0
        # Neither endpoint has relevant annotated evidence: ignore, never negative.
    return labels, len(recovered) / max(1, len(gt_edges))


class LinkMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(len(FEATURE_NAMES), 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def train_link_model(x, y, seed, name):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if min(len(pos), len(neg)) < 20:
        raise ValueError(f"{name}: insufficient supervised links ({len(pos)} positive, {len(neg)} negative)")
    # Keep all positives; a bounded uniform negative sample. Mean/std use TRAIN only.
    if len(neg) > max(10_000, 8 * len(pos)):
        neg = rng.choice(neg, max(10_000, 8 * len(pos)), replace=False)
    take = np.r_[pos, neg]
    x, y = x[take], y[take].astype(np.float32)
    mean, std = x.mean(axis=0), np.maximum(x.std(axis=0), 0.05)
    xt = torch.as_tensor(np.clip((x-mean)/std, -12, 12), device=DEVICE)
    yt = torch.as_tensor(y, device=DEVICE)
    net = LinkMLP().to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(len(neg)/len(pos), device=DEVICE))
    history = []
    for epoch in range(1, 31):
        net.train()
        total = 0.
        order = torch.randperm(len(xt), device=DEVICE)
        for batch in order.split(2048):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(xt[batch]), yt[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        history.append(dict(model=name, epoch=epoch, train_loss=total/len(xt),
                            positive=len(pos), negative=len(neg)))
        if epoch == 1 or epoch % 10 == 0:
            print(name, history[-1], flush=True)
    net.eval().cpu()
    package = dict(net=net, mean=mean, std=std)
    torch.save(dict(state_dict=net.state_dict(), mean=mean.tolist(), std=std.tolist(),
                    features=FEATURE_NAMES, seed=seed), OUTPUT_DIR / f"link_model_{name}.pt")
    return package, history


def link_probabilities(package, features):
    result = []
    with torch.inference_mode():
        for start in range(0, len(features), 65536):
            x = np.clip((features[start:start+65536]-package["mean"])/package["std"], -12, 12)
            result.append(torch.sigmoid(package["net"](torch.from_numpy(x))).numpy())
    return np.concatenate(result) if result else np.empty(0, dtype=np.float32)


def prune_isolated_nodes(coords, edges):
    keep = np.zeros(len(coords), dtype=bool)
    keep[edges.ravel()] = True
    # Boundary detections have less temporal evidence; keep them.
    keep |= (coords[:, 0] == coords[:, 0].min()) | (coords[:, 0] == coords[:, 0].max())
    mapping = np.full(len(coords), -1, dtype=np.int64)
    mapping[keep] = np.arange(keep.sum())
    return coords[keep], mapping[edges]


def decode_candidate(coords, pairs, features, learned_probability, settings, baseline_edges=None):
    if settings.get("kind") == "baseline_cleanup":
        if baseline_edges is None:
            raise ValueError("Cleanup control requires the unmodified baseline graph")
        return prune_isolated_nodes(coords, baseline_edges)
    distance, neural, present = features[:, 3], features[:, 12], features[:, 13]
    prior = np.where(present > 0, neural, 0.8*np.exp(-distance/4.0))
    weight = settings["learned_weight"]
    scores = weight * learned_probability + (1-weight) * prior
    order = np.argsort(-scores, kind="stable")
    parent = np.full(len(coords), -1, dtype=np.int64)
    children = [[] for _ in coords]
    primary_scores = np.zeros(len(coords))
    # First form one-to-one continuations. All choices use image/model evidence.
    for i in order:
        if scores[i] < settings["link_threshold"]:
            break
        a, b = map(int, pairs[i])
        if not children[a] and parent[b] < 0:
            children[a].append(b)
            primary_scores[a] = scores[i]
            parent[b] = a
    xyz = coords[:, 1:] * np.asarray(METRIC_SCALE)
    # A second child requires two confident links and plausible daughter geometry.
    for i in order:
        if scores[i] < settings["division_threshold"]:
            break
        a, b = map(int, pairs[i])
        if len(children[a]) != 1 or parent[b] >= 0:
            continue
        c = children[a][0]
        if primary_scores[a] < settings["division_threshold"]:
            continue
        separation = np.linalg.norm(xyz[b]-xyz[c])
        if (distance[i] <= 6.0 and np.linalg.norm(xyz[c]-xyz[a]) <= 6.0
                and 2.0 <= separation <= 10.0
                and np.linalg.norm((xyz[b]+xyz[c])/2-xyz[a]) <= 4.0):
            children[a].append(b)
            parent[b] = a
    edges = np.asarray([(a, b) for a, kids in enumerate(children) for b in kids],
                       dtype=np.int64).reshape(-1, 2)
    if settings["prune_isolated"]:
        return prune_isolated_nodes(coords, edges)
    return coords, edges


CANDIDATE_SETTINGS = [dict(kind="neural", learned_weight=w, link_threshold=l,
                           division_threshold=d, prune_isolated=p)
                      for w, l, d, p in product((0.35, 0.65), (0.45, 0.65),
                                                (0.80, 0.95), (False, True))]
CANDIDATE_SETTINGS.append(dict(kind="baseline_cleanup", prune_isolated=True))
