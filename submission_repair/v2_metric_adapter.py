"""Array-backed adapter for the pinned organizer metric, valid lineage graphs only."""
import copy
import warnings
from types import SimpleNamespace
from typing import NamedTuple
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

METRIC_SCALE = (1.625, 0.40625, 0.40625)
td = SimpleNamespace(DEFAULT_ATTR_KEYS=SimpleNamespace(
    NODE_ID="node_id", MATCHED_NODE_ID="matched_node_id"))


def centroid_matches(pred_coords, gt_coords, scale=METRIC_SCALE, max_distance=7.0):
    """Return pred-index -> GT-index. Mirror bundled tracksdata's float32
    reciprocal-distance optimal assignment, including its sparse fallbacks.
    A minimum-distance assignment is NOT the same objective.
    """
    result = {}
    for t in np.unique(gt_coords[:, 0]):
        pi = np.flatnonzero(pred_coords[:, 0] == t)
        gi = np.flatnonzero(gt_coords[:, 0] == t)
        if not len(pi) or not len(gi):
            continue
        d = cdist(pred_coords[pi, 1:] * np.asarray(scale),
                  gt_coords[gi, 1:] * np.asarray(scale))
        cols, rows = np.where(d <= max_distance)
        if not len(rows):
            continue
        weights = sp.csr_array((1.0 / (1.0 + d[cols, rows]), (rows, cols)),
                               dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sp.SparseEfficiencyWarning)
            try:
                rr, cc = sp.csgraph.min_weight_full_bipartite_matching(weights, maximize=True)
            except ValueError:
                empty_rows = weights.sum(axis=1) == 0
                empty_cols = weights.sum(axis=0) == 0
                if empty_rows.any():
                    weights[empty_rows, :] = -1.0
                if empty_cols.any():
                    weights[:, empty_cols] = -1.0
                try:
                    rr, cc = sp.csgraph.min_weight_full_bipartite_matching(weights, maximize=True)
                except ValueError:
                    coo = weights.tocoo()
                    dense = np.full(weights.shape, -1.0, dtype=np.float32)
                    dense[coo.row, coo.col] = coo.data
                    rr, cc = linear_sum_assignment(dense, maximize=True)
                keep = ~np.isclose(np.asarray(weights[rr, cc]).ravel(), -1.0)
                rr, cc = rr[keep], cc[keep]
        result.update({int(pi[p]): int(gi[g]) for g, p in zip(rr, cc)})
    return result


class ArrayGraph:
    def __init__(self, coords, edges, ids=None):
        self.coords = np.asarray(coords)
        self.ids = np.arange(len(coords)) if ids is None else np.asarray(ids)
        self.edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        self.succ = {int(i): [] for i in self.ids}
        self.pred = {int(i): [] for i in self.ids}
        for a, b in self.edges:
            self.succ[int(a)].append(int(b))
            self.pred[int(b)].append(int(a))
        self.matching = {}
        self.match_cache = {}

    def node_ids(self):
        return self.ids.tolist()

    def successors(self, i):
        return self.succ[int(i)]

    def predecessors(self, i):
        return self.pred[int(i)]

    def out_degree(self, i):
        return len(self.succ[int(i)])

    def dividing_nodes(self):
        return [i for i in self.node_ids() if self.out_degree(i) >= 2]

    def filter(self, node_ids):
        keep = np.isin(self.ids, node_ids)
        edge_keep = np.isin(self.edges, node_ids).all(axis=1)
        return ArrayGraph(self.coords[keep], self.edges[edge_keep], self.ids[keep])

    def subgraph(self):
        return self


class _Column(list):
    def to_list(self):
        return list(self)


class _MatchedRows(dict):
    def is_empty(self):
        return not self["node_id"]


def _matched_node_attrs(graph):
    return _MatchedRows(node_id=_Column(graph.matching.keys()),
                        matched_node_id=_Column(graph.matching.values()))


def _match_full(pred_graph, gt_graph, scale, max_distance):
    # Full and local division graphs retain original node IDs and ordering.
    key = (tuple(gt_graph.ids), tuple(scale), max_distance)
    if key not in pred_graph.match_cache:
        m = centroid_matches(pred_graph.coords, gt_graph.coords, scale, max_distance)
        pred_graph.match_cache[key] = {
            int(pred_graph.ids[p]): int(gt_graph.ids[g]) for p, g in m.items()}
    matched = copy.copy(pred_graph)
    matched.matching = pred_graph.match_cache[key]
    return matched


def match_divisions(pred_graph, gt_graph, scale=None, max_distance=7.0):
    scale = METRIC_SCALE if scale is None else scale
    return {i: _match_full(pred_graph, sub, scale, max_distance)
            for i, sub in extract_divisions(gt_graph).items()}


def load_gt(path):
    group = zarr.open_group(str(path), mode="r")
    ids = np.asarray(group["nodes/ids"][:]).reshape(-1)
    coords = np.column_stack([group[f"nodes/props/{axis}/values"][:]
                              for axis in ("t", "z", "y", "x")])
    original_edges = np.asarray(group["edges/ids"][:]).reshape(-1, 2)
    to_index = {int(i): j for j, i in enumerate(ids)}
    edges = np.asarray([(to_index[int(a)], to_index[int(b)]) for a, b in original_edges],
                       dtype=np.int64).reshape(-1, 2)
    estimated = float(dict(group.attrs)["geff"]["extra"]["estimated_number_of_nodes"])
    if not np.isfinite(estimated) or estimated <= 0:
        raise ValueError(f"Missing true total-node estimate: {path}")
    if len(to_index) != len(ids) or not np.isfinite(coords).all():
        raise ValueError(f"Invalid GT IDs/coordinates: {path}")
    return ArrayGraph(coords, edges), estimated


def evaluate_arrays(coords, edges, gt, estimated, shape):
    validate_graph(coords, edges, shape)
    graph = ArrayGraph(coords, edges)
    matched = _match_full(graph, gt, METRIC_SCALE, 7.0).matching
    gt_edges = set(map(tuple, gt.edges.tolist()))
    tp = fp = 0
    for a, b in edges:
        ga, gb = matched.get(int(a), -1), matched.get(int(b), -1)
        if (ga, gb) in gt_edges:
            tp += 1
        elif (ga >= 0 and gt.out_degree(ga)) or (gb >= 0 and gt.predecessors(gb)):
            fp += 1
    div = evaluate_divisions(graph, gt, scale=METRIC_SCALE, max_distance=7.0)
    counts = EvaluationResult(tp, fp, len(gt_edges) - tp,
                              div.tp, div.fp, div.fn, len(coords))
    row = per_sample_metrics(counts, estimated, len(set(matched.values())) / len(gt.ids))
    if not np.isfinite(row["adj_edge_jaccard"]):
        raise ValueError("Nonfinite adjusted score: do not silently skip this video")
    row["estimated_nodes"] = estimated
    return row
