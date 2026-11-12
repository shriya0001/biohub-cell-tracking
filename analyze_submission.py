import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

p = Path("/Users/thakurrine/Downloads/submission.csv")
df = pd.read_csv(p)

print("shape", df.shape, "size_mib", p.stat().st_size / 1024**2)
print("columns", df.columns.tolist())
print("dtypes", df.dtypes.astype(str).to_dict())
print(
    "ids",
    df.id.min(),
    df.id.max(),
    df.id.is_unique,
    np.array_equal(df.id.to_numpy(), np.arange(len(df))),
)
print("row_types", df.row_type.value_counts().to_dict())
print("datasets", df.dataset.unique().tolist())

rows = []
for ds, g in df.groupby("dataset", sort=False):
    n = g[g.row_type == "node"].copy()
    e = g[g.row_type == "edge"].copy()
    by_t = n.groupby("t").size()
    coords = {c: (int(n[c].min()), int(n[c].max())) for c in ["z", "y", "x"]}
    node_ids = set(n.node_id.astype(int))
    src = e.source_id.astype(int)
    tgt = e.target_id.astype(int)
    node_t = dict(zip(n.node_id.astype(int), n.t.astype(int)))
    consecutive = sum(
        node_t.get(int(b), -999) == node_t.get(int(a), -999) + 1
        for a, b in zip(src, tgt)
    )
    indeg = tgt.value_counts()
    outdeg = src.value_counts()

    parent = {i: i for i in node_ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        a = find(a)
        b = find(b)
        if a != b:
            parent[b] = a

    for a, b in zip(src, tgt):
        union(int(a), int(b))
    comps = Counter(find(i) for i in node_ids)

    rows.append(
        dict(
            dataset=ds,
            rows=len(g),
            nodes=len(n),
            edges=len(e),
            frames=by_t.size,
            t_min=int(by_t.index.min()),
            t_max=int(by_t.index.max()),
            nodes_frame_min=int(by_t.min()),
            nodes_frame_mean=round(float(by_t.mean()), 1),
            nodes_frame_max=int(by_t.max()),
            z=str(coords["z"]),
            y=str(coords["y"]),
            x=str(coords["x"]),
            bad_refs=int((~src.isin(node_ids)).sum() + (~tgt.isin(node_ids)).sum()),
            consecutive=consecutive,
            multi_parent=int((indeg > 1).sum()),
            divisions=int((outdeg >= 2).sum()),
            max_children=int(outdeg.max()),
            tracks=len(comps),
            track_mean=round(float(np.mean(list(comps.values()))), 1),
            track_max=max(comps.values()),
        )
    )

print(pd.DataFrame(rows).to_string(index=False))

nodes = df[df.row_type == "node"]
edges = df[df.row_type == "edge"]
print("node sentinel bad", ((nodes[["source_id", "target_id"]] != -1).any(axis=1)).sum())
print("edge sentinel bad", ((edges[["node_id", "t", "z", "y", "x"]] != -1).any(axis=1)).sum())
print("dupe node ids per dataset", nodes.duplicated(["dataset", "node_id"]).sum())
print("dupe edges per dataset", edges.duplicated(["dataset", "source_id", "target_id"]).sum())
