"""Choose the deletion sets (10 of 100 documents each) from the full index of run A."""
import sys
from collections import defaultdict
from lf import *

run = sys.argv[1] if len(sys.argv) > 1 else "A"
docs, qs, n_gold = load_subset()
lf = build(run, docs, "sets")
doc = {c["chunk_id"]: c["doc_id"] for c in lf.store.select("chunks")}
ids = [d["doc_id"] for d in docs]
shared, bridge = defaultdict(int), defaultdict(int)
ents = lf.store.select("entities")
for e in ents:
    ds = {doc[c] for c in e["prov"]}
    for d in ds if len(ds) > 1 else ():
        shared[d] += 1
members = {e: m for e, m in lf.form_index.members.items() if len(m) > 1}
for r in lf.store.select("forms"):
    if lf.form_index.owner[r["form"]] in members:
        bridge[doc[r["chunk_id"]]] += 1
multi = [f for f in lf.store.select("facts") if len({doc[c] for c in f["prov"]}) > 1]


def top(score, k):
    return sorted(ids, key=lambda d: (-score[d], d))[:k]


sets = {f"random_{s}": random.Random(s).sample(sorted(ids), N_DELETE) for s in range(1, 11)}
hub = top(shared, 30)
sets.update({f"shared_entity_{s}": random.Random(100 + s).sample(hub, N_DELETE) for s in range(1, 6)})
sets["group_bridge"] = top(bridge, N_DELETE)
info = {"run": run, "passages": len(docs), "gold_passages": n_gold, "questions": len(qs), "subset_seed": SUBSET_SEED, "delete": N_DELETE,
        "counts": lf.counts(), "entities_in_2plus_docs": sum(len({doc[c] for c in e["prov"]}) > 1 for e in ents),
        "groups_with_2plus_names": len(members), "facts_in_2plus_docs": len(multi),
        "sets": sets, "doc_order": ids, "question_ids": [q["id"] for q in qs]}
dump("sets.json", info)
print({k: v for k, v in info.items() if k not in ("sets", "doc_order", "question_ids")})
for m in list(members.values())[:12]: print([x.replace("\x1e", ":") for x in m])
for f in multi[:10]: print(f["sentence"], [doc[c] for c in f["prov"]])
