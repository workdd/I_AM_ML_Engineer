"""Question (b): delete from the index of run X, compare with a fresh index of the survivors built from a second,
independent extraction run Y. usage: reextract.py X Y"""
import sys
from lf import *

rx, ry = sys.argv[1:3]
docs, qs, _ = load_subset()
sets = json.loads((RESULTS / "sets.json").read_text())["sets"]
out = []
for name in [s for s in sets if s.startswith("random_")][:5] + ["shared_entity_1", "shared_entity_2"]:
    gone = set(sets[name])
    x, y = build(rx, docs, f"b{rx}{ry}_{name}_x"), build(ry, [d for d in docs if d["doc_id"] not in gone], f"b{rx}{ry}_{name}_y")
    d = delete(x, sorted(gone))
    a, b = rank(x, qs), rank(y, qs)
    recall = lambda r: round(float(np.mean([len(set(r[q["id"]][:5]) & set(g)) / len(g) for q in qs for g in [[p for p in q["gold"] if p not in gone]] if g])), 4)
    out.append({"set": name, "delete": d, "content": overlap(content(x), content(y)), "retrieval": retrieval_diff(a, b, qs),
                "recall5_after_delete": recall(a), "recall5_fresh": recall(b)})
    print(rx, ry, name, {k: v["jaccard"] for k, v in out[-1]["content"].items()}, out[-1]["retrieval"], flush=True)
same = 0
for c in (WORK / "cache" / rx / "extract").rglob("*.json"):
    o = WORK / "cache" / ry / c.relative_to(WORK / "cache" / rx)
    same += o.exists() and o.read_bytes() == c.read_bytes()
dump(f"b_{rx}_{ry}.json", {"runs": [rx, ry], "passages_with_identical_extraction": same, "passages": len(docs), "sets": out})
print("identical extractions", same)
