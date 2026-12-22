"""Question (a): same cached extractions. usage: identity.py SHARD NSHARDS"""
import sys
from lf import *
from lightfoot.chunking import chunk_document

shard, n = int(sys.argv[1]), int(sys.argv[2])
docs, qs, _ = load_subset()
info = json.loads((RESULTS / "sets.json").read_text())
for i, (name, ids) in enumerate(info["sets"].items()):
    if i % n != shard:
        continue
    gone = set(ids)
    x = build("A", docs, f"{name}_x")
    before, gb = {e["entity_id"]: set(e["prov"]) for e in x.store.select("entities")}, groups(x)
    dead_chunks = {c["chunk_id"] for c in x.store.select("chunks") if c["doc_id"] in gone}
    d = delete(x, ids)
    y = build("A", [q for q in docs if q["doc_id"] not in gone], f"{name}_y")
    r = {"set": name, "deleted": ids, "delete": d, "index_100_s": round(x.index_s, 2), "fresh_90_s": round(y.index_s, 2),
         "fresh_model_calls": y.llm_.n_calls,
         "touched": {"entities_with_deleted_source": sum(bool(p & dead_chunks) for p in before.values()),
                     "of_which_shared_with_survivors": sum(bool(p & dead_chunks) and bool(p - dead_chunks) for p in before.values()),
                     "multi_name_groups_changed": sum(len(g) > 1 and g not in groups(x) for g in gb)},
         "deleted_docs_in_cache_after": sum(x.extractor._cache_get(c) is not None for q in docs if q["doc_id"] in gone
                                            for c in chunk_document(q["doc_id"], q["text"])),
         **compare(x, y, qs)}
    facts = {f["fact_id"]: f for f in x.store.select("facts")}
    r["stale_facts"] = [facts[f]["sentence"] for f in r.pop("stale_fact_ids") if f in facts]
    dump(f"a_{name}.json", r)
    print(name, "identical" if r["store_identical"] else "DIFFERENT", d, r["touched"], "stale vec", r["vectors"]["facts"]["over_1e-5"], r["retrieval"], r["topics_kmeans"], flush=True)
