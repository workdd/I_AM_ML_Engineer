"""Build, delete and compare Lightfoot stores through the official public API."""
import shutil, time
import numpy as np
from common import *
from lightfoot import Lightfoot
from lightfoot.store import SQLiteStore
from lightfoot.embed import Embedder

TABLES = ["documents", "chunks", "entities", "aliases", "mentions", "facts", "fact_sources", "synonyms", "forms", "form_links"]
VECTORS = ["chunks", "entities", "aliases", "facts"]
_model = None


class CachedReranker:
    def __init__(self):
        self.s = json.loads((WORK / "rerank.json").read_text())

    def score(self, q, texts):
        return [self.s[q][t] for t in texts]


def build(run, docs, tag, order_seed=None, batch=64):
    """Index docs into a new store using run's extraction cache. Every build starts with empty embedding caches."""
    global _model
    emb = Embedder()
    if _model is None:
        _model = emb.model
    emb._model = _model
    path = WORK / "stores" / tag
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    docs = list(docs)
    if order_seed is not None:
        random.Random(order_seed).shuffle(docs)
    llm = make_llm()
    lf = Lightfoot(SQLiteStore(str(path / "lf.db")), make_config(run, index_batch_size=batch), embedder=emb,
                   reranker=CachedReranker(), llm=llm)
    t0 = time.time()
    lf.index_documents(docs)
    lf.index_s, lf.llm_ = time.time() - t0, llm
    return lf


def delete(lf, ids):
    n, t0 = lf.llm_.n_calls, time.time()
    lf.delete_documents(ids)
    return {"seconds": round(time.time() - t0, 3), "model_calls": lf.llm_.n_calls - n}


def rows(lf, t):
    return {json.dumps({k: v for k, v in r.items() if k != "created_at"}, sort_keys=True, ensure_ascii=False) for r in lf.store.select(t)}


def groups(lf):
    return {frozenset(m) for m in lf.form_index.members.values() if m}


def topics(lf):
    return {frozenset(t.entity_ids) for t in lf.topics.topics()}


def graph(lf):
    a = lf.graph.adj
    return set(a), {(u, v): w for u in a for v, w in a[u].items() if u < v}


def rank(lf, qs):
    doc = {c["chunk_id"]: c["doc_id"] for c in lf.store.select("chunks")}
    return {q["id"]: [doc[c] for c in lf.retrieve(q["text"]).ranked_chunk_ids[:10]] for q in qs}


def retrieval_diff(a, b, qs):
    n = len(qs)
    if not n:
        return {"questions": 0}
    return {"questions": n, "top10_same_order": sum(a[q["id"]] == b[q["id"]] for q in qs),
            "top5_same_set": sum(set(a[q["id"]][:5]) == set(b[q["id"]][:5]) for q in qs),
            "top1_same": sum(a[q["id"]][:1] == b[q["id"]][:1] for q in qs),
            "top5_mean_overlap": round(sum(len(set(a[q["id"]][:5]) & set(b[q["id"]][:5])) / 5 for q in qs) / n, 4)}


def compare(x, y, qs):
    """x: after deletion, y: fresh index. Counts of rows present on one side only, never just pass or fail."""
    out = {"fingerprint_equal": x.graph_fingerprint() == y.graph_fingerprint(), "tables": {}, "vectors": {}}
    for t in TABLES:
        a, b = rows(x, t), rows(y, t)
        out["tables"][t] = {"after_delete": len(a), "fresh": len(b), "only_after_delete": len(a - b), "only_fresh": len(b - a)}
    for t in VECTORS:
        ka, ma = x.store.all_vectors(t)
        kb, mb = y.store.all_vectors(t)
        ia, ib = {k: i for i, k in enumerate(ka)}, {k: i for i, k in enumerate(kb)}
        common = sorted(ia.keys() & ib.keys())
        d = np.abs(ma[[ia[k] for k in common]] - mb[[ib[k] for k in common]]).max(axis=1)
        big = [k for k, v in zip(common, d) if v > 1e-5]
        out["vectors"][t] = {"common": len(common), "one_side_only": len(ia.keys() ^ ib.keys()), "bit_equal": int((d == 0).sum()),
                             "max_abs_diff": float(d.max()), "over_1e-5": len(big),
                             "min_cosine_over": min((float(ma[ia[k]] @ mb[ib[k]]) for k in big), default=None)}
        if t == "facts":
            out["stale_fact_ids"] = [k[0] for k in big]
    (na, ea), (nb, eb) = graph(x), graph(y)
    out["graph"] = {"nodes": len(nb), "edges": len(eb), "node_diff": len(na ^ nb), "edge_diff": len(ea.keys() ^ eb.keys()),
                    "weight_diff": sum(ea[k] != eb[k] for k in ea.keys() & eb.keys()),
                    "max_weight_diff": max((abs(ea[k] - eb[k]) for k in ea.keys() & eb.keys()), default=0)}
    out["entity_groups"] = {"fresh": len(groups(y)), "diff": len(groups(x) ^ groups(y))}
    out["topics_kmeans"] = {"fresh": len(topics(y)), "same": len(topics(x) & topics(y))}
    out["retrieval"] = retrieval_diff(rank(x, qs), rank(y, qs), qs)
    out["store_identical"] = bool(out["fingerprint_equal"] and all(v["only_after_delete"] == v["only_fresh"] == 0 for v in out["tables"].values())
                                  and not (out["graph"]["node_diff"] or out["graph"]["edge_diff"] or out["graph"]["weight_diff"] or out["entity_groups"]["diff"]))
    return out


def content(lf):
    """Name-level view, for comparing stores built from different extractions (ids may differ)."""
    names = {e["entity_id"]: e["canonical_name"] for e in lf.store.select("entities")}
    doc = {c["chunk_id"]: c["doc_id"] for c in lf.store.select("chunks")}
    return {"entities": {(e["canonical_name"], e["type"]) for e in lf.store.select("entities")},
            "entity_names": set(names.values()),
            "facts": {(names[f["subject_entity_id"]], f["predicate"], names[f["object_entity_id"]]) for f in lf.store.select("facts")},
            "fact_pairs": {frozenset((names[f["subject_entity_id"]], names[f["object_entity_id"]])) for f in lf.store.select("facts")},
            "provenance": {(doc[m["chunk_id"]], names[m["entity_id"]]) for m in lf.store.select("mentions")},
            "synonym_edges": {frozenset((names[s["entity_a"]], names[s["entity_b"]])) for s in lf.store.select("synonyms")},
            "merged_groups": {g for g in groups(lf) if len(g) > 1}}


def overlap(a, b):
    return {k: {"after_delete": len(a[k]), "fresh": len(b[k]), "both": len(a[k] & b[k]),
                "jaccard": round(len(a[k] & b[k]) / max(1, len(a[k] | b[k])), 4)} for k in a}
