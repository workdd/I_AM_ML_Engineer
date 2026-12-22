"""Hand-made case, not benchmark data: two documents state the same fact with different evidence quotes.
Delete the one indexed first and compare with a fresh index of the other. The extractions are written straight
into the official extraction cache, so no model is called."""
import shutil
from lf import *
from lightfoot.chunking import chunk_document
from lightfoot.extract import Extractor, Extraction

DOCS = [{"doc_id": "first", "text": "Personnel memo. Mina Park joined Hanbit Labs after a confidential settlement with her former employer."},
        {"doc_id": "second", "text": "Company newsletter. Mina Park joined Hanbit Labs in March as head of research."}]
EVIDENCE = {"first": "joined Hanbit Labs after a confidential settlement", "second": "joined Hanbit Labs in March as head of research"}
QUESTION = "Who signed a confidential settlement with a former employer?"
shutil.rmtree(WORK / "cache" / "probe", ignore_errors=True)
ex = Extractor(make_config("probe"), llm=make_llm())
for d in DOCS:
    for c in chunk_document(d["doc_id"], d["text"]):
        ex._cache_put(c, Extraction.from_dict({"entities": [{"name": "Mina Park", "type": "PERSON"}, {"name": "Hanbit Labs", "type": "ORGANIZATION"}],
                                               "facts": [["Mina Park", "joined", "Hanbit Labs", EVIDENCE[d["doc_id"]]]]}))
out = {}
for gone in ("first", "second"):
    x, y = build("probe", DOCS, "probe_x"), build("probe", [d for d in DOCS if d["doc_id"] != gone], "probe_y")
    calls = delete(x, [gone])
    r = compare(x, y, [])
    vec = lambda s: x.embedder.encode([s])[0]
    k, m = x.store.all_vectors("facts")
    _, f = y.store.all_vectors("facts")
    text = {n: f"Mina Park joined Hanbit Labs: {e}" for n, e in EVIDENCE.items()}
    out[f"delete_{gone}"] = {"store_identical": r["store_identical"], "fingerprint_equal": r["fingerprint_equal"], "delete": calls, "tables": r["tables"],
                             "fact_vector": r["vectors"]["facts"],
                             "cosine_to_text_of_first": {"after_delete": float(m[0] @ vec(text["first"])), "fresh": float(f[0] @ vec(text["first"]))},
                             "cosine_to_text_of_second": {"after_delete": float(m[0] @ vec(text["second"])), "fresh": float(f[0] @ vec(text["second"]))},
                             "question_score": {"question": QUESTION, "after_delete": float(m[0] @ vec(QUESTION)), "fresh": float(f[0] @ vec(QUESTION))},
                             "evidence_after_delete": [s["evidence_span"] for s in x.store.select("fact_sources")]}
dump("probe_shared_fact.json", out)
print(json.dumps(out, indent=1))
