"""Which entities differ after LightRAG's deletion, and where does the extra text come from?
Reads the stores lightrag_run.py saved. usage: lightrag_why.py SET [SET ...]"""
import pickle, sys
from common import *

D = WORK / "lightrag"
sets = json.loads((RESULTS / "sets.json").read_text())["sets"]
replies = list(json.loads((D / "base" / "kv_store_llm_response_cache.json").read_text()).values())
out = {}
for s in sys.argv[1:]:
    x, y = (pickle.loads((D / f"{s}_{k}.pkl").read_bytes())["entities"] for k in "xy")
    from_doc = lambda r: r["chunk_id"].split("-chunk-")[0]
    gone = "\n".join(r["return"] for r in replies if from_doc(r) in sets[s])
    kept = "\n".join(r["return"] for r in replies if from_doc(r) not in sets[s])
    rows = []
    for k in sorted(x.keys() & y.keys()):
        a, b = x[k], y[k]
        if a["type"] != b["type"] or a["desc"] != b["desc"]:
            extra = sorted(set(a["desc_set"]) - set(b["desc_set"]))
            rows.append({"entity": k, "type": [a["type"], b["type"]], "extra_descriptions": len(extra), "missing_descriptions": len(set(b["desc_set"]) - set(a["desc_set"])),
                         "extra_only_in_deleted_docs": [e for e in extra if e in gone and e not in kept]})
    out[s] = {"entities": len(y), "differ": len(rows), "keep_text_only_in_deleted_docs": sum(bool(r["extra_only_in_deleted_docs"]) for r in rows), "rows": rows}
    print(s, {k: v for k, v in out[s].items() if k != "rows"})
dump("lightrag_why.json", out)
