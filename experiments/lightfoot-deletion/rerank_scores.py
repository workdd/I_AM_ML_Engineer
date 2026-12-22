"""Cross-encoder scores for every (question, passage) pair, once. A score depends only on the pair, so sharing
them between builds keeps reranker batching noise out of the comparison."""
import time
from common import *
from lightfoot.retrieve import Reranker

docs, qs, _ = load_subset()
rr, t0 = Reranker(), time.time()
out = {q["text"]: dict(zip([d["text"] for d in docs], rr.score(q["text"], [d["text"] for d in docs]))) for q in qs}
WORK.mkdir(parents=True, exist_ok=True)
(WORK / "rerank.json").write_text(json.dumps(out))
print("pairs", len(docs) * len(qs), "seconds", round(time.time() - t0, 1))
