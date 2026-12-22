"""One extraction call per passage into its own cache. usage: extract.py RUN [TEMPERATURE] [LIMIT]"""
import sys, time
from common import *
from lightfoot.chunking import chunk_document
from lightfoot.extract import Extractor

run = sys.argv[1]
temp = None if len(sys.argv) < 3 or sys.argv[2] == "default" else float(sys.argv[2])
docs, _, _ = load_subset()
limit = int(sys.argv[3]) if len(sys.argv) > 3 else len(docs)
chunks = [c for d in docs[:limit] for c in chunk_document(d["doc_id"], d["text"])]
llm, calls = make_llm(temp), []
ex = Extractor(make_config(run), calls.append, llm=llm)
t0 = time.time()
out = ex.extract_many(chunks)
real = [c for c in calls if c.real]
rep = {"run": run, "temperature": "unset (Ollama default)" if temp is None else temp, "model": MODEL, "chunks": len(chunks),
       "model_calls": llm.n_calls, "cached": sum(1 for c in calls if c.cached), "seconds": round(time.time() - t0, 1),
       "input_tokens": sum(c.input_tokens for c in real), "output_tokens": sum(c.output_tokens for c in real),
       "parse_errors": sum(e.parse_error for e in out), "truncated": sum(e.truncated for e in out),
       "empty": sum(not e.entities for e in out),
       "entities_per_chunk": sum(len(e.entities) for e in out) / len(out), "facts_per_chunk": sum(len(e.facts) for e in out) / len(out)}
print(rep)
if limit == len(docs):
    dump(f"extract_{run}.json", rep)
else:
    print(out[0].to_dict())
