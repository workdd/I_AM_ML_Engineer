"""LightRAG 1.5.7 on the same passages, model and embedder, deleting through its own adelete_by_doc_id.
usage: lightrag_run.py index | lightrag_run.py delete SET | lightrag_run.py control SET (two fresh indexes)"""
import asyncio, shutil, sys, time
import numpy as np
from common import *

os.environ.setdefault("EMBEDDING_TIMEOUT", "600")
os.environ.setdefault("LLM_TIMEOUT", "900")
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer

SEP = "<SEP>"
st = SentenceTransformer("BAAI/bge-base-en-v1.5")
calls = []


async def llm(prompt, system_prompt=None, history_messages=None, **kw):
    kw.pop("hashing_kv", None)
    kw.setdefault("max_tokens", 2048)   # stops a small model from looping; LightRAG itself sets no limit
    t0 = time.time()
    out = await openai_complete_if_cache(MODEL, prompt, system_prompt=system_prompt, history_messages=history_messages or [],
                                         base_url="http://127.0.0.1:11434/v1", api_key="local", **kw)
    calls.append({"s": round(time.time() - t0, 2), "kind": "summary" if "Description List" in prompt or "Description Type" in prompt else "extract", "out_chars": len(out)})
    return out


async def embed(texts, **_):
    return np.asarray(st.encode(list(texts), normalize_embeddings=True, batch_size=32))


async def open_rag(path):
    rag = LightRAG(working_dir=str(path), llm_model_func=llm, llm_model_name=MODEL, llm_model_max_async=2, max_parallel_insert=2,
                   embedding_func=EmbeddingFunc(embedding_dim=768, max_token_size=512, func=embed),
                   chunk_token_size=8192, chunk_overlap_token_size=0)   # one passage is one chunk, as in the official worker
    await rag.initialize_storages()
    return rag


async def insert(rag, docs):
    ids = [d["doc_id"] for d in docs]
    await rag.ainsert([d["text"] for d in docs], ids=ids, file_paths=ids)
    st_ = await rag.doc_status.get_by_ids(ids)
    n = sum("processed" in str(s["status"] if isinstance(s, dict) else s.status).lower() for s in st_ if s)
    return n


async def snapshot(rag):
    g = rag.chunk_entity_relation_graph
    f = lambda v: tuple(sorted((v or "").split(SEP)))
    nodes = {n.get("entity_id") or n["id"]: n for n in await g.get_all_nodes()}
    edges = {tuple(sorted((e["source"], e["target"]))): e for e in await g.get_all_edges()}
    return ({k: {"source": f(n.get("source_id")), "type": n.get("entity_type"), "desc": n.get("description"), "desc_set": f(n.get("description"))} for k, n in nodes.items()},
            {k: {"source": f(e.get("source_id")), "weight": float(e.get("weight", 0)), "keywords": tuple(sorted((e.get("keywords") or "").split(","))),
                 "desc": e.get("description"), "desc_set": f(e.get("description"))} for k, e in edges.items()})


def diff(a, b):
    both = a.keys() & b.keys()
    return {"after_delete": len(a), "fresh": len(b), "only_after_delete": len(a.keys() - b.keys()), "only_fresh": len(b.keys() - a.keys()),
            **{f"{f}_differs": sum(a[k][f] != b[k][f] for k in both) for f in next(iter(b.values()))}}


async def rank(rag, qs):
    out = {}
    for q in qs:   # the question itself is given as keywords, so retrieval makes no model call and is repeatable
        r = await rag.aquery_data(q["text"], param=QueryParam(mode="mix", chunk_top_k=10, enable_rerank=False, hl_keywords=[q["text"]], ll_keywords=[q["text"]]))
        out[q["id"]] = list(dict.fromkeys(c["file_path"] for c in (r.get("data") or {}).get("chunks", [])))
    return out


async def main():
    docs, qs, _ = load_subset()
    full = WORK / "lightrag" / "full"
    if sys.argv[1] == "index":
        rag = await open_rag(full)
        t0 = time.time()
        n = await insert(rag, docs)
        nodes, edges = await snapshot(rag)
        rep = {"model": MODEL, "processed": n, "submitted": len(docs), "seconds": round(time.time() - t0, 1), "model_calls": len(calls),
               "summary_calls": sum(c["kind"] == "summary" for c in calls), "entities": len(nodes), "relations": len(edges)}
        await rag.finalize_storages()
        dump("lightrag_index.json", rep)
        return print(rep)
    name = sys.argv[2]
    gone = json.loads((RESULTS / "sets.json").read_text())["sets"][name]
    a, b = WORK / "lightrag" / f"{name}_x", WORK / "lightrag" / f"{name}_y"
    control = sys.argv[1] == "control"
    if control:
        a, b = WORK / "lightrag" / f"{name}_c1", WORK / "lightrag" / f"{name}_c2"
    for p in (a, b):
        shutil.rmtree(p, ignore_errors=True)
    if not control:
        shutil.copytree(full, a)
    for p in (a, b) if control else (b,):
        p.mkdir(parents=True)
        shutil.copy(full / "kv_store_llm_response_cache.json", p)   # a fresh index reuses the same cached extractions
    rag = await open_rag(a)
    t0, res = time.time(), []
    if control:
        res.append(await insert(rag, [d for d in docs if d["doc_id"] not in gone]))
    for d in () if control else gone:
        res.append((await rag.adelete_by_doc_id(d)).status)
    dt, dc = time.time() - t0, list(calls)
    x, rx = await snapshot(rag), await rank(rag, qs)
    await rag.finalize_storages()
    calls.clear()
    rag = await open_rag(b)
    t0 = time.time()
    n = await insert(rag, [d for d in docs if d["doc_id"] not in gone])
    ft, fc = time.time() - t0, list(calls)
    y, ry = await snapshot(rag), await rank(rag, qs)
    await rag.finalize_storages()
    k = len(qs)
    rep = {"set": name, "first_store": "fresh index" if control else "after deletion", "delete": {"seconds": round(dt, 1), "model_calls": len(dc), "kinds": [c["kind"] for c in dc], "status": res},
           "fresh_90": {"processed": n, "seconds": round(ft, 1), "model_calls": len(fc), "kinds": [c["kind"] for c in fc]},
           "entities": diff(x[0], y[0]), "relations": diff(x[1], y[1]),
           "retrieval": {"questions": k, "top10_same_order": sum(rx[q["id"]] == ry[q["id"]] for q in qs),
                         "top5_same_set": sum(set(rx[q["id"]][:5]) == set(ry[q["id"]][:5]) for q in qs)},
           "deleted_doc_retrieved": sum(bool(set(v) & set(gone)) for v in rx.values())}
    dump(f"lightrag_control_{name}.json" if control else f"lightrag_{name}.json", rep)
    print(json.dumps(rep, ensure_ascii=False))


asyncio.run(main())
