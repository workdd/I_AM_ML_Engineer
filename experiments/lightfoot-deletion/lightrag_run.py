"""LightRAG 1.5.7 on the same passages, model and embedder, deleting through its own adelete_by_doc_id.
usage: lightrag_run.py index | base | delete SET | control SET (two fresh indexes)
index: first index of the 100 passages, for time and model calls. base: the same index rebuilt from its cached
extractions with every reply recorded; deletions start from a copy of it."""
import asyncio, hashlib, pickle, shutil, subprocess, sys, time
import numpy as np
from common import *

os.environ.setdefault("EMBEDDING_TIMEOUT", "600")
os.environ.setdefault("LLM_TIMEOUT", "900")
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc, TruncatedResponse, is_truncated_response
from sentence_transformers import SentenceTransformer

SEP = "<SEP>"
st = SentenceTransformer("BAAI/bge-base-en-v1.5")
calls = []


REPLIES = WORK / "lightrag" / "replies.jsonl"
replies = {r["key"]: r for r in map(json.loads, REPLIES.read_text().splitlines())} if REPLIES.exists() else {}


async def llm(prompt, system_prompt=None, history_messages=None, **kw):
    """LightRAG does not cache a reply cut off at the token limit, so a fresh index would extract those passages again
    and differ for that reason alone. Every reply is therefore kept here and replayed; each request is still counted."""
    kw.pop("hashing_kv", None)
    kw.setdefault("max_tokens", 2048)   # stops a small model from looping; LightRAG itself sets no limit
    key = hashlib.sha256(json.dumps([MODEL, prompt, system_prompt, history_messages or []]).encode()).hexdigest()
    kind = "summary" if "Description List" in prompt or "Description Type" in prompt else "extract"
    if hit := replies.get(key):
        calls.append({"kind": kind, "replayed": True})
        return TruncatedResponse(hit["text"]) if hit["truncated"] else hit["text"]
    out = await openai_complete_if_cache(MODEL, prompt, system_prompt=system_prompt, history_messages=history_messages or [],
                                         base_url="http://127.0.0.1:11434/v1", api_key="local", **kw)
    calls.append({"kind": kind, "replayed": False})
    replies[key] = {"key": key, "text": str(out), "truncated": is_truncated_response(out)}
    with REPLIES.open("a") as f:
        f.write(json.dumps(replies[key]) + "\n")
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
    full, base = WORK / "lightrag" / "full", WORK / "lightrag" / "base"
    if sys.argv[1] in ("index", "base"):
        path = full if sys.argv[1] == "index" else base
        if path is base:
            path.mkdir(parents=True)
            shutil.copy(full / "kv_store_llm_response_cache.json", path)
        rag = await open_rag(path)
        t0 = time.time()
        n = await insert(rag, docs)
        nodes, edges = await snapshot(rag)
        rep = {"model": MODEL, "processed": n, "submitted": len(docs), "seconds": round(time.time() - t0, 1), "model_calls": len(calls),
               "summary_calls": sum(c["kind"] == "summary" for c in calls), "replies_cut_at_token_limit": sum(r["truncated"] for r in replies.values()),
               "entities": len(nodes), "relations": len(edges)}
        await rag.finalize_storages()
        dump(f"lightrag_{sys.argv[1]}.json", rep)
        return print(rep)
    # Each store is opened in its own process: LightRAG shares its storages between instances of one process,
    # so a second instance would see the first one's document status and index nothing.
    if sys.argv[1] in ("_delete", "_fresh"):
        return await worker(sys.argv[1], sys.argv[2], sys.argv[3], base, docs, qs)
    name, control = sys.argv[2], sys.argv[1] == "control"
    gone = json.loads((RESULTS / "sets.json").read_text())["sets"][name]
    first, second = (("_fresh", f"{name}_c1"), ("_fresh", f"{name}_c2")) if control else (("_delete", f"{name}_x"), ("_fresh", f"{name}_y"))
    out = []
    for role, d in (first, second):
        subprocess.run([sys.executable, __file__, role, name, d], check=True)
        out.append(pickle.loads((WORK / "lightrag" / f"{d}.pkl").read_bytes()))
    a, b = out
    assert b["processed"] == len(docs) - len(gone) and b["entities"] and b["relations"], "the fresh index is incomplete"
    rx, ry = a["rank"], b["rank"]
    step = lambda r: {k: r[k] for k in ("processed", "seconds", "model_calls", "summary_calls", "not_replayed", "status") if k in r}
    rep = {"set": name, "first_store": "fresh index" if control else "after deletion", "first": step(a), "fresh_90": step(b),
           "entities": diff(a["entities"], b["entities"]), "relations": diff(a["relations"], b["relations"]),
           "retrieval": {"questions": len(qs), "answered_first": sum(bool(v) for v in rx.values()), "answered_fresh": sum(bool(v) for v in ry.values()),
                         "top10_same_order": sum(rx[q["id"]] == ry[q["id"]] for q in qs),
                         "top5_same_set": sum(set(rx[q["id"]][:5]) == set(ry[q["id"]][:5]) for q in qs)},
           "questions_returning_a_deleted_doc": sum(bool(set(v) & set(gone)) for v in rx.values())}
    dump(f"lightrag_control_{name}.json" if control else f"lightrag_{name}.json", rep)
    print(json.dumps(rep, ensure_ascii=False))


async def worker(role, name, d, base, docs, qs):
    gone = json.loads((RESULTS / "sets.json").read_text())["sets"][name]
    path = WORK / "lightrag" / d
    shutil.rmtree(path, ignore_errors=True)
    if role == "_delete":
        shutil.copytree(base, path)
    else:
        path.mkdir(parents=True)
        shutil.copy(base / "kv_store_llm_response_cache.json", path)   # a fresh index reuses the same cached extractions
    rag = await open_rag(path)
    t0, r = time.time(), {}
    if role == "_delete":
        r["status"] = [(await rag.adelete_by_doc_id(x)).status for x in gone]
    else:
        r["processed"] = await insert(rag, [x for x in docs if x["doc_id"] not in gone])
    r.update(seconds=round(time.time() - t0, 1), model_calls=len(calls), summary_calls=sum(c["kind"] == "summary" for c in calls),
             not_replayed=sum(not c["replayed"] for c in calls))
    r["entities"], r["relations"] = await snapshot(rag)
    r["rank"] = await rank(rag, qs)
    await rag.finalize_storages()
    (WORK / "lightrag" / f"{d}.pkl").write_bytes(pickle.dumps(r))


asyncio.run(main())
