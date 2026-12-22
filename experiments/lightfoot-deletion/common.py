"""Shared pieces: subset selection, local model client, store comparison.

The official repo is cloned, not copied: set LIGHTFOOT_REPO to a checkout of
https://github.com/udayallu-ml/Lightfoot-GraphRAG (MIT) at commit fbba969."""
import json, os, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REPO = Path(os.environ["LIGHTFOOT_REPO"]).resolve()
WORK = Path(os.environ.get("LIGHTFOOT_WORK", REPO.parent / "work")).resolve()
sys.path.insert(0, str(REPO))

MODEL = os.environ.get("EXP_MODEL", "llama3.2:3b")
N_PASSAGES, N_QUESTIONS, N_DELETE, SUBSET_SEED = 100, 30, 10, 7


def load_subset():
    """Gold passages of the first 30 questions of musique_1000, topped up to 100 with passages that share a
    title with them (seeded), so that entities are shared between passages."""
    import pandas as pd
    d = REPO / "data" / "musique_1000"
    corpus = pd.read_parquet(d / "corpus.parquet")
    qs = pd.read_parquet(d / "questions.parquet").head(N_QUESTIONS)
    gold = list(dict.fromkeys(g for gs in qs.gold_passage_ids for g in gs))[:N_PASSAGES]
    titles = set(corpus[corpus.id.isin(gold)].title)
    pool = sorted(corpus[corpus.title.isin(titles) & ~corpus.id.isin(gold)].id)
    rng = random.Random(SUBSET_SEED)
    ids = gold + rng.sample(pool, N_PASSAGES - len(gold))
    rng.shuffle(ids)
    rows = corpus.set_index("id").loc[ids]
    docs = [{"doc_id": i, "text": f"{r.title}\n{r.text}"} for i, r in rows.iterrows()]   # as the official adapter
    questions = [{"id": r.id, "text": r.text, "gold": list(r.gold_passage_ids)} for r in qs.itertuples()]
    return docs, questions, len(gold)


def make_llm(temperature=None):
    """The official OpenAI-compatible client pointed at a local Ollama. temperature=None sends none, as the
    official code does (Ollama then uses 1.0 on this endpoint)."""
    from lightfoot.llm import OpenAICompatClient

    class Local(OpenAICompatClient):
        n_calls = 0

        def _request_kwargs(self, model, kind=None):
            return {} if temperature is None else {"temperature": temperature}

        def complete(self, *a, **k):
            self.n_calls += 1
            return super().complete(*a, **k)
    return Local(base_url="http://127.0.0.1:11434/v1", api_key="local")


def make_config(run, **kw):
    from lightfoot.config import LightfootConfig
    return LightfootConfig(extract_model=MODEL, answer_model=MODEL, cache_dir=str(WORK / "cache" / run), mock=False,
                           extract_concurrency=2, enable_decomposition=False, hybrid_backend="none", query_trace=False, **kw)


def dump(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
