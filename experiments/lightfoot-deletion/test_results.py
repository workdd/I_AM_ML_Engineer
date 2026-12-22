"""The numbers quoted in the note and README must match results/."""
import glob, json
from pathlib import Path
from statistics import mean, median

RES = Path(__file__).resolve().parent / "results"
load = lambda n: json.loads((RES / n).read_text())
A = [r for r in (json.loads(Path(f).read_text()) for f in glob.glob(str(RES / "a_*.json"))) if "set" in r]


def test_same_extractions_16_of_16():
    assert len(A) == 16 and all(r["store_identical"] and r["fingerprint_equal"] for r in A)
    assert sum(t["fresh"] for r in A for t in r["tables"].values()) == 57522
    assert sum(t["only_fresh"] + t["only_after_delete"] for r in A for t in r["tables"].values()) == 0
    assert sum(r["delete"]["model_calls"] for r in A) == 0 and round(median(r["delete"]["seconds"] for r in A), 2) == 0.03
    assert round(median(r["fresh_90_s"] for r in A), 1) == 8.4
    assert sum(r["retrieval"]["top10_same_order"] for r in A) == 480
    assert sum(r["touched"]["of_which_shared_with_survivors"] for r in A) == 173
    assert sum(r["touched"]["multi_name_groups_changed"] for r in A) == 50
    assert all(r["deleted_docs_in_cache_after"] == 10 for r in A)
    assert max(v["over_1e-5"] for r in A for v in r["vectors"].values()) == 0


def test_controls():
    c = load("a_controls.json")
    assert not c["negative_one_doc_left"]["store_identical"]
    assert c["same_order_twice"]["store_identical"] and c["shuffled_batch16"]["store_identical"]
    assert c["shuffled_batch16"]["topics_kmeans"]["same"] == 0
    assert all(v["equal"] for v in load("a_cross_process.json").values())


def test_new_extractions():
    m = lambda r, k: round(100 * mean(s["content"][k]["jaccard"] for s in r["sets"]), 1)
    ab, cd = load("b_A_B.json"), load("b_C_D.json")
    assert (ab["passages_with_identical_extraction"], cd["passages_with_identical_extraction"]) == (0, 97)
    assert (len(ab["sets"]), m(ab, "entity_names"), m(cd, "entity_names"), m(ab, "facts"), m(cd, "facts")) == (7, 26.0, 97.9, 0.4, 96.8)
    top5 = lambda r: round(100 * mean(s["retrieval"]["top5_mean_overlap"] for s in r["sets"]), 1)
    assert (top5(ab), top5(cd)) == (68.6, 97.7)
    rec = lambda r: tuple(round(mean(s[k] for s in r["sets"]), 3) for k in ("recall5_after_delete", "recall5_fresh"))
    assert rec(ab) == (.852, .871) and rec(cd) == (.878, .864)


def test_shared_fact_vector_keeps_deleted_quote():
    p = load("probe_shared_fact.json")["delete_first"]
    assert p["fingerprint_equal"] and p["store_identical"]
    assert round(p["cosine_to_text_of_first"]["after_delete"], 3) == 1 and round(p["cosine_to_text_of_first"]["fresh"], 3) == .897
    assert round(p["question_score"]["after_delete"], 3) == .605 and round(p["question_score"]["fresh"], 3) == .392


def test_lightrag():
    names = ["random_1", "shared_entity_1", "random_2", "shared_entity_2"]
    d, c = [load(f"lightrag_{n}.json") for n in names], [load(f"lightrag_control_{n}.json") for n in names]
    w = load("lightrag_why.json")
    assert sum(r["first"]["model_calls"] + r["fresh_90"]["model_calls"] for r in d + c) == 0
    assert all(r["first"]["status"] == ["success"] * 10 for r in d)
    assert (min(r["first"]["seconds"] for r in d), max(r["first"]["seconds"] for r in d)) == (1.3, 2.7)
    changed = lambda r, k: sum(v for f, v in r[k].items() if f.endswith("_differs") or f.startswith("only_"))
    assert [changed(r, k) for r in c for k in ("entities", "relations")] == [0] * 8 and all(changed(r, "relations") == 0 for r in d)
    assert all(r["entities"][f] == 0 for r in d for f in ("only_after_delete", "only_fresh", "source_differs"))
    assert (sum(v["entities"] for v in w.values()), sum(v["differ"] for v in w.values()), sum(v["keep_text_only_in_deleted_docs"] for v in w.values())) == (1415, 15, 2)
    assert sum(r["relations"]["fresh"] for r in d) == 491
    assert sum(r["retrieval"]["top5_same_set"] for r in d) == 120 and sum(r["questions_returning_a_deleted_doc"] for r in d) == 0
    i = load("lightrag_index.json")
    assert (i["model_calls"], round(i["seconds"]), i["summary_calls"]) == (202, 1961, 0)
