"""Does the comparison itself work? Negative control: leave one document undeleted, the check must report a difference.
Order control: two fresh indexes of the same 90 documents in different order and batch size."""
from lf import *

docs, qs, _ = load_subset()
ids = json.loads((RESULTS / "sets.json").read_text())["sets"]["random_1"]
keep = [d for d in docs if d["doc_id"] not in set(ids)]
y = build("A", keep, "ctl_y")
x = build("A", docs, "ctl_neg")
delete(x, ids[:-1])
neg = compare(x, y, qs)
again = compare(build("A", keep, "ctl_same"), y, qs)
order = compare(build("A", keep, "ctl_order", 5, 16), y, qs)
dump("a_controls.json", {"negative_one_doc_left": neg, "same_order_twice": again, "shuffled_batch16": order})
for n, r in (("negative", neg), ("same", again), ("order", order)):
    print(n, r["store_identical"], {t: v["only_after_delete"] for t, v in r["tables"].items()}, r["vectors"]["facts"], r["retrieval"], r["topics_kmeans"])
