"""As in the paper: fingerprint the store after deletion in one process and a fresh index in another."""
import subprocess, sys
from lf import *

if len(sys.argv) > 1:
    docs, _, _ = load_subset()
    ids = json.loads((RESULTS / "sets.json").read_text())["sets"][sys.argv[2]]
    if sys.argv[1] == "delete":
        lf = build("A", docs, "xp_x")
        delete(lf, ids)
    else:
        lf = build("A", [d for d in docs if d["doc_id"] not in set(ids)], "xp_y")
    print("FP", lf.graph_fingerprint())
else:
    out = {}
    for s in ("random_1", "shared_entity_1", "group_bridge"):
        fp = [next(l.split()[1] for l in subprocess.run([sys.executable, __file__, m, s], capture_output=True, text=True, check=True).stdout.splitlines()
                   if l.startswith("FP")) for m in ("delete", "fresh")]
        out[s] = {"after_delete": fp[0], "fresh_other_process": fp[1], "equal": fp[0] == fp[1]}
    dump("a_cross_process.json", out)
    print(out)
