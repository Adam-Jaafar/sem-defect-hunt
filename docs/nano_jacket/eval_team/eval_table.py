"""Print measure_eval.json as a compact table and a per-method tally."""
import json
from collections import Counter, defaultdict
from pathlib import Path

R = json.loads((Path.home() / "nano_jacket/gpu_test/eval_team/measure_eval.json").read_text())
for task, rows in R.items():
    print("==", task)
    keys = [k for k in rows[0]["values_um"] if k != "adam_kind"]
    tally = defaultdict(Counter)
    for x in rows:
        cells = []
        for k in keys:
            v = x["values_um"].get(k)
            j = x["verdict"].get(k, "-")
            tally[k][j] += 1
            cells.append(f"{k.replace('olivia_', 'o_')}={v}:{j[0] if j and j != '-' else '-'}")
        print(x["run"][:15], x["sample"], "ok " if x["correct"] else "BAD", x["truth_um"])
        print("    " + " ".join(cells))
        if x["errors"]:
            print("    ERR", {k: v[-90:] for k, v in x["errors"].items()})
    print("  tally (R right, W wrong, ? undecided, n no value):")
    for k in keys:
        t = tally[k]
        print(f"    {k:22s} R {t['RIGHT']}  W {t['WRONG']}  ? {t['?']}  n {t['no value']}")
