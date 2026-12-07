"""合并分片结果（main/point、block、dim、p7）为完整 results/main.csv。"""
import csv
import os

RESULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "results")
FILES = ["main.csv", "block.csv", "dim.csv", "p7.csv"]
FIELDS = ["system", "dim", "mech", "rate", "obs_ratio", "method", "label",
          "RMSE", "NRMSE", "Corr", "M_RMSE", "M_NRMSE", "M_Corr",
          "train_time", "predict_time", "n_params", "self_mask"]

seen = set()
rows = []
for fn in FILES:
    p = os.path.join(RESULT_DIR, fn)
    if not os.path.exists(p):
        print("skip", fn)
        continue
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = (r["mech"], r["rate"], r["method"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
print(f"merged {len(rows)} rows")

out = os.path.join(RESULT_DIR, "main_full.csv")
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
print("written", out)
