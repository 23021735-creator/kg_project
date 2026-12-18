"""Phan tich seen/unseen va ve bieu do loss. Chay trong thu muc goc cua goi."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import _key, _prf, parse_output, parse_triple

load = lambda f: [json.loads(line) for line in open(f, encoding="utf-8")]
val = load("predictions/validation_predictions.jsonl")
test = load("predictions/test_predictions.jsonl")
gold = lambda r: _key(t for t in map(parse_triple, r["gold"]) if t)

# Test khong luu category trong file du doan, nen lay tu file metric
m_val = json.load(open("logs/validation_metrics.json"))
m_test = json.load(open("logs/test_metrics.json"))
unseen_cat = sorted(k for k in m_test if k.startswith("category=") and k not in m_val)
print("Domain chi co o test:", unseen_cat, sum(m_test[k]["n"] for k in unseen_cat))

val_rel = {t[1] for r in val for t in gold(r)}
stats = {"seen": [0, 0], "unseen": [0, 0]}
for r in test:
    pred = _key(parse_output(r["pred"])[0])
    for t in gold(r):
        s = stats["seen" if t[1] in val_rel else "unseen"]
        s[0] += t in pred
        s[1] += 1
for k, (hit, n) in stats.items():
    print(f"Recall, quan he {k} (so voi validation): {hit}/{n} = {hit / n:.3f}")

hist = json.load(open("logs/train_log.json"))["history"]
for key, label in (("loss", "train"), ("eval_loss", "validation")):
    pts = [(h["step"], float(h[key])) for h in hist if key in h]
    plt.plot(*zip(*pts), label=label)
plt.yscale("log"); plt.xlabel("step"); plt.ylabel("loss"); plt.legend()
plt.tight_layout(); plt.savefig("loss_curve.png", dpi=200)
