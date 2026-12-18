"""Loai trung va hop nhat cac bo ba du doan thanh Knowledge Graph."""
import collections
import sys
import csv
import json

from common import parse_output, parse_triple

count, total, names = collections.Counter(), 0, {}
for line in open(sys.argv[1] + "/test_predictions.jsonl", encoding="utf-8"):
    for t in parse_output(json.loads(line)["pred"])[0]:
        key = tuple(x.lower() for x in t)
        names.setdefault(key, t)
        count[key] += 1
        total += 1

with open(sys.argv[1] + "_kg_edges.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["subject", "predicate", "object", "support"])
    for key, n in count.most_common():
        w.writerow([*names[key], n])

nodes = {k[0] for k in count} | {k[2] for k in count}
print("predicted triples:", total, "| unique edges:", len(count),
      "| nodes:", len(nodes), "| predicates:", len({k[1] for k in count}))

# So sanh voi do thi chuan
gold = set()
for line in open(sys.argv[1] + "/test_predictions.jsonl", encoding="utf-8"):
    for s in json.loads(line)["gold"]:
        t = parse_triple(s)
        if t:
            gold.add(tuple(x.lower() for x in t))
hit = len(gold & set(count))
print("gold edges:", len(gold), "| correct:", hit,
      "| P:", round(hit / len(count), 3), "| R:", round(hit / len(gold), 3))
