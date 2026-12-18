"""Do muc 'bam sat van ban' cua chu the du doan va recall theo quan he seen/unseen.
Chay: python analyze_grounding.py predictions   (hoac predictions_scratch)"""
import json
import re
import sys

from common import _key, parse_output, parse_triple

d = sys.argv[1]
load = lambda f: [json.loads(line) for line in open(f, encoding="utf-8")]
words = lambda s: {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 3}
val, test = load("predictions/validation_predictions.jsonl"), None
vrel = {parse_triple(s)[1].lower() for r in val for s in r["gold"] if parse_triple(s)}
for split in ("validation", "test"):
    rows = load(f"{d}/{split}_predictions.jsonl")
    ok = tot = 0
    for r in rows:
        tw = words(r["text"])
        for t in parse_output(r["pred"])[0]:
            tot += 1
            ok += bool(words(t[0]) & tw)
    print(f"{split}: predicted subjects sharing a word with the text: {ok}/{tot} = {ok / tot:.3f}")
st = {"seen": [0, 0], "unseen": [0, 0]}
for r in load(f"{d}/test_predictions.jsonl"):
    pred = _key(parse_output(r["pred"])[0])
    for s in r["gold"]:
        t = parse_triple(s)
        if t:
            t = tuple(x.lower() for x in t)
            k = "seen" if t[1] in vrel else "unseen"
            st[k][0] += t in pred
            st[k][1] += 1
print("relation recall:", {k: f"{a}/{b} = {a / b:.3f}" for k, (a, b) in st.items()})
