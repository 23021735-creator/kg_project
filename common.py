"""Xu ly du lieu WebNLG (tieng Anh) va danh gia Text-to-Triples."""
import re
from collections import defaultdict

from datasets import load_dataset
from huggingface_hub import hf_hub_download

SEP = " ## "  # ngan cach giua cac bo ba


def load_en():
    """Chi tai cac file tieng Anh (cau hinh 'default' co the tron ca tieng Nga)."""
    files = {
        split: hf_hub_download(
            "GEM/web_nlg", f"en/{split}/0000.parquet",
            repo_type="dataset", revision="refs/convert/parquet")
        for split in ("train", "validation", "test")
    }
    return load_dataset("parquet", data_files=files)


def clean(x):
    """Bo dau '_' va dau ngoac kep bao quanh, gop khoang trang."""
    x = x.replace("_", " ").strip().strip('"')
    return re.sub(r"\s+", " ", x).strip()


def parse_triple(s):
    parts = [clean(p) for p in s.split("|")]
    return tuple(parts) if len(parts) == 3 and all(parts) else None


def gold_triples(example):
    return [t for t in map(parse_triple, example["input"]) if t]


def linearize(triples):
    """Thu tu co dinh (theo alphabet) de mo hinh de hoc."""
    return SEP.join(" | ".join(t) for t in sorted(set(triples)))


def to_pair(example):
    """Dao chieu: van ban la dau vao, bo ba la nhan."""
    return {"text": example["target"], "label": linearize(gold_triples(example))}


def parse_output(output):
    """Tra ve (tap bo ba, co loi dinh dang hay khong)."""
    chunks = [c for c in output.split(SEP.strip()) if c.strip()]
    triples = [parse_triple(c) for c in chunks]
    bad = not chunks or any(t is None for t in triples)
    return {t for t in triples if t}, bad


def _key(triples):
    return {tuple(x.lower() for x in t) for t in triples}


def _prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _summary(rows):
    tp, n_pred, n_gold = (sum(r[i] for r in rows) for i in range(3))
    p, r, f = _prf(tp, n_pred, n_gold)
    n = len(rows)
    return {
        "n": n, "micro_P": p, "micro_R": r, "micro_F1": f,
        "macro_F1": sum(_prf(*x[:3])[2] for x in rows) / n,
        "exact_set_acc": sum(x[3] for x in rows) / n,
        "unparseable_rate": sum(x[4] for x in rows) / n,
    }


def evaluate(outputs, examples):
    """outputs: chuoi mo hinh sinh ra; examples: cac dong du lieu goc."""
    assert len(outputs) == len(examples)
    everything, groups = [], defaultdict(list)
    for out, ex in zip(outputs, examples):
        pred, bad = parse_output(out)
        pred, gold = _key(pred), _key(gold_triples(ex))
        row = (len(pred & gold), len(pred), len(gold), pred == gold, bad)
        everything.append(row)
        size = len(gold)
        groups["size=" + (str(size) if size < 3 else ">=3")].append(row)
        groups["category=" + ex["category"]].append(row)
    result = {"overall": _summary(everything)}
    result.update({k: _summary(v) for k, v in sorted(groups.items())})
    return result
