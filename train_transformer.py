"""Huan luyen Transformer tu dau.
Chay thu:  python train_transformer.py --smoke
Chay that: python train_transformer.py
"""
import argparse
import json
import os
import random
import time

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch import nn

from common import evaluate, load_en, to_pair
from transformer import Transformer

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--out", default="/content/drive/MyDrive/kg_transformer")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=64)
args = ap.parse_args()

SEED, MAX_LEN, VOCAB, WARMUP, PATIENCE = 42, 256, 8000, 4000, 6
PAD, BOS, EOS = 0, 1, 2
OUT = args.out + ("_smoke" if args.smoke else "")
os.makedirs(OUT, exist_ok=True)
random.seed(SEED)
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
amp = device == "cuda"

ds = load_en()
if args.smoke:
    ds["train"] = ds["train"].shuffle(seed=SEED).select(range(128))
    ds["validation"] = ds["validation"].select(range(16))
    ds["test"] = ds["test"].select(range(16))
    args.epochs, args.batch = 2, 16

pairs = {k: [to_pair(x) for x in v] for k, v in ds.items()}

# Tokenizer BPE chi huan luyen tren train
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel()
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(
    (p[key] for p in pairs["train"] for key in ("text", "label")),
    trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<pad>", "<bos>", "<eos>"],
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(f"{OUT}/tokenizer.json")


def ids(text):
    return [BOS] + tok.encode(text).ids[:MAX_LEN - 2] + [EOS]


def pad(seqs):
    width = max(map(len, seqs))
    return torch.tensor([s + [PAD] * (width - len(s)) for s in seqs], device=device)


data = {k: [(ids(p["text"]), ids(p["label"])) for p in v] for k, v in pairs.items()}
model = Transformer(tok.get_vocab_size(), PAD, max_len=MAX_LEN).to(device)
n_params = sum(p.numel() for p in model.parameters())
print("So tham so:", f"{n_params:,}")

opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
# Lich learning rate "Noam" trong bai bao goc
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: 512 ** -0.5 * min((s + 1) ** -0.5, (s + 1) * WARMUP ** -1.5))
scaler = torch.amp.GradScaler(enabled=amp)
train_loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
valid_loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")


def forward(batch, loss_fn):
    src, tgt = pad([b[0] for b in batch]), pad([b[1] for b in batch])
    with torch.autocast(device, enabled=amp):
        logits = model(src, tgt[:, :-1])  # teacher forcing
        loss = loss_fn(logits.flatten(0, 1), tgt[:, 1:].flatten())
    return loss, int((tgt[:, 1:] != PAD).sum())


@torch.no_grad()
def validate():
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(data["validation"]), args.batch):
        loss, n = forward(data["validation"][i:i + args.batch], valid_loss_fn)
        total, count = total + loss.item(), count + n
    return total / count


start_epoch, best, bad, history, elapsed = 0, float("inf"), 0, [], 0.0
last = f"{OUT}/last.pt"
if os.path.exists(last):  # tiep tuc neu Colab bi ngat
    s = torch.load(last, map_location=device)
    for obj, key in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
        obj.load_state_dict(s[key])
    start_epoch, best, bad = s["epoch"] + 1, s["best"], s["bad"]
    history, elapsed = s["history"], s["elapsed"]
    print("Tiep tuc tu epoch", start_epoch + 1)

for epoch in range(start_epoch, args.epochs):
    if bad >= PATIENCE:
        break
    t0, total = time.time(), 0.0
    model.train()
    order = list(range(len(data["train"])))
    random.Random(SEED + epoch).shuffle(order)
    starts = range(0, len(order), args.batch)
    for i in starts:
        batch = [data["train"][j] for j in order[i:i + args.batch]]
        opt.zero_grad()
        loss, _ = forward(batch, train_loss_fn)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        total += loss.item()
    val = validate()
    elapsed += time.time() - t0
    history.append({"epoch": epoch + 1, "train_loss": total / len(starts), "val_loss": val})
    print(f"epoch {epoch + 1}: train {total / len(starts):.4f} | val {val:.4f} "
          f"| {time.time() - t0:.0f}s", flush=True)
    if val < best:
        best, bad = val, 0
        torch.save(model.state_dict(), f"{OUT}/best.pt")
    else:
        bad += 1
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "best": best, "bad": bad,
                "history": history, "elapsed": elapsed}, last)

with open(f"{OUT}/train_log.json", "w") as f:
    json.dump({"history": history, "train_seconds": elapsed, "parameters": n_params,
               "vocab_size": tok.get_vocab_size(), "max_len": MAX_LEN,
               "batch": args.batch, "seed": SEED, "warmup": WARMUP,
               "label_smoothing": 0.1, "decoding": "greedy",
               "gpu": torch.cuda.get_device_name(0) if amp else "cpu"}, f, indent=2)

model.load_state_dict(torch.load(f"{OUT}/best.pt", map_location=device))
model.eval()
for split in ("validation", "test"):
    rows, preds = list(ds[split]), []
    for i in range(0, len(rows), args.batch):
        src = pad([d[0] for d in data[split][i:i + args.batch]])
        for seq in model.greedy(src, BOS, EOS, MAX_LEN - 1).tolist():
            seq = seq[:seq.index(EOS)] if EOS in seq else seq
            preds.append(tok.decode(seq))
    metrics = evaluate(preds, rows)
    with open(f"{OUT}/{split}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(f"{OUT}/{split}_predictions.jsonl", "w") as f:
        for r, p in zip(rows, preds):
            f.write(json.dumps({"text": r["target"], "gold": r["input"], "pred": p},
                               ensure_ascii=False) + "\n")
    print(split, metrics["overall"])
