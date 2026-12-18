"""Fine-tune Qwen2.5-1.5B bang LoRA cho Text-to-Triples.
Chay thu:  python train_llm.py --smoke
Chay that: python train_llm.py
"""
import argparse
import json
import os
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint

from common import evaluate, load_en, to_pair

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="chay thu voi it du lieu")
ap.add_argument("--out", default="/content/drive/MyDrive/kg_llm")
args = ap.parse_args()

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LEN, MAX_NEW, SEED = 512, 256, 42
OUT = args.out + ("_smoke" if args.smoke else "")
SYSTEM = ("Extract all knowledge triples from the text. "
          "Format: subject | predicate | object, separated by ' ## '. "
          "Predicates use DBpedia camelCase names.")

set_seed(SEED)
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL)


def prompt(text):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True)


def encode(ex):
    """Chi tinh loss tren phan cau tra loi (prompt duoc gan -100)."""
    pair = to_pair(ex)
    p = tok(prompt(pair["text"]), add_special_tokens=False)["input_ids"]
    a = tok(pair["label"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids, labels = (p + a)[:MAX_LEN], ([-100] * len(p) + a)[:MAX_LEN]
    return {"input_ids": ids, "labels": labels}


def collate(batch):
    width = max(len(b["input_ids"]) for b in batch)

    def pad(key, value):
        return torch.tensor([b[key] + [value] * (width - len(b[key])) for b in batch])

    ids = pad("input_ids", tok.pad_token_id)
    mask = torch.tensor([[1] * len(b["input_ids"]) + [0] * (width - len(b["input_ids"]))
                         for b in batch])
    return {"input_ids": ids, "attention_mask": mask, "labels": pad("labels", -100)}


ds = load_en()
if args.smoke:
    ds["train"] = ds["train"].shuffle(seed=SEED).select(range(64))
    ds["validation"] = ds["validation"].select(range(16))
    ds["test"] = ds["test"].select(range(16))

cols = ds["train"].column_names
train = ds["train"].map(encode, remove_columns=cols)
valid = ds["validation"].map(encode, remove_columns=cols)

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16)
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
model.enable_input_require_grads()  # can cho gradient checkpointing
model.print_trainable_parameters()

steps = 4 if args.smoke else 500
trainer = Trainer(
    model=model, train_dataset=train, eval_dataset=valid, data_collator=collate,
    args=TrainingArguments(
        output_dir=OUT, num_train_epochs=1 if args.smoke else 2,
        per_device_train_batch_size=4, per_device_eval_batch_size=4,
        gradient_accumulation_steps=4, gradient_checkpointing=True,
        prediction_loss_only=True,  # khong giu logits khi danh gia (tranh tran RAM GPU)
        learning_rate=2e-4, warmup_steps=0 if args.smoke else 100,
        lr_scheduler_type="cosine", fp16=True, seed=SEED,
        logging_steps=1 if args.smoke else 50,
        eval_strategy="steps", eval_steps=steps,
        save_strategy="steps", save_steps=steps, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, report_to="none", remove_unused_columns=False))

start = time.time()
# Neu Colab bi ngat, chay lai lenh se tiep tuc tu checkpoint gan nhat
trainer.train(resume_from_checkpoint=get_last_checkpoint(OUT))
seconds = time.time() - start

model.save_pretrained(f"{OUT}/best_adapter")
tok.save_pretrained(f"{OUT}/best_adapter")
with open(f"{OUT}/train_log.json", "w") as f:
    json.dump({"history": trainer.state.log_history, "train_seconds_last_run": seconds,
               "gpu": torch.cuda.get_device_name(0),
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}, f, indent=2)

model.eval()
model.config.use_cache = True
tok.padding_side = "left"


@torch.no_grad()
def generate(texts, batch=8):
    outputs = []
    for i in range(0, len(texts), batch):
        enc = tok([prompt(t) for t in texts[i:i + batch]], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(model.device)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        outputs += tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
    return outputs


for split in ("validation", "test"):
    rows = list(ds[split])
    preds = generate([r["target"] for r in rows])
    metrics = evaluate(preds, rows)
    with open(f"{OUT}/{split}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(f"{OUT}/{split}_predictions.jsonl", "w") as f:
        for r, p in zip(rows, preds):
            f.write(json.dumps({"text": r["target"], "gold": r["input"], "pred": p},
                               ensure_ascii=False) + "\n")
    print(split, metrics["overall"])
