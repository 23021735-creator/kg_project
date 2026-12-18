# Knowledge Graph Construction from Text (WebNLG)

Text-to-Triples on English WebNLG+ 2020 (GEM version): an English passage in, `(subject, predicate, object)` triples out, merged into a knowledge graph.

Two models, same data and scoring code:

1. Transformer encoder-decoder implemented from scratch (`transformer.py`, `train_transformer.py`).
2. Qwen2.5-1.5B-Instruct fine-tuned with LoRA (`train_llm.py`).

## Results (test set, full-triple match)

| Model | Micro P | Micro R | Micro F1 | Exact-set |
|---|---|---|---|---|
| From scratch | 0.243 | 0.254 | 0.248 | 0.049 |
| Qwen2.5-1.5B LoRA | 0.416 | 0.463 | 0.438 | 0.250 |

## Run

Install the requirements, then train and evaluate (a GPU is needed; seed 42):

```bash
pip install -r requirements.txt
python train_llm.py --out ./kg_llm
python train_transformer.py --out ./kg_transformer
```

The data is downloaded automatically. Add `--smoke` for a quick test.

## Files

- `common.py`: data loading and metrics
- `build_kg.py`: merges predicted triples into a graph
- `logs/`, `predictions/`: Qwen2.5 LoRA logs and outputs
- `logs_scratch/`, `predictions_scratch/`: from-scratch model logs and outputs
- `report/`: LaTeX source of the report

## Checkpoints

Not stored in this repository.

- LoRA adapter (Qwen2.5-1.5B): TBD (link)
- From-scratch checkpoint and tokenizer: TBD (link)
