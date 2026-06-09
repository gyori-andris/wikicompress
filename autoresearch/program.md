# enwik9 autoresearch

Autonomous architecture search for Wikipedia text compression.
The goal: find the transformer design that achieves the **lowest val_bpb on enwik9**
within a 5-minute training budget on a single GPU.

This work feeds directly into lossless compression research targeting the
[Hutter Prize](http://prize.hutter1.net/). Lower val_bpb = fewer bits per byte
on Wikipedia = better compression.

## Setup

1. **Agree on a run tag** based on today's date (e.g. `jun10`).  
   Branch must not already exist. Create: `git checkout -b autoresearch/<tag>`
2. **Read in-scope files**:
   - `prepare.py` — fixed: data, tokenizer, dataloader, `evaluate_bpb`. Do NOT modify.
   - `train.py` — the file you modify.
3. **Verify data**: `~/.cache/autoresearch_enwik9/` must contain parquet shards and tokenizer.
   If missing, tell the human to run `python prepare.py` (requires enwik9 at `ENWIK9_PATH`).
4. **Initialize `results.tsv`** with the header row only.
5. Kick off experimentation.

## Data

- **Training set**: wikitext from the first 150MB of enwik9.  
  The model is trained on a *prefix* of the corpus — replicating the constraint
  that a decompressor can only use already-decoded data.
- **Validation set**: articles from bytes 500–700MB (held-out, never in training).
- **Metric**: `val_bpb` (bits per byte), vocab-size-independent.  
  Directly comparable across tokenizer configurations and model sizes.

## What you CAN do

- Modify `train.py` — the only file you edit.
  Architecture, optimizer, hyperparameters, batch size, model size — all fair game.

## What you CANNOT do

- Modify `prepare.py` (fixed data, tokenizer, fixed evaluation).
- Install new packages. Use only what's in `pyproject.toml`.
- Modify `evaluate_bpb`. It is the ground truth.

## Hard constraints (deployment target is a single CPU core, ≤12MB L3 cache)

These constrain what "wins" count as real wins:

1. **≤12M parameters** — the final model must fit in ≤12MB at int8.  
   Embeddings + lm_head are excluded from the param count for this limit
   (they're handled separately in deployment). Matrix params only ≤ ~8M.
   Log `num_params_M` each run.

2. **No exotic ops** — no custom CUDA kernels, no ops without an obvious
   AVX2 int8 implementation (standard GEMV, ReLU, RMSNorm, rotary emb = fine;
   flash attention window tricks = not deployable on CPU).

3. **int8-quantizable architecture** — avoid things that break under weight-only
   int8 PTQ: extreme weight magnitudes, very deep narrow models, huge dynamic range.

These constraints do NOT restrict what you try — they restrict what you *keep*.
A win that violates these is logged as `discard (constraint)`.

## Objective

**Minimize `val_bpb` after a 5-minute training run**, subject to the constraints above.

Since the time budget is fixed, you don't need to worry about training time.
The 3090 is ~3× faster than a comparable CPU-class GPU; MFU % is informational only.

## Output format

```
---
val_bpb:          1.234567
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     3800.2
mfu_percent:      28.50
total_tokens_M:   245.0
num_steps:        1200
num_params_M:     8.50
depth:            6
```

## Logging results

Log to `results.tsv` (tab-separated, do NOT commit this file):

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	1.234567	3.8	keep	baseline 6L 384d
b2c3d4e	1.220000	3.9	keep	increase MATRIX_LR to 0.06
c3d4e5f	1.250000	3.8	discard	switch to GeLU (worse)
d4e5f6g	1.234567	3.8	discard (constraint)	12M params but GQA n_kv_head=2 helps training, not deployable
```

Status options: `keep`, `discard`, `crash`, `discard (constraint)`

## The experiment loop

```
autoresearch/<tag> branch, LOOP FOREVER:
1. Check git state
2. Edit train.py with an experimental idea
3. git commit
4. Run: uv run train.py > run.log 2>&1
5. Check: grep "^val_bpb:\|^peak_vram_mb:\|^num_params_M:" run.log
6. If empty → crashed. tail -50 run.log. Fix if trivial, else discard.
7. Log to results.tsv
8. If val_bpb improved AND constraints met → keep commit (advance branch)
9. Else → git reset --hard HEAD~1
```

**Timeout**: if a run exceeds 10 minutes, kill it (`C-c`) and treat as crash.

**NEVER STOP**: Do not ask the human to continue. Run until manually interrupted.
You are autonomous. If stuck, re-read prepare.py for inspiration, try combining
near-misses, try radical depth/width/attention tradeoffs.

## Starting ideas (ordered by expected impact)

1. **Depth/width tradeoff**: current 6L×384d ≈ 8M matrix params. Try 4L×512d, 8L×256d.
2. **Vocab size effect**: the 16k vocab is trained on Wikipedia; smaller (8k) may learn better in 5min.
3. **Learning rate**: MATRIX_LR=0.04 is conservative for a small model; try 0.06–0.10.
4. **GQA**: n_kv_head=2 or 3 saves KV bandwidth — may allow larger batch or deeper model.
5. **Warmdown ratio**: 0.5 is aggressive; try 0.3.
6. **Batch size**: TOTAL_BATCH_SIZE=2^18; larger batches often help small models on structured text.
7. **Value residual**: the original autoresearch has ResFormer-style value embeddings — add them back.
8. **Rotary base**: try base=500000 (like Llama-3) for Wikipedia's long-range structure.
