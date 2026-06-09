# GPU Proxy Experiments & Autoresearch Plan

*How the L4 workspace (`wikicompress-l4`, beta-gcp, g2-standard-4) is used. The
GPU is for **research velocity only** — the deliverable runs on 1 CPU core, and
every GPU result must survive translation to int8/AVX2/≤10MB.*

## Roles of the L4 box

1. **Go/no-go ceiling check** (SLM-PROPOSAL §5.1): train the 8–12M token-level
   transformer on fx-transformed enwik9, measure cross-entropy vs fxcm on
   held-out suffixes. Minutes per run on L4 instead of days on CPU.
2. **Design-space search** via an autoresearch-style loop (below).
3. **Replay-schedule simulation**: prefix-train / suffix-eval at various
   checkpoint placements — embarrassingly parallel across configurations.

## Decomposition for parallel, stable measurements

"Data stability" = every comparison must be variance-controlled. Decompose along
these axes; each cell is an independent job (parallel across time on one L4, or
across multiple spot L4s later):

| Axis | Values | Parallel? |
|---|---|---|
| Corpus slice | K=5 fixed slices (50MB each) from different enwik9 regions, fixed forever | ✓ embarrassingly |
| Prefix budget | trained on first 100 / 150 / 400 MB only | ✓ |
| Architecture | depth × width × window, under 12M-param cap | ✓ (the autoresearch loop's job) |
| Quantization | fp16 → int8 PTQ → 4-bit | ✓ per checkpoint |
| Seed | 2 seeds minimum for any claimed difference < 2% CE | ✓ |

Rules for stability:
- Slices and seeds are **frozen once** and shared by every experiment (same
  eval data forever, like autoresearch's fixed val set).
- A change "wins" only if it improves mean CE across all K slices, not the
  average alone — guards against overfitting to one corpus region.
- Report CE per slice; enwik9 is heterogeneous (prose vs tables vs markup) and
  per-slice deltas tell us *where* the SLM helps, which feeds the entropy-gate
  design.

What does **not** parallelize: the final end-to-end compression run (sequential
arithmetic coding, CPU) — that stays a rare, expensive confirmation step.

## Autoresearch adaptation ([karpathy/autoresearch](https://github.com/karpathy/autoresearch))

The fit is unusually good: autoresearch's objective is already **val
bits-per-byte** — the same units as compression. The loop (agent edits a single
`train.py`, fixed wall-clock budget per experiment, keep what improves val_bpb)
maps directly. Adaptations needed:

1. **Data**: replace nanochat shards with fx-dictionary-transformed enwik9
   token streams; val = the K frozen slices, train = prefix-only (never let the
   model see eval slices — replicates the replay-training information flow).
2. **Budget**: L4 ≈ 1/8 of the H100 it was tuned for. Keep 5-min wall-clock
   (the model is 100× smaller than nanochat's, so 5 L4-minutes is plenty) →
   ~12 experiments/hour, ~150/overnight.
3. **Constraints in `program.md`** (critical — the agent must not wander into
   CPU-infeasible designs):
   - ≤ 12M params, vocab fixed to the fx dictionary
   - ≤ 25M ops/token forward at the gate rate (track and report)
   - architectures must be int8-quantizable: report CE after PTQ-int8 as a
     *secondary gate* — a win that evaporates under int8 is not a win
   - no exotic ops without an obvious AVX2 GEMV/LUT implementation
4. **Objective**: minimize mean val_bpb across the K slices **after int8 PTQ**,
   tie-broken by ops/token.

### Scoped adaptation plan

The repo is three files: `prepare.py` (15KB — data prep, BPE tokenizer via
rustbpe, dataloader, `evaluate_bpb` ground truth), `train.py` (26KB — GPT,
Muon+AdamW, loop; the only file the *agent* edits), `program.md` (7KB — agent
instructions; the file the *human* edits). "Do not modify prepare.py" binds the
agent, not us — we adapt the harness once, then freeze it.

| Stage | Work | Files | Est. |
|---|---|---|---|
| **A. Proxy loop running** | Swap data source to enwik9 (train = first 150MB prefix only); train BPE (rustbpe, in deps) on the prefix, vocab ~16–32k; replace single val set with K=5 frozen slices, `evaluate_bpb` reports per-slice + mean; shrink baseline (DEPTH≈4, MAX_SEQ_LEN≈1024, ≤12M params); rewrite program.md (objective, param/ops caps, simplicity rule kept) | prepare.py (~100 LOC), train.py (config), program.md (rewrite) | ~1 day |
| **B. Fidelity** | Extract the fx dictionary transform from fx3-cmix (C++; runs once on the workspace — it's x86 Linux, so it doubles as our CPU build box) → real codeword stream replaces BPE; compute **fxcm's bpb on the same K slices** as the go/no-go reference line | one-off preprocessing + shards | 1–2 days |
| **C. int8 gate** | Post-training weights-int8 quantization pass + re-eval hook; objective becomes mean val_bpb *after* quantization (weights-only int8 at first; full-activation int8 lives in the separate AVX2 kernel track) | train.py/prepare.py (~80 LOC) | ~1 day |

Stage A alone is enough to start overnight architecture search; B is required
before trusting any absolute comparison against fxcm; C before believing a
design survives the CPU translation.

### Risks / honest caveats

- Autoresearch optimizes *training-time* tricks; some (e.g. Muon, fancy LR
  schedules) transfer fine because training happens on the compressor side too
  (replay is CPU but the recipe transfers); others (bf16-specific tricks) don't
  — the int8 secondary gate catches most of this.
- GPU batching hides sequential-inference costs (KV cache locality, per-token
  latency). The autoresearch loop must NOT be trusted on speed — only on CE.
  Speed is validated separately by the AVX2 kernel micro-benchmark (SLM-PROPOSAL §5.3).
- L4 results are internally comparable only (fixed budget on fixed hardware) —
  fine, since we only consume *relative* deltas.

## Workspace setup (once `wikicompress-l4` is up)

```bash
coder config-ssh --yes
ssh coder.wikicompress-l4
nvidia-smi                                  # verify L4 + driver
git clone https://github.com/karpathy/autoresearch && cd autoresearch
uv sync
# then: swap data prep for fx-transformed enwik9, write program.md constraints
```
