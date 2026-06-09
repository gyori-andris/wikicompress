# An SLM-Based Attack on the Hutter Prize

*Companion to [PROPOSAL.md](PROPOSAL.md). That document is the low-risk path;
this is the research bet that targets a 2%+ jump instead of 1.05%.*

## 1. Why SLMs haven't won yet — diagnosing the failures

Neural approaches have been tried, and the record is instructive:

| Attempt | Result | Why it lost |
|---|---|---|
| nncp v3.2 (Bellard, transformer) | 107.3MB — **best known** | Needs GPU-class compute; ineligible |
| gmix v1 (Knoll, "LLM techniques") | 122.5MB | Pure NN replacement for CM; byte-level; cold-start online learning on CPU |
| tensorflow/jax-compress (LSTM) | ~113.5MB | Same pattern: replace instead of complement, framework overhead |
| cmix's internal LSTM | (part of record) | Works! But tiny, byte-level, pure online |

The lesson is **not** "NNs don't work on CPU." nncp proves a ~2.7MB reservoir of
gains over fx3-cmix exists from sequence modeling alone. The failures share four
specific, fixable mistakes:

1. **Byte-level modeling** — 10⁹ sequential steps; wastes the model on
   predicting the insides of words that a dictionary handles for free.
2. **Cold-start online learning** — the model spends the first 100–200MB being
   bad at everything (nncp's single-pass training is its biggest CPU-mode handicap).
3. **Replacing the CM ensemble instead of feeding it** — throws away 20 years
   of hand-tuned model engineering to re-learn the easy 90%.
4. **fp32 framework inference** — leaves a ~10× int8/AVX-512 speedup on the table
   and goes through DRAM for every token.

## 2. The proposal: a cache-resident, entropy-gated, replay-trained token SLM as one more mixer input

Four ideas, each attacking one failure above. Individually they're engineering;
together they're an architecture nobody in the contest lineage has shipped.

### Idea A — Token-level modeling on the existing dictionary transform

fx-cmix already transforms enwik9 into a stream of dictionary codewords
(~190M tokens) — that transform *is* a tokenizer. Run the SLM on codewords, not
bytes: 5× fewer sequential steps, and each prediction carries more information.
The SLM's token distribution is converted to bit-level predictions and fed into
the existing cmix mixer (the exact machinery cmix already uses for its LSTM —
integration surface is proven).

### Idea B — The cache-residency sweet spot (why *small* is correct, not a compromise)

Per-token transformer inference at batch=1 is a chain of GEMVs: every token
reads all weights. From DRAM (~20GB/s effective single-core) an 8MB model costs
~0.4ms/token → 21h just in memory traffic. **But every plausible test machine
has ≥12MB of L3** (committee machines as of 2021: Lenovo i7-1165G7 = 12MB;
AMD Ryzen 7 = 32MB; Bowery's 2022 Ryzen 9 5900X = 64MB). A model quantized to
≤ ~10MB lives permanently in cache, where bandwidth is 5–10×. This inverts the
usual "bigger is better" logic: there is a hard architectural cliff at the L3
boundary of the *worst* machine (~12MB), and the optimal entry sits just under
it — roughly **8–12M params at int8** (or 20M+ at 4-bit).

**ISA envelope — design for AVX2, dispatch to VNNI.** The committee runs *two*
machines and "may change without notice": the Intel laptop has AVX-512 VNNI,
but the AMD Ryzen 7 (Zen 2/3) has **no AVX-512 at all** — and the 70,000/T time
formula doesn't forgive code that's only fast on one ISA. So int8 kernels target
AVX2 (`VPMADDUBSW`/`VPMADDWD`) as the baseline, with a runtime-dispatched VNNI
path as a bonus. AVX2 int8 sustains the same order of magnitude:

```
sustained int8 single core      ≈ 80–135 GOPS  (AVX2 baseline … VNNI path)
total budget (49h)              ≈ 1.4–2.4e16 ops
8M-param fwd, all 190M tokens   ≈ 3.0e15 ops  → 13–21% of budget
15M-param fwd, gated to 50%     ≈ 2.8e15 ops  → 12–20% of budget
```

The SLM is affordable on either machine. The constraint was never FLOPs — it
was DRAM bandwidth and sequence length, and A+B remove both.

### Idea C — Prefix-replay training (the genuinely new part)

A decompressor may do anything deterministic with data it has *already decoded*.
So instead of nncp's single-pass online learning (failure #2):

1. Decode the first ~100–150MB with the CM ensemble alone (it needs no warm-up).
2. **Pause and train the SLM for several epochs on the decoded prefix** (~17%
   of the time budget for 3 epochs over 150MB at 8M params).
3. Decode onward with SLM + CM mixed; re-run replay at checkpoints (e.g. 400MB)
   and keep cheap online updates (last layer only) between checkpoints.

The compressor mirrors the schedule exactly, so both sides stay bit-identical.
This delivers most of what offline pretraining would deliver, **at zero weight
cost in S** — the model is *reconstructed from the transmitted data itself*,
which is the MDL-pure version of "shipping a pretrained model." It also
exploits a quirk of this specific contest: the corpus is semantically
*reordered* (fx2's t-SNE article ordering), so prefix→suffix transfer is
unusually strong — related articles cluster, meaning the replay-trained model
has effectively seen the topics it will be asked to predict.

*(Fallback variant: ship 1–2MB of 2–4-bit pretrained-on-enwik9 weights inside
the archive and skip replay. Legal and honest two-part-code MDL, but it must
out-earn its own byte cost; replay dominates it unless training in-run proves
too slow.)*

### Idea D — Entropy-gated inference: spend transformer FLOPs only where entropy lives

Most of enwik9 is nearly free for the CM ensemble (markup, whitespace, repeated
boilerplate: predicted at >0.99). Run the cheap models everywhere; invoke the
SLM **only when the fast ensemble's prediction entropy exceeds a threshold** —
the gate depends only on already-decoded context, so compressor and decompressor
agree without signaling. At a 50% gate (conservative; the entropy histogram of
CM output is far more skewed than that), the SLM's effective budget doubles —
buying either a deeper model on hard tokens or headroom to keep more of the
existing CM ensemble running.

### Architecture sketch

```
enwik9 ──fx transform──► codeword stream (~190M tokens)
                              │
              ┌───────────────┼─────────────────────┐
              │               │                     │
        fxcm/cmix CM     entropy gate          SLM (8–12M params,
        ensemble          (from CM           int8 AVX2/VNNI, cache-resident,
        (pruned)          entropy)           sliding window ~1–2k,
              │               │              replay-trained @100/400MB)
              │               └──── invoke ───────┐ │
              └───────────────► cmix mixer ◄──────┘
                                   │
                           arithmetic coder
```

Determinism: integer-only inference and integer SGD for replay/online updates —
bit-exact across compilers and CPUs by construction (nncp needed a custom
deterministic float library for exactly this reason; int8 sidesteps it).

## 3. Expected value, honestly

- NN ceiling (nncp gap over fx3): **~2.7MB** with unconstrained compute.
- This design captures a fraction of it on CPU. Capturing 40–60% → **1.1–1.6MB**
  below fx3's archive → S ≈ 108.1–108.6MB → **2.0–2.4% claim ≈ €10–12k**, double
  the fork-only path.
- Time budget must be rebalanced: CM ensemble currently eats ~95% of wall time.
  The SLM (+replay) needs ~30–40%, paid for by pruning the CM models whose
  predictions the SLM subsumes (cmix's LSTM first, then the weakest
  ContextMaps — fx3's per-model ablation data guides this).
- **Risk:** this is research, not engineering. P(beats fx3 by ≥1%) maybe 40–60%
  — the integration and the int8 kernels are known quantities, the open question
  is how much of nncp's gap survives the 100× compute reduction.

## 4. Why this isn't "replicating someone else's code"

The CM ensemble (fx3) is kept as commodity infrastructure — the same way nncp
keeps an arithmetic coder. Every component above the mixer interface is new
territory for this contest: token-level NN modeling, replay training, entropy
gating, cache-resident int8 inference. And the hedge is structural: the system
*degrades gracefully into the PROPOSAL.md fork path* — if the SLM
underperforms, the fx3 baseline + small levers still clears 1%; if it works,
it stacks on top.

## 5. Validation plan (adds to PROPOSAL.md methodology)

1. **Week 1–2, offline ceiling check:** train the 8–12M token-level transformer
   on fx-transformed enwik9 (GPU, fp32 — offline experiments aren't
   resource-bound). Measure cross-entropy vs. fxcm's on held-out suffixes given
   prefix-only training. *This single number decides go/no-go before any CPU
   engineering.*
2. Quantization-aware retrain to int8/4-bit; measure CE degradation (<2–3%
   acceptable).
3. int8 GEMV kernel + KV-cache micro-benchmark on **both** ISA targets — an
   AVX2-only Zen VM (GCE N2D) and a VNNI-capable Ice Lake VM (GCE N2); confirm
   the AVX2 path alone stays within the per-token time budget.
4. Integrate as mixer input on enwik8; ablate: gate threshold, replay schedule,
   which CM models to prune.
5. Full enwik9 runs only after enwik8 shows ≥1.2% over fx3 baseline.
