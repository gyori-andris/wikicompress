# Hutter Prize: Path to a ≥1% Improvement

*Research summary and proposal — June 2026*

## 1. The task and the numbers

The [Hutter Prize](http://prize.hutter1.net/) pays €500,000 × (1 − S/L) for losslessly
compressing the 1GB Wikipedia extract `enwik9`, where S = size of (decompressor +
archive) and L = the previous record. Minimum claim is a 1% improvement (€5,000).
Every ~230 bytes saved ≈ €1.

**Hard constraints** ([rules](http://prize.hutter1.net/hrules.htm)):

- Single CPU core, **no GPU**, x86 Linux/Windows
- Time limit 70,000/T hours, T = Geekbench5 single-core score (≈ 49–53h on the
  committee machines as of 2021: Lenovo i7-1165G7 (Windows, T≈1427) and an AMD
  Ryzen 7 3.6GHz (Linux, T=1310) — "may change without notice", so assume AVX2,
  not AVX-512)
- **< 10GB RAM**, < 100GB HDD scratch
- Fully self-contained (no network, no external dictionaries)
- Source under an OSI license; 30-day public comment period

**Current record** (8th winner, Sep 2024): **fx2-cmix** by Kaido Orav & Byron Knoll —
S = **110,793,128** bytes (archive 110,351,665 + 441,463 decompressor), a 1.59%
improvement, using 99% of the time budget and 95% of RAM.

**Target for the next prize: S ≤ 109,685,196 bytes** (need to save ≥ 1,107,932 bytes
vs. the record).

## 2. State of the art — what's proven possible

| System | enwik9 total | Constraints met? | Notes |
|---|---|---|---|
| nncp v3.2 (Bellard) | 107,261,318 | ✗ (GPU) | Transformer; best known result |
| cmix v21 (Knoll) | 108,244,767 | ✗ (31GB RAM, ~173h) | Full context-mixing ensemble |
| **fx3-cmix (Orav, WIP)** | **109,735,627** | **✓ (46.5h, ~9.6GiB)** | **0.9545% — unsubmitted, below 1% minimum** |
| fx2-cmix (record) | 110,793,128 | ✓ | Current record |
| fast-cmix (Kumar, 2023) | 113,746,218 | ✓ | Previous record |

([LTCB](https://www.mattmahoney.net/dc/text.html) is the canonical leaderboard.)

Two conclusions:

1. **~2.5MB of "known" gains exist** between the record and unconstrained systems
   (cmix v21, nncp). The contest is purely about fitting them into 50h/10GB/1-core.
2. **The decisive fact:** Kaido Orav's public, GPL-3.0, unsubmitted
   [fx3-cmix](https://github.com/kaitz/fx3-cmix) already reaches
   S = 109,735,627 (0.954482%) in 46.5 adjusted hours. It is
   **50,431 bytes (0.046%) short of the submission threshold**, with roughly
   2.5–6h of time budget unspent.

## 3. Proposal

**Fork fx3-cmix and close the last 0.046% — with a safety margin, target
~200–400KB of additional savings (final S ≈ 109.4–109.5MB, ≈1.2% claim).**
This is the highest-probability path to a ≥1% improvement: the gap is two orders
of magnitude smaller than what each of the last four record improvements achieved.

> **Etiquette note:** building on prior winners is the established norm in this
> contest (starlit → cmix-hp → fast-cmix → fx-cmix → fx2-cmix all stack on each
> other, and the prize *requires* OSI-licensed source). Still, Orav is actively
> developing fx3 (last push April 2026). The right move is to contact him
> (encode.su / GitHub) and propose contributing the remaining gap upstream for a
> shared submission, racing only if there's no interest. A 1.2% prize ≈ €6,000
> split beats a community-relations disaster.

### Ranked improvement levers (independent, stackable)

| # | Lever | Est. savings | Effort/risk | Rationale |
|---|---|---|---|---|
| 1 | **Spend the time headroom.** fx3 runs 46.5h of ~49h. Re-enable pruned predictors (SparseMatchModel, 4 SSCM contexts removed in fx3), raise LSTM steps, or un-skip more mixer weight updates — components that were cut for speed, not because they hurt. | 50–150KB | Low | In CM systems compression scales smoothly with compute; fx2 itself won by buying compute back via speed optimizations and reinvesting it. |
| 2 | **Better article ordering.** fx2/fx3 order articles by 1024-dim Voyage embeddings → 1-D t-SNE → k-means → manual fixes. Replace with 2026-era embeddings and solve ordering as an open TSP over cosine distances (LKH-3 / OR-Tools) instead of t-SNE-to-1D, which is a notoriously lossy linearization. All offline; only the permutation ships in the archive. | 50–200KB | Low-mid | Article reordering was a major share of starlit's original 4%+ win; the t-SNE step is the crudest remaining link in the chain. Cheap to A/B on subsets. |
| 3 | **Automated tuning campaign.** Mixer learning rates, context selections, per-model memory splits, WUS thresholds are hand-tuned. Run Optuna/SMAC over enwik7/enwik8 proxies (~50 runs × 1–8h, parallelizable across machines since *tuning* isn't resource-constrained — only the final run is). | 30–100KB | Low | Hand-tuned hyperparameter surfaces almost always leave a few hundredths of a percent on the table; we only need 0.046%. |
| 4 | **Shrink S1 (decompressor).** 437,663 bytes today (UPX'd exe). Rules allow submitting *zipped source + makefile* instead of an executable — minified source (comments stripped, identifiers shortened) may deflate below the UPX'd binary. Also: dead-code removal, merging cmix/fxcm duplicated infrastructure. | 20–150KB | Low (but verify rule interpretation with committee) | Every byte of S1 counts 1:1; nobody optimizes this aggressively. |
| 5 | **Port remaining cmix v21 deltas.** Diff cmix v21 against fx3's cmix core; quantize/SIMD-optimize the most byte-efficient remaining models to fit the time budget. | 50–300KB | Mid | cmix v21 is 1.5MB ahead of fx3; even a sliver of that gap, made fast, clears the bar. |
| 6 | *(Stretch)* **Tiny int8/AVX2 transformer side-model** as an extra mixer input (nncp proves the ceiling; ~1–5M params, shared weights shipped in S1). | 200KB–1MB | High | Only worth attempting after 1–5 secure the submission; this is the lever for a *second* prize claim later. |

Levers 1–4 alone conservatively sum to ~150–600KB against a 51KB requirement.

### Validation methodology

Full enwik9 runs cost ~47–80h, so iterate on proxies:

1. **enwik7** (first 10MB, post-transform): ~45min/run — for tuning sweeps.
2. **enwik8** (first 100MB): ~7h/run — for confirming candidate changes.
3. **Stratified enwik9 slices** (e.g., 5×50MB from different corpus regions) to
   catch ordering/long-range effects that enwik8 misses.
4. Maintain a ledger: every change gets (proxy delta, predicted enwik9 delta);
   only changes with consistent wins across proxies graduate to a full run.
5. **Two full enwik9 runs** before submission: one candidate, one final, on an
   x86 box matching committee specs (≥10GB free RAM, Geekbench5 known, e.g. a
   GCE c2/c3 instance — fx3's README already anticipates GCE).

Note: development requires x86 (the codebase uses x86 intrinsics + UPX + clang-17
on Ubuntu); this Mac (ARM) is for analysis/orchestration only.

### Plan of attack

| Phase | Work | Duration |
|---|---|---|
| 0 | Contact Orav; reproduce fx3 build + enwik8 baseline on an x86 VM | 1 week |
| 1 | Levers 1+3: headroom spending + tuning sweep on proxies | 2–3 weeks |
| 2 | Lever 2: re-derive article order (embeddings + TSP), A/B on slices | 2 weeks |
| 3 | Lever 4: S1 diet; Lever 5 if margin < 150KB | 1–2 weeks |
| 4 | Two full enwik9 runs, rule-compliance checks, submission package | 2 weeks |

**Total: ~2 months part-time. Expected outcome: S ≈ 109.4–109.5MB → ~1.2%
improvement → ~€6,000 award** (and the fork becomes the base for a lever-6
follow-up claim).

## 4. Why not the other routes

- **Port nncp / a transformer from scratch:** nncp's result needs GPU-class
  throughput; a CPU port within 50h single-core is a multi-month research bet
  with real risk of landing *above* fx3. Wrong risk profile for a 51KB problem.
- **LLM-based compression (ts_zip-style):** any useful pretrained LM blows the
  S1 budget (weights count!) and the inference budget. The contest's resource
  box is precisely designed to exclude this.
- **Start from cmix v21 and speed it up:** that *is* what fx-cmix did for three
  years; fx3 embodies the frontier of that effort already. Fork it, don't redo it.

## Sources

- [Hutter Prize homepage](http://prize.hutter1.net/) · [Detailed rules](http://prize.hutter1.net/hrules.htm) · [FAQ](http://prize.hutter1.net/hfaq.htm)
- [Large Text Compression Benchmark (Mahoney)](https://www.mattmahoney.net/dc/text.html)
- [fx3-cmix (Orav, WIP)](https://github.com/kaitz/fx3-cmix) · [fx2-cmix (record)](https://github.com/kaitz/fx2-cmix) · [cmix (Knoll)](https://github.com/byronknoll/cmix)
- [fx2-cmix award announcement](https://groups.google.com/g/Hutter-Prize/c/pNcHQfyrF3U) · [Hutter Prize Google Group](https://groups.google.com/g/Hutter-Prize)
- [Hutter Prize — Wikipedia](https://en.wikipedia.org/wiki/Hutter_Prize)
