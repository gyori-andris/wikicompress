# wikicompress

Working repo for a Hutter Prize attempt (≥1% improvement over the fx2-cmix
record of 110,793,128 bytes → target S ≤ 109,685,196 bytes).

Two plans, sharing one codebase:

- **[PROPOSAL.md](PROPOSAL.md)** — low-risk path (~1.2%): fork Kaido Orav's
  unsubmitted [fx3-cmix](https://github.com/kaitz/fx3-cmix) (already at 0.954%,
  50,431 bytes short of the threshold) and close the gap via time-headroom
  spending, better article ordering, automated tuning, decompressor dieting.
- **[SLM-PROPOSAL.md](SLM-PROPOSAL.md)** — research bet (~2%+): a cache-resident,
  entropy-gated, prefix-replay-trained token-level small transformer as an
  additional cmix mixer input. Degrades gracefully into the fork path if the
  SLM underperforms.

## Layout

- `PROPOSAL.md` — the plan
- `scripts/setup.sh` — clones baselines (fx3/fx2-cmix, cmix) into `vendor/` and
  downloads enwik7/8/9 into `data/` (x86-64 Ubuntu required for building)
- `vendor/`, `data/` — git-ignored work areas

## Experiment ledger

Every candidate change gets a row before it earns a full enwik9 run:

| Change | enwik7 Δ | enwik8 Δ | Predicted enwik9 Δ | Time Δ | Verdict |
|---|---|---|---|---|---|
| (baseline fx3-cmix) | — | — | S = 109,735,627 | 46.5h adj | reference |
