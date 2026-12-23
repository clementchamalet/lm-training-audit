# Precision rule

Version: 2026-12-23

Status: frozen on 2026-12-23 after calibration. The values below are the ones `lm_training_audit/precision.py` applies
(`RULE`); a test checks that the two agree. A change of value gets a new version date and a line in the history.

## Question

Were the parameters of a run held and updated in a 16-bit format (bfloat16 or float16) with round-to-nearest,
without float32 master weights?

## Eligible coordinates

For a stored value `w` on a 16-bit grid, let `h` be half the distance to its neighbour towards zero
(`2^(e-p-1)` for `|w|` in `[2^e, 2^(e+1))`, `p` = 7 for bfloat16 and 10 for float16; half of that when `|w| = 2^e`).
One AdamW step moves `w` by at most `lr * (B + wd * |w|)`, where `B` is the largest `|m_hat / sqrt(v_hat)|`
over all gradient sequences (Cauchy-Schwarz, bias correction included, `eps = 0`): 1.1650 for betas (0.9, 0.95),
1.6977 for (0.9, 0.98), 7.2703 for (0.9, 0.999). `lr` is the largest learning rate between the two checkpoints.

Let `T = lr * (B + wd * |w|)`. A coordinate is

- eligible if `T < h <= band * T`: without master weights it can never move, since every update rounds back;
- movable if `h <= movable_max * T`.

A float32 tensor whose values all lie on the bfloat16 (or float16) grid is read on that grid. A float32 tensor off
both grids is read on the bfloat16 rounding of its values, as a bfloat16 state would be; its coordinates then change
at almost every pair. Zeros and subnormal values are left out. The input embedding and the output head are left out
(rows without gradient; see test C). Matrices are sampled by blocks of consecutive rows at a seeded position, and
every vector (norms, biases) is read whole.

## Verdict of a pair

| Value | Number | Meaning |
|---|---|---|
| `min_eligible` | 1000 | eligible and movable coordinates needed for the pair to count |
| `movable_min_changed` | 0.5 | fraction of movable coordinates that must have changed |
| `low_precision_min_identical` | 0.99 | eligible fraction identical to the bit at or above which updates were lost |
| `master_max_identical` | 0.5 | eligible fraction identical at or below which updates were kept |
| `band` | 4.0 | upper end of the eligible band, in units of `T` |
| `movable_max` | 0.125 | upper end of the movable coordinates, in units of `T` |

A pair is `format-change` if the stored format differs between the two checkpoints, `uninformative` if it has fewer
than `min_eligible` eligible or movable coordinates, `static` if fewer than `movable_min_changed` of the movable
coordinates changed (the same weights twice, or too few steps in between), and otherwise `lost`, `kept` or
`undetermined` by the two thresholds.

## Verdict of a run

| Value | Number | Meaning |
|---|---|---|
| `min_pairs` | 2 | informative pairs needed for a verdict |

- `low-precision`: at least `min_pairs` pairs `lost` and none `kept`.
- `updates-kept`: at least `min_pairs` pairs `kept` and none `lost`.
- `mixed`: at least `min_pairs` of each, as when a run changes format partway; read the pairs.
- `undetermined`: otherwise.

## What it cannot tell

- Stochastic rounding keeps small updates in expectation. From the weights alone it reads `updates-kept`, like float32
  master weights.
- A checkpoint averaged over several steps, or an exponential moving average, reads `updates-kept` or
  `undetermined`.
- A step bound that is too small (wrong betas, another optimizer) can make coordinates eligible that could move.
- A 16-bit export of float32 master weights keeps more coordinates identical the fewer steps separate two
  checkpoints. The calibration covers 100 steps and more; pairs closer than 100 steps are not read with this rule.

## Calibration

Fraction of eligible coordinates identical, per informative pair (`rapports/precision-temoins/` and
`rapports/precision-verite.json` in the article's repository).

| Run | Stored | Pairs | Fraction identical | Verdict |
|---|---|---|---|---|
| Amber `ckpt_240` to `ckpt_259` (bfloat16 parameters, no master weights) | BF16 | 3 | 1.0000 | `low-precision` |
| Amber `ckpt_260` to `ckpt_341` | F32 | 3 | 0.0000 | `updates-kept` |
| OLMo-7B-0424, last four checkpoints (32 rows per matrix) | F32 | 3 | 0.0000 | `updates-kept` |
| Pythia-410m, steps 140000 to 143000 (fp16, master weights; 32 rows) | F16 | 3 | 0.13 to 0.16 | `updates-kept` |
| 30.5M model, 1000 steps, checkpoints every 100 steps from 500: float32 | F32 | 3 | 0.0000 | `updates-kept` |
| same, bfloat16 parameters and state | BF16 | 3 | 1.0000 | `low-precision` |
| same, bfloat16 parameters, float32 state | BF16 | 3 | 1.0000 | `low-precision` |
| same, bfloat16 parameters, stochastic rounding | BF16 | 3 | 0.15 to 0.20 | `updates-kept` |
| same, float32 run exported to bfloat16 | BF16 | 3 | 0.23 to 0.32 | `updates-kept` |
| same, float32 run exported to float16 | F16 | 4 | 0.06 to 0.41 | `updates-kept` |

The first two pairs of the 30.5M runs (steps 500 to 700, at the peak rate) have fewer than 1000 eligible coordinates.

## History

- 2026-12-23: starting rule (0.99, 0.2, two pairs); band, movable coordinates and `static` added after synthetic
  runs showed that a 16-bit export of float32 master weights keeps most coordinates of large `h` identical when the
  master moves little between checkpoints (0.36 at the last pair without the band, 0.10 with it).
- 2026-12-23: `master_max_identical` raised from 0.2 to 0.5 after the controlled runs: a bfloat16 export of float32
  master weights reaches 0.32 and a float16 export 0.41, against 1.0000 without master weights. Rule frozen.
