# lm-training-audit

Read how much weight decay a released language model received, from its weights
alone, and check it against the documented training recipe.

Under decoupled weight decay (AdamW), each step multiplies every parameter by
`1 - lr_t * wd` before the Adam update. A row of the input embedding that never
receives a gradient keeps zero Adam moments, so only the decay moves it. After
training, its norm is

```
|w_T| = |w_0| * prod_t (1 - lr_t * wd) ≈ |w_0| * exp(-rho),    rho = wd * sum_t lr_t
```

`rho` combines the weight decay, the peak learning rate, the shape of the
schedule and the number of steps. `lm-training-audit` finds rows that never
received a gradient, checks that they are still an untouched Gaussian draw,
reads `rho` from their norms and compares it with the `rho` of a recipe. It
reads only the bytes of the rows it needs, so a 70B checkpoint costs a few
megabytes of transfer.

## Install

Requires Python 3.11+.

```sh
python3 -m pip install git+https://github.com/clementchamalet/lm-training-audit
lm-training-audit --help
```

The only dependency is NumPy. `--unreachable` also needs `tokenizers`:
`pip install "lm-training-audit[unreachable] @ git+https://github.com/clementchamalet/lm-training-audit"`.

Gated repositories are read with the token in `HF_TOKEN` or the one saved by
`hf auth login`, once access has been granted on the Hub.

## Commands

| Command | Result |
|---|---|
| `screen MODEL` | Candidate rows and the verdict of each group |
| `read MODEL --recipe FILE` | `rho` read from the initialization, compared with the recipe |
| `read MODEL --reference MODEL@REV` | `rho` read against an earlier checkpoint of the same run |
| `compare A B` | Whether two releases share a random draw, and which can descend from the other |
| `rho FILE` | `rho` of a recipe |
| `precision A B C... --lr LR --betas B1 B2` | Whether parameters were updated in 16 bits without float32 master weights |

`MODEL` is `org/name`, `org/name@revision` or a local directory with
`config.json`, `tokenizer.json` and safetensors or PyTorch weights. Every
command accepts `--json`.

### Against a reference checkpoint

Pythia publishes its checkpoint at initialization (`step0`). Rows still aligned
with it (`1 - cos <= 1e-4`, `--align-tol`) have only decayed:

```console
$ lm-training-audit read EleutherAI/pythia-410m --reference EleutherAI/pythia-410m@step0 --recipe examples/pythia-410m.toml
EleutherAI/pythia-410m  commit 9879c9b5f8bea9051dcb0e68dff21493d67e9d4f
embedding gpt_neox.embed_in.weight in model.safetensors: 50304 x 1024, float16

group           rows       verdict   median norm  spread/chi  kurtosis
padding           27      readable       0.06855        1.11    0.0062

recipe: 143000 steps, wd * sum(lr) = 2.22033, exact rho = 2.22035

group           rows      rho_hat    stderr          rho       diff   verdict  sigma x
padding           27     2.219683   2.9e-06     2.220355    -0.0007     match   1.0007
```

`--all-rows` also scans the whole matrix for rows aligned with the reference,
such as tokens absent from the training data.

### Against the initialization

Without a reference, `rho_hat = ln(n0 / median |w|)`, where `n0` is the expected
initial norm of a row: `sigma * sqrt(width)`, corrected for truncation. `sigma`
comes from the recipe's `[init]` table or from `--sigma` and `--truncation`.

```console
$ lm-training-audit read common-pile/comma-v0.1-1t --recipe examples/comma-v0.1-1t.toml
common-pile/comma-v0.1-1t  commit 5af409118da3cbea94684c622c66ab8c2ea7f4fe
embedding model.embed_tokens.weight in model-00001-of-00003.safetensors: 64256 x 4096, bfloat16

group           rows       verdict   median norm  spread/chi  kurtosis
padding          256      readable     1.939e-22        1.05     -0.17

recipe: 478000 steps, wd * sum(lr) = 49.9862, exact rho = 49.99

group           rows      rho_hat    stderr          rho       diff   verdict  sigma x
padding          256    49.981187   0.00087    49.989980    -0.0088     match   1.0088
```

A release matches if `|rho_hat - rho|` is at most 0.4 % of `rho` against a
reference, or 0.011 against the initialization. These are the largest errors
measured on Pythia and OLMo 7B, whose training code and initial checkpoints are
public; `--tolerance` overrides them. For a departure, `sigma x` is the factor
on the initial standard deviation that would close it.

### Two releases

Rows without gradient that point in the same directions come from the same
random draw. Since they only shrink, the release with the smaller rows can
descend from the other, never the reverse:

```console
$ lm-training-audit compare apple/DCLM-7B apple/DCLM-7B-8k
a = apple/DCLM-7B  commit c85bfa168f999ce27e954808bc005a2748fda5c5
b = apple/DCLM-7B-8k  commit 4ca6b8d82b2e46fa92354850553d1fce06fe3ff7

padding: 155 rows, median cos 1.000000, draw same
  decay from a to b -0.043279: a can descend from b, not the reverse
```

## Candidate rows and screening

Three groups of rows may never receive a gradient:

- `padding`: rows beyond the tokenizer's largest token id;
- `reserved`: reserved or unused special tokens (`<|reserved_special_token_N|>`, `<unusedN>`, `[control_N]`...);
- `invalid-bytes`: the tokens of the bytes `0xC0`, `0xC1` and `0xF5`-`0xFF`, which valid UTF-8 never contains.

`--unreachable` adds the ordinary tokens that no text encodes to: decoding them
and encoding the result gives other tokens.

Each group of at least eight rows is screened by the spread of its norms. Rows
of dimension `d` drawn from a Gaussian have norms with a relative spread of
`1/sqrt(2d)` (`chi`), which a rescaling does not change. The core of a group is
the set of rows within 10 % of its median norm.

| Verdict | Rule |
|---|---|
| `trained` | the core holds less than 90 % of the rows, or its spread exceeds 1.5 `chi` |
| `overwritten` | the core's spread is below 0.25 `chi`: rows written or rescaled to a common norm |
| `readable` | otherwise: an untouched Gaussian draw, possibly rescaled |

`read` uses the readable groups; `--group` forces another one. The excess
kurtosis of the coordinates should be that of the initialization: 0 for a
normal, -0.171 for a normal truncated at 3 sigma. A value far from it means the
decay was not a pure rescaling, as with an L2 penalty passed through Adam.

## Recipes

A recipe is a TOML file. Learning rates are absolute. Each phase runs for
`steps` steps, or for `tokens` tokens at `batch_tokens` tokens per step:

```toml
weight_decay = 0.1
batch_tokens = 4194304     # optional, for phases given in tokens

[init]                     # optional, for reading from the initialization
sigma = 0.02               # or "1/sqrt(width)" or "1/width"
truncation = 3             # optional, in units of sigma

[[phase]]
shape = "linear"           # constant, linear, cosine or sqrt
steps = 2000
start = 0
end = 3e-4

[[phase]]
shape = "cosine"
tokens = 1.4e12
start = 3e-4
end = 3e-5
```

Within a phase, the rate at step `i` follows the shape at `x = i / length`, from
`start` at `x = 0` towards `end` at `x = 1`; `length` defaults to `steps` and
lets a phase stop partway. A phase without `start` begins where the previous one
stopped. `sqrt` is the `1 - sqrt` cooldown. Logged rates can replace the
phases: `lr_file = "lr.txt"`, one rate per line. `rho` reports both
`wd * sum(lr)` and the exact `-sum ln(1 - lr * wd)`; comparisons use the exact
value. [`examples/`](examples) holds the recipes used above, with their
sources.

## Parameter precision

If parameters are held in bfloat16 (or float16) and each update is rounded to
the nearest value, a coordinate whose half-spacing towards zero `h` exceeds
the largest possible step can never move. One AdamW step is at most
`lr * (B + wd * |w|)`, where `B` is the largest `|m_hat / sqrt(v_hat)|` over any
gradient sequence, bias correction included and `eps = 0` (1.165 for betas 0.9
and 0.95, 1.698 for 0.9 and 0.98, 7.270 for 0.9 and 0.999). For `|w|` in
`[2^e, 2^(e+1))`, `h` is `2^(e-8)` in bfloat16 and `2^(e-11)` in float16, half
of that at `|w| = 2^e`. `precision` reads blocks of
rows of sampled matrices, and every vector, at two or more checkpoints of a run,
and counts the *eligible* coordinates (`T < h <= 4 T`, `T` the step bound) that
are identical to the bit from one checkpoint to the next:

```console
$ lm-training-audit precision IFM/Amber@ckpt_240 IFM/Amber@ckpt_241 IFM/Amber@ckpt_258 IFM/Amber@ckpt_259 \
    --lr 9.737e-05 9.635e-05 7.981e-05 --betas 0.9 0.95
IFM/Amber@ckpt_240  commit 8bb6d5a5b2278db30bd2c7c6b6c115439296be63  pytorch: bfloat16 x97
IFM/Amber@ckpt_241  commit fccfdc79df067ab6865d84cb8b7305ae46f64d46  pytorch: bfloat16 x97
IFM/Amber@ckpt_258  commit 0af1bd94e9dbd664454c7ebcbb3316a591be943c  pytorch: bfloat16 x97
IFM/Amber@ckpt_259  commit e6e6dd14d743dd0dc7bccf41934cb853ea6cc6b9  pytorch: bfloat16 x97

step bound 1.165 x lr, weight decay 0.1; 32 matrices x 8 rows, 65 vectors

pair      lr max   eligible  identical  fraction  verdict
1       9.74e-05     737710     737710    1.0000  lost
2       9.63e-05     737710     737710    1.0000  lost
3       7.98e-05     737710     737710    1.0000  lost

verdict: low-precision (bf16)
```

The rates are the largest of Amber's documented schedule between consecutive
checkpoints (762 steps per checkpoint). From `ckpt_260` on, Amber's checkpoints
are float32 and read `updates-kept`.

`--lr` is the largest learning rate between consecutive checkpoints, once for
all pairs or once per pair. The input embedding, the output head, buffers
such as rotary frequencies, zeros and subnormal values are left out. A float32
tensor whose values lie on the bfloat16 or float16 grid is read on that grid; a
float32 tensor off both grids is read on the bfloat16 rounding of its values,
and its coordinates change at almost every pair. Every byte range read is
hashed in the JSON output; `--cache DIR` keeps them on disk.

| Pair | Rule |
|---|---|
| `lost` | at least 99 % of the eligible coordinates are identical: updates below `h` were lost |
| `kept` | at most 50 % are identical: updates accumulated, as with float32 master weights |
| `static` | fewer than 10 % of the movable coordinates (`h <= T / 8`) changed: the same weights twice, or too few steps |
| `uninformative` | fewer than 1000 eligible or movable coordinates |
| `undetermined` | otherwise |

A run is `low-precision` with at least two `lost` pairs and no `kept` one,
`updates-kept` in the opposite case, `mixed` with two of each (as when a run
changes format partway), `undetermined` otherwise. A pair whose stored format
changes reads `format-change`. The thresholds are `RULE` in
`lm_training_audit/precision.py`; the JSON output reports them with their
version. On controlled runs, a bfloat16 export of float32 master weights keeps
up to 32 % of the eligible coordinates identical and a float16 export up to
41 %, against 100 % for parameters updated in bfloat16.

What the weights cannot tell:

- Stochastic rounding keeps small updates in expectation and reads as
  `updates-kept`, like master weights.
- A checkpoint averaged over steps, or an exponential moving average, reads
  `updates-kept` or `undetermined`.
- A step bound that is too small (wrong betas, another optimizer) makes
  coordinates eligible that could move. An upper bound on `lr` is safe: it
  only makes fewer coordinates eligible.
- A 16-bit export of master weights keeps more coordinates identical the fewer
  steps separate two checkpoints; read pairs at least 100 steps apart.

## Limits

- Reading `rho` needs an untied input embedding and decoupled weight decay
  applied to it. With tied embeddings every row receives the output gradient; without
  decay on the embedding the rows stay at their initialization (`rho_hat`
  near 0).
- It reads one number, `rho`, not the weight decay, peak rate, schedule or step
  count separately.
- Reading from the initialization needs the initial `sigma`. An error of a
  factor `c` on `sigma` shifts `rho_hat` by `ln c`.
- Weights are read from safetensors files and PyTorch zip archives
  (`torch.save` since PyTorch 1.6). Legacy pickle checkpoints are not supported.

## License

MIT. See [LICENSE](LICENSE).
