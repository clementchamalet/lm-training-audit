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

## Limits

- The floor needs an untied input embedding and decoupled weight decay applied
  to it. With tied embeddings every row receives the output gradient; without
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
