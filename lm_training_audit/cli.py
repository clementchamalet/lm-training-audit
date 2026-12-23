"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error

from . import __version__, audit, decay, hub, precision, recipe, tensors

DTYPE_NAMES = {"<f8": "float64", "<f4": "float32", "<f2": "float16", "bf16": "bfloat16"}


def _fmt(x: float, digits: int = 4) -> str:
    return "-" if math.isnan(x) else f"{x:.{digits}g}"


def _print_checkpoint(c: audit.Checkpoint) -> None:
    e = c.embedding
    print(f"{c.name}  commit {c.commit or '-'}")
    print(f"embedding {e.key} in {e.filename}: {e.vocab} x {e.width}, {DTYPE_NAMES[e.dtype]}")
    if c.tied:
        print("tied input and output embeddings: every row receives the output gradient, no rho to read")
        return
    if not c.groups:
        print("no candidate rows")
        return
    print(f"\n{'group':<14}{'rows':>6}{'verdict':>14}{'median norm':>14}{'spread/chi':>12}{'kurtosis':>10}")
    for g in c.groups:
        print(
            f"{g.name:<14}{g.rows:>6}{g.verdict:>14}{_fmt(g.median_norm):>14}"
            f"{_fmt(g.spread_over_chi, 3):>12}{_fmt(g.excess_kurtosis, 2):>10}"
        )


def _print_readings(readings: list[dict]) -> None:
    compared = any("comparison" in r for r in readings)
    header = f"\n{'group':<14}{'rows':>6}{'rho_hat':>13}{'stderr':>10}"
    if compared:
        header += f"{'rho':>13}{'diff':>11}{'verdict':>10}{'sigma x':>9}"
    print(header)
    for r in readings:
        line = f"{r['group']:<14}{r['rows']:>6}{r['rho_hat']:>13.6f}{_fmt(r['stderr'], 2):>10}"
        if compared:
            c = r["comparison"]
            line += f"{c['rho']:>13.6f}{c['difference']:>+11.4f}{c['verdict']:>10}{c['sigma_factor']:>9.4f}"
        print(line)
    if not readings:
        print("no readable group")


def cmd_screen(args) -> dict:
    c = audit.open_checkpoint(hub.source(args.model), unreachable=args.unreachable)
    if not args.json:
        _print_checkpoint(c)
    return c.summary()


def cmd_read(args) -> dict:
    rec = recipe.load(args.recipe) if args.recipe else None
    c = audit.open_checkpoint(hub.source(args.model), unreachable=args.unreachable)
    out = c.summary()
    if not args.json:
        _print_checkpoint(c)
    if c.tied:
        return out
    if args.reference:
        ref = audit.open_checkpoint(hub.source(args.reference))
        readings = audit.read_reference(c, ref, args.align_tol, args.all_rows)
        out["reference"] = {"model": ref.name, "commit": ref.commit}
    else:
        sigma = args.sigma if args.sigma is not None else rec and rec.init_sigma(c.embedding.width)
        truncation = args.truncation if args.truncation is not None else rec and rec.truncation
        if sigma is None:
            raise ValueError("give --sigma, an [init] sigma in the recipe, or --reference")
        readings = audit.read_init(c, sigma, truncation, args.group)
        n0 = decay.initial_norm(sigma, c.embedding.width, truncation)
        out["init"] = {"sigma": sigma, "truncation": truncation, "initial_norm": n0}
    rho = rec.rho() if rec else None
    out["readings"] = [{"group": name, **r.to_dict()} for name, r in readings.items()]
    if rho:
        out["recipe"] = rho
        for row, r in zip(out["readings"], readings.values()):
            row["comparison"] = decay.compare(r, rho["rho_exact"], args.tolerance)
    if not args.json:
        if rho:
            print(
                f"\nrecipe: {rho['steps']} steps, wd * sum(lr) = {rho['rho']:.6g}, exact rho = {rho['rho_exact']:.6g}"
            )
        _print_readings(out["readings"])
    return out


def cmd_compare(args) -> dict:
    a = audit.open_checkpoint(hub.source(args.a))
    b = audit.open_checkpoint(hub.source(args.b))
    result = audit.relate(a, b)
    if not args.json:
        print(f"a = {a.name}  commit {a.commit or '-'}\nb = {b.name}  commit {b.commit or '-'}\n")
        for name, r in result.items():
            print(f"{name}: {r['rows']} rows, median cos {r['median_cos']:.6f}, draw {r['draw']}")
            if "descent" in r:
                print(f"  decay from a to b {r['decay_a_to_b']:+.6f}: {r['descent']}")
        if not result:
            print("no readable group shared by both checkpoints")
    return {"a": a.summary(), "b": b.summary(), "groups": result}


def cmd_precision(args) -> dict:
    if args.cache:
        hub.CACHE_DIR = hub.Path(args.cache)
    if len(args.models) < 2:
        raise ValueError("give at least two checkpoints of the same run, in training order")
    bound = args.step_bound if args.step_bound is not None else None
    if bound is None:
        if not args.betas:
            raise ValueError("give --betas BETA1 BETA2 (Adam) or --step-bound")
        bound = precision.adam_step_bound(*args.betas)
    lrs = precision.lr_list(args.lr, len(args.models) - 1)
    checkpoints, indexes = [], []
    for m in args.models:
        src = hub.source(m)
        fmt, index = tensors.tensor_index(src, args.format)
        checkpoints.append({"model": src.name, "commit": src.commit, "format": fmt})
        indexes.append(index)
    shapes = {k: t.shape for k, t in indexes[0].items()}
    skip = {k for k in shapes if tensors.is_embedding_or_head(k) or tensors.is_buffer(k)}
    where = precision.plan(shapes, skip, args.matrices, args.rows, args.seed)
    samples = []
    for c, index in zip(checkpoints, indexes):
        missing = [k for k in where if k not in index or index[k].shape != shapes[k]]
        if missing:
            raise KeyError(f"{c['model']}: {len(missing)} sampled tensors missing or reshaped, e.g. {missing[0]}")
        s = precision.read_samples(index, where, workers=args.workers)
        samples.append(s)
        dtypes: dict[str, int] = {}
        for x in s:
            dtypes[x.dtype] = dtypes.get(x.dtype, 0) + 1
        c["dtypes"] = {DTYPE_NAMES[k]: v for k, v in dtypes.items()}
        c["tensors"] = {x.key: x.where for x in s}
    pairs = []
    for i, lr in enumerate(lrs):
        p = precision.compare_pair(samples[i], samples[i + 1], lr, bound, args.weight_decay)
        p.update(a=checkpoints[i]["model"], b=checkpoints[i + 1]["model"])
        pairs.append(p)
    verdict = precision.run_verdict(pairs)
    out = {
        "checkpoints": checkpoints,
        "step_bound": bound,
        "weight_decay": args.weight_decay,
        "sample": {
            "matrices": sum(1 for k in where if len(shapes[k]) == 2),
            "vectors": sum(1 for k in where if len(shapes[k]) == 1),
            "rows": args.rows,
            "seed": args.seed,
        },
        "pairs": pairs,
        **verdict,
    }
    if not args.json:
        for c in checkpoints:
            dt = ", ".join(f"{k} x{v}" for k, v in c["dtypes"].items())
            print(f"{c['model']}  commit {c['commit'] or '-'}  {c['format']}: {dt}")
        print(
            f"\nstep bound {bound:.4g} x lr, weight decay {args.weight_decay:g}; "
            f"{out['sample']['matrices']} matrices x {args.rows} rows, {out['sample']['vectors']} vectors\n"
        )
        print(f"{'pair':<6}{'lr max':>10}{'eligible':>11}{'identical':>11}{'fraction':>10}  verdict")
        for i, p in enumerate(pairs):
            f = "-" if p["fraction_identical"] is None else f"{p['fraction_identical']:.4f}"
            print(f"{i + 1:<6}{p['lr_max']:>10.3g}{p['eligible']:>11}{p['identical']:>11}{f:>10}  {p['verdict']}")
        print(f"\nverdict: {verdict['verdict']}" + (f" ({', '.join(verdict['grids'])})" if verdict["grids"] else ""))
    return out


def cmd_rho(args) -> dict:
    rho = recipe.load(args.recipe).rho()
    if not args.json:
        print(f"steps {rho['steps']}\nsum(lr) {rho['sum_lr']:.8g}")
        print(f"wd * sum(lr) {rho['rho']:.8g}\nexact rho {rho['rho_exact']:.8g}")
    return rho


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lm-training-audit", description="Check the training recipe of a language model against its weights."
    )
    p.add_argument("--version", action="version", version=f"lm-training-audit {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    model_help = "org/name, org/name@revision or a local directory"
    unreachable_help = "also screen tokens that no text encodes to (needs tokenizers)"

    q = sub.add_parser("screen", help="find the rows without gradient and screen each group")
    q.add_argument("model", help=model_help)
    q.add_argument("--unreachable", action="store_true", help=unreachable_help)
    q.set_defaults(func=cmd_screen)

    q = sub.add_parser("read", help="read rho from the weights and compare it with a recipe")
    q.add_argument("model", help=model_help)
    q.add_argument("--recipe", help="TOML recipe")
    q.add_argument("--sigma", type=float, help="standard deviation of the embedding at initialization")
    q.add_argument("--truncation", type=float, help="truncation of the initial normal, in units of sigma")
    q.add_argument("--reference", help="earlier checkpoint of the same run, e.g. org/name@step0")
    q.add_argument("--align-tol", type=float, default=1e-4, help="max 1 - cos to the reference (default 1e-4)")
    q.add_argument("--all-rows", action="store_true", help="with --reference, scan every row of the embedding")
    q.add_argument("--group", action="append", help="read this group even if not readable (repeatable)")
    q.add_argument("--tolerance", type=float, help="error on rho under which the release matches")
    q.add_argument("--unreachable", action="store_true", help=unreachable_help)
    q.set_defaults(func=cmd_read)

    q = sub.add_parser("compare", help="tell whether two releases share a random draw")
    q.add_argument("a", help=model_help)
    q.add_argument("b", help=model_help)
    q.set_defaults(func=cmd_compare)

    q = sub.add_parser("precision", help="tell whether parameters were updated in 16 bits without master weights")
    q.add_argument("models", nargs="+", help=f"two or more checkpoints of one run, in training order ({model_help})")
    q.add_argument(
        "--lr",
        type=float,
        nargs="+",
        required=True,
        help="largest learning rate between consecutive checkpoints: one value, or one per pair",
    )
    q.add_argument("--betas", type=float, nargs=2, metavar=("BETA1", "BETA2"), help="Adam betas")
    q.add_argument("--step-bound", type=float, help="largest step in units of lr, instead of --betas")
    q.add_argument("--weight-decay", type=float, default=0.1, help="decoupled weight decay (default 0.1)")
    q.add_argument("--matrices", type=int, default=32, help="matrices sampled (default 32)")
    q.add_argument("--rows", type=int, default=8, help="consecutive rows read per matrix (default 8)")
    q.add_argument("--seed", type=int, default=0, help="seed of the sample (default 0)")
    q.add_argument("--workers", type=int, default=8, help="blocks read at once (default 8)")
    q.add_argument(
        "--format",
        choices=("pytorch", "safetensors"),
        default="pytorch",
        help="format read when a checkpoint has both (default pytorch, often the original)",
    )
    q.add_argument("--cache", help="directory caching the byte ranges read from the Hub")
    q.set_defaults(func=cmd_precision)

    q = sub.add_parser("rho", help="compute rho from a recipe")
    q.add_argument("recipe", help="TOML recipe")
    q.set_defaults(func=cmd_rho)

    for command in sub.choices.values():
        command.add_argument("--json", action="store_true", help="print JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        out = args.func(args)
    except (FileNotFoundError, PermissionError, KeyError, ValueError, urllib.error.URLError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(out, indent=2))
    return 0
