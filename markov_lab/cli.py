"""Command-line interface for markov-lab.

Subcommands: fit, stationary, nstep, simulate, entropy, hitting, generate.
Chain subcommands take their transition matrix either from a JSON file
(``--matrix``) or by fitting it from an observed sequence (``--sequence``).
Sequences are read from a file, or from stdin when the path is ``-``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings

from . import __version__
from .chain import (
    entropy_rate,
    fit,
    format_matrix_table,
    hitting_times,
    matrix_from_json,
    matrix_to_json,
    n_step_distribution,
    parse_sequence,
    simulate,
    stationary_distribution,
)
from .textgen import MarkovTextModel


def _read_text(path):
    """Read text from a file, or from stdin when path is '-' or None."""
    if path is None or path == "-":
        return sys.stdin.read()
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def _load_chain(args):
    """Return (states, matrix) from --matrix or --sequence, else error."""
    if getattr(args, "matrix", None):
        with open(args.matrix, "r", encoding="utf-8") as handle:
            return matrix_from_json(handle.read())
    if getattr(args, "sequence", None):
        text = _read_text(args.sequence)
        tokens = parse_sequence(text)
        if not tokens:
            raise ValueError("empty sequence: nothing to fit")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            states, matrix, _ = fit(tokens)
        return states, matrix
    raise ValueError("provide a transition matrix (--matrix) or a sequence (--sequence)")


def _add_chain_args(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--matrix", metavar="FILE",
                       help="JSON file with {\"states\": [...], \"matrix\": [[...]]}")
    group.add_argument("--sequence", metavar="FILE",
                       help="sequence file (one state per line, or "
                       "whitespace-separated); '-' reads stdin")


def _print_distribution(states, dist, heading, as_json, extra=None):
    if as_json:
        data = {"states": states, "distribution": dist}
        if extra:
            data.update(extra)
        print(json.dumps(data, indent=2))
        return
    print(heading)
    width = max(len(str(s)) for s in states)
    for state, value in zip(states, dist):
        print(f"  {str(state):>{width}}: {value:.6f}")


def _fail(message):
    print(f"markov-lab: error: {message}", file=sys.stderr)
    return 1


def cmd_fit(args):
    text = _read_text(args.input)
    tokens = parse_sequence(text)
    if not tokens:
        return _fail("empty input: no states found")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        states, matrix, counts = fit(tokens, alpha=args.alpha)
    for warning in caught:
        print(f"markov-lab: warning: {warning.message}", file=sys.stderr)
    if args.json:
        print(matrix_to_json(states, matrix, extra={"counts": counts}))
    else:
        print(format_matrix_table(states, matrix))
    return 0


def cmd_stationary(args):
    states, matrix = _load_chain(args)
    dist, converged, iterations = stationary_distribution(
        matrix, tol=args.tol, max_iter=args.max_iter
    )
    if args.json:
        print(json.dumps({
            "states": states,
            "stationary": dist,
            "converged": converged,
            "iterations": iterations,
        }, indent=2))
        return 0
    status = "converged" if converged else "did NOT converge"
    print(f"Stationary distribution ({status} in {iterations} iteration(s), "
          f"tol={args.tol:g}):")
    width = max(len(str(s)) for s in states)
    for state, value in zip(states, dist):
        print(f"  {str(state):>{width}}: {value:.6f}")
    if not converged:
        print("markov-lab: warning: the chain may have several closed classes; "
              "the stationary distribution is not unique", file=sys.stderr)
    return 0


def cmd_nstep(args):
    states, matrix = _load_chain(args)
    if args.dist is not None:
        try:
            initial = [float(v) for v in args.dist.split(",")]
        except ValueError:
            return _fail("--dist must be comma-separated numbers")
        if len(initial) != len(states):
            return _fail(f"--dist has {len(initial)} values but the chain "
                         f"has {len(states)} states")
        label = f"distribution {args.dist}"
    else:
        if args.start not in states:
            return _fail(f"unknown start state: {args.start!r}")
        initial = [1.0 if s == args.start else 0.0 for s in states]
        label = f"from {args.start}"
    dist = n_step_distribution(matrix, initial, args.steps)
    _print_distribution(
        states, dist,
        f"Distribution after {args.steps} step(s) {label}:",
        args.json, extra={"steps": args.steps},
    )
    return 0


def cmd_simulate(args):
    states, matrix = _load_chain(args)
    if args.start not in states:
        return _fail(f"unknown start state: {args.start!r}")
    walk = simulate(matrix, states, args.start, args.steps, seed=args.seed)
    print(" ".join(str(s) for s in walk))
    return 0


def cmd_entropy(args):
    states, matrix = _load_chain(args)
    rate = entropy_rate(matrix)
    if args.json:
        print(json.dumps({"entropy_rate_bits": rate}, indent=2))
        return 0
    print(f"Entropy rate: {rate:.6f} bits/step")
    return 0


def cmd_hitting(args):
    states, matrix = _load_chain(args)
    if args.target not in states:
        return _fail(f"unknown target state: {args.target!r}")
    times = hitting_times(matrix, states, args.target)
    if args.json:
        print(json.dumps({
            "target": args.target,
            "hitting_times": {s: (None if math.isinf(v) else v)
                              for s, v in times.items()},
        }, indent=2))
        return 0
    print(f"Expected hitting time to {args.target!r} (steps):")
    width = max(len(str(s)) for s in states)
    for state in states:
        value = times[state]
        rendered = "inf" if math.isinf(value) else f"{value:.6f}"
        print(f"  {str(state):>{width}}: {rendered}")
    return 0


def cmd_generate(args):
    text = _read_text(args.file)
    if not text.strip():
        return _fail("empty input: nothing to train on")
    model = MarkovTextModel(order=args.order, level=args.level)
    model.train(text)
    print(model.generate_text(args.tokens, seed=args.seed, start=args.start))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="markov-lab",
        description="Markov chain analysis, simulation and text generation. "
                    "Pure Python standard library, zero dependencies.",
    )
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p_fit = sub.add_parser("fit", help="estimate a transition matrix from a sequence")
    p_fit.add_argument("input", nargs="?", default="-",
                       help="sequence file (default: stdin)")
    p_fit.add_argument("--alpha", type=float, default=0.0,
                       help="Laplace smoothing count (default: 0)")
    p_fit.add_argument("--json", action="store_true", help="output JSON")
    p_fit.set_defaults(func=cmd_fit)

    p_stat = sub.add_parser("stationary", help="stationary distribution (power iteration)")
    _add_chain_args(p_stat)
    p_stat.add_argument("--tol", type=float, default=1e-12, help="convergence tolerance")
    p_stat.add_argument("--max-iter", type=int, default=10000,
                        help="maximum power-iteration steps")
    p_stat.add_argument("--json", action="store_true", help="output JSON")
    p_stat.set_defaults(func=cmd_stationary)

    p_nstep = sub.add_parser("nstep", help="n-step distribution from a start state")
    _add_chain_args(p_nstep)
    p_nstep.add_argument("--start", help="starting state (delta distribution)")
    p_nstep.add_argument("--dist", help="initial distribution as comma-separated "
                         "probabilities, e.g. 0.5,0.5")
    p_nstep.add_argument("--steps", type=int, required=True, help="number of steps")
    p_nstep.add_argument("--json", action="store_true", help="output JSON")
    p_nstep.set_defaults(func=cmd_nstep)

    p_sim = sub.add_parser("simulate", help="simulate a random walk")
    _add_chain_args(p_sim)
    p_sim.add_argument("--start", required=True, help="starting state")
    p_sim.add_argument("--steps", type=int, required=True, help="number of steps")
    p_sim.add_argument("--seed", type=int, default=None, help="random seed")
    p_sim.set_defaults(func=cmd_simulate)

    p_ent = sub.add_parser("entropy", help="entropy rate of the chain (bits/step)")
    _add_chain_args(p_ent)
    p_ent.add_argument("--json", action="store_true", help="output JSON")
    p_ent.set_defaults(func=cmd_entropy)

    p_hit = sub.add_parser("hitting", help="expected hitting time to a target state")
    _add_chain_args(p_hit)
    p_hit.add_argument("--target", required=True, help="target state")
    p_hit.add_argument("--json", action="store_true", help="output JSON")
    p_hit.set_defaults(func=cmd_hitting)

    p_gen = sub.add_parser("generate", help="generate text with a k-order Markov model")
    p_gen.add_argument("--file", default="-", help="training text file (default: stdin)")
    p_gen.add_argument("--order", type=int, default=1, help="Markov order (default: 1)")
    p_gen.add_argument("--level", choices=["word", "char"], default="word",
                       help="token level (default: word)")
    p_gen.add_argument("--tokens", type=int, default=50, help="tokens to generate")
    p_gen.add_argument("--seed", type=int, default=None, help="random seed")
    p_gen.add_argument("--start", default=None, help="starting text (seed context)")
    p_gen.set_defaults(func=cmd_generate)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except ValueError as exc:
        return _fail(str(exc))
    except OSError as exc:
        return _fail(str(exc))
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
