# markov-lab

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Dependencies: none](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](pyproject.toml)

**markov-lab** is a zero-dependency Markov chain analysis and simulation
toolkit for the command line. Fit a transition matrix from an observed
sequence, find its stationary distribution, measure its entropy rate,
compute expected hitting times, simulate walks, and generate text with a
k-order Markov model — all with the Python standard library only.

## Features

- **`fit`** — estimate a transition matrix from a sequence file (one state
  per line, or whitespace-separated tokens), with optional Laplace smoothing
  (`--alpha`)
- **`stationary`** — stationary distribution by power iteration, with
  convergence reporting (`--tol`, `--max-iter`)
- **`nstep`** — n-step distribution from a starting state or distribution
- **`simulate`** — seeded, reproducible random walks
- **`entropy`** — entropy rate of the chain in bits per step
- **`hitting`** — expected hitting time to a target state, solved with
  pure-Python Gaussian elimination (unreachable states report `inf`,
  never a crash)
- **`generate`** — word-level or character-level k-order Markov text
  generation from a text file or stdin
- `--json` output for every analysis command, so results pipe cleanly into
  other tools
- Careful edge cases: absorbing states, states never seen as a transition
  source, empty input, single-state chains, disconnected states (warn,
  don't crash)

## Installation

Requires Python 3.9 or newer. No third-party dependencies.

```bash
pip install git+https://github.com/zhengas2o3/markov-lab.git
```

Or clone and install from source:

```bash
git clone https://github.com/zhengas2o3/markov-lab.git
cd markov-lab
pip install .
```

## Quickstart

The repository ships a small example sequence, `examples/weather.txt`:

```text
sunny sunny rainy sunny cloudy rainy rainy sunny sunny rainy cloudy sunny sunny rainy sunny
```

Fit a transition matrix from it:

```bash
$ markov-lab fit examples/weather.txt
           sunny   rainy  cloudy
 sunny     0.429   0.429   0.143
 rainy     0.600   0.200   0.200
cloudy     0.500   0.500   0.000
```

Find the long-run (stationary) distribution:

```bash
$ markov-lab stationary --sequence examples/weather.txt
Stationary distribution (converged in 21 iteration(s), tol=1e-12):
   sunny: 0.500000
   rainy: 0.357143
  cloudy: 0.142857
```

In the long run, half the days are sunny — which matches the raw counts
(7 sunny out of 15 observations is 0.467, and the chain's memory pulls the
equilibrium to exactly 0.5).

Measure how unpredictable the weather is, and how long it takes to see rain:

```bash
$ markov-lab entropy --sequence examples/weather.txt
Entropy rate: 1.356890 bits/step

$ markov-lab hitting --sequence examples/weather.txt --target rainy
Expected hitting time to 'rainy' (steps):
   sunny: 2.285714
   rainy: 0.000000
  cloudy: 2.142857
```

Look three steps ahead from a sunny day, or simulate a ten-day forecast
(the `--seed` makes the walk reproducible):

```bash
$ markov-lab nstep --sequence examples/weather.txt --start sunny --steps 3
Distribution after 3 step(s) from sunny:
   sunny: 0.497493
   rainy: 0.361166
  cloudy: 0.141341

$ markov-lab simulate --sequence examples/weather.txt --start sunny --steps 10 --seed 42
sunny rainy sunny sunny sunny rainy rainy cloudy sunny sunny sunny
```

Generate text with a second-order word-level Markov model trained on
`examples/sample.txt`:

```bash
$ markov-lab generate --file examples/sample.txt --order 2 --tokens 20 --seed 42
The quick brown fox jumps over the lazy dog. The dog barks at the fox. The fox runs through the
```

### Machine-readable output

Every analysis command accepts `--json`. For example:

```bash
$ markov-lab fit examples/weather.txt --json
{
  "states": [
    "sunny",
    "rainy",
    "cloudy"
  ],
  "matrix": [
    [
      0.42857142857142855,
      0.42857142857142855,
      0.14285714285714285
    ],
    [
      0.6,
      0.2,
      0.2
    ],
    [
      0.5,
      0.5,
      0.0
    ]
  ],
  "counts": [
    [
      3.0,
      3.0,
      1.0
    ],
    [
      3.0,
      1.0,
      1.0
    ],
    [
      1.0,
      1.0,
      0.0
    ]
  ]
}
```

A fitted matrix can be saved and reused: `markov-lab fit seq.txt --json >
matrix.json`, then `markov-lab stationary --matrix matrix.json` (and
likewise for `nstep`, `simulate`, `entropy`, `hitting`).

## Project Structure

```text
markov-lab/
├── markov_lab/
│   ├── __init__.py      # public API, __version__
│   ├── __main__.py      # `python -m markov_lab`
│   ├── chain.py         # fit, stationary, n-step, simulate, entropy,
│   │                    # hitting times (Gaussian elimination), I/O helpers
│   ├── textgen.py       # k-order Markov text model (word / char level)
│   └── cli.py           # argparse CLI, `markov-lab` entry point
├── tests/
│   ├── test_chain.py    # hand-checked reference values (stationary [5/6,
│   │                    # 1/6], hitting times, entropy rates, ...)
│   ├── test_textgen.py  # model training and generation
│   └── test_cli.py      # end-to-end subprocess tests of every subcommand
├── examples/
│   ├── weather.txt      # sample state sequence
│   └── sample.txt       # sample training text
├── pyproject.toml
├── LICENSE              # MIT
└── README.md
```

## Testing

```bash
python3 -m unittest discover -s tests -v
```

89 tests, covering hand-checked maths (a 2-state chain
`[[0.9, 0.1], [0.5, 0.5]]` has stationary distribution `[5/6, 1/6]`; a
deterministic cycle has entropy rate 0; hitting times verified by solving
the linear system by hand), seeded-simulation reproducibility, edge cases
(empty input, single-state and disconnected chains, unreachable targets),
and end-to-end CLI runs.

## Roadmap

- Mean first-passage times and commute times between arbitrary state pairs
- Absorbing-chain analysis: absorption probabilities and time to absorption
- Model comparison: order selection for text models (AIC/BIC) and
  cross-validated log-likelihood
- Visualisation: transition-graph export (DOT format) and matrix heatmaps
- Hidden Markov model basics: forward algorithm and Viterbi decoding
- Performance: sparse-matrix support for large state spaces

## License

MIT — see [LICENSE](LICENSE).
