"""markov-lab — Markov chain analysis and simulation, zero dependencies."""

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
    solve_linear,
    stationary_distribution,
)
from .textgen import MarkovTextModel, tokenize, train_text

__version__ = "0.1.0"

__all__ = [
    "MarkovTextModel",
    "entropy_rate",
    "fit",
    "format_matrix_table",
    "hitting_times",
    "matrix_from_json",
    "matrix_to_json",
    "n_step_distribution",
    "parse_sequence",
    "simulate",
    "solve_linear",
    "stationary_distribution",
    "tokenize",
    "train_text",
    "__version__",
]
