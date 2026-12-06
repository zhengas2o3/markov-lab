"""Core Markov chain analysis.

Everything here uses only the Python standard library.  A chain is
represented as a pair ``(states, matrix)`` where ``states`` is a list of
hashable state labels and ``matrix`` is a list of rows of transition
probabilities, ``matrix[i][j] == P(states[i] -> states[j])``.  Rows sum
to 1.
"""

from __future__ import annotations

import json
import math
import random
import warnings

__all__ = [
    "parse_sequence",
    "fit",
    "stationary_distribution",
    "n_step_distribution",
    "simulate",
    "entropy_rate",
    "hitting_times",
    "solve_linear",
    "matrix_from_json",
    "matrix_to_json",
    "format_matrix_table",
]


def parse_sequence(text):
    """Split raw text into a list of state tokens.

    One state per line and whitespace-separated tokens are both accepted:
    splitting on any whitespace covers both layouts.
    """
    return text.split()


def fit(sequence, alpha=0.0, states=None):
    """Estimate a transition matrix from an observed sequence.

    ``sequence`` is an iterable of state labels.  ``alpha`` is an optional
    Laplace (add-alpha) smoothing count applied to every transition.
    ``states`` optionally fixes the state set and its order; otherwise the
    states are taken in order of first appearance.

    Returns ``(states, matrix, counts)`` where ``counts`` is the raw
    transition-count matrix.

    A state that is never observed as the *source* of a transition (e.g.
    it only appears as the final observation) has no data for its row, so
    its row is set to uniform over all states and a warning is issued.
    """
    seq = list(sequence)
    if not seq:
        raise ValueError("cannot fit a chain from an empty sequence")
    if alpha < 0:
        raise ValueError("alpha must be >= 0")

    if states is None:
        states = []
        for state in seq:
            if state not in states:
                states.append(state)
    else:
        states = list(states)
    index = {state: i for i, state in enumerate(states)}
    n = len(states)

    unknown = [s for s in seq if s not in index]
    if unknown:
        raise ValueError(f"sequence contains unknown state(s): {sorted(set(unknown))}")

    counts = [[0.0] * n for _ in range(n)]
    for current, nxt in zip(seq, seq[1:]):
        counts[index[current]][index[nxt]] += 1.0

    matrix = []
    for i, row in enumerate(counts):
        total = sum(row) + alpha * n
        if total == 0:
            warnings.warn(
                f"state {states[i]!r} was never observed as a transition "
                "source; using a uniform row",
                UserWarning,
                stacklevel=2,
            )
            matrix.append([1.0 / n] * n)
        else:
            matrix.append([(c + alpha) / total for c in row])
    return states, matrix, counts


def _check_matrix(matrix):
    if not matrix or not matrix[0]:
        raise ValueError("transition matrix must be non-empty")
    n = len(matrix)
    for row in matrix:
        if len(row) != n:
            raise ValueError("transition matrix must be square")
        if any(p < 0 for p in row):
            raise ValueError("transition probabilities must be >= 0")


def stationary_distribution(matrix, tol=1e-12, max_iter=10000):
    """Stationary distribution by power iteration.

    Returns ``(distribution, converged, iterations)``.  For a chain with
    several closed classes (e.g. disconnected or absorbing states) the
    stationary distribution is not unique; power iteration still returns
    a valid stationary distribution but a warning is issued when it does
    not converge within ``max_iter`` steps.
    """
    _check_matrix(matrix)
    n = len(matrix)
    pi = [1.0 / n] * n
    for iteration in range(1, max_iter + 1):
        new = [0.0] * n
        for i in range(n):
            if pi[i] == 0.0:
                continue
            row = matrix[i]
            for j in range(n):
                new[j] += pi[i] * row[j]
        total = sum(new)
        if total <= 0:
            raise ValueError("transition matrix has a zero row; cannot normalise")
        new = [v / total for v in new]
        delta = max(abs(new[j] - pi[j]) for j in range(n))
        pi = new
        if delta < tol:
            return pi, True, iteration
    warnings.warn(
        "power iteration did not converge within "
        f"{max_iter} iterations; the chain may have several closed "
        "classes, so the stationary distribution is not unique",
        UserWarning,
        stacklevel=2,
    )
    return pi, False, max_iter


def n_step_distribution(matrix, initial, steps):
    """Distribution after ``steps`` transitions from ``initial``.

    ``initial`` is a list of probabilities aligned with the matrix rows
    (it is normalised if needed).  ``steps`` must be >= 0.
    """
    _check_matrix(matrix)
    n = len(matrix)
    if len(initial) != n:
        raise ValueError("initial distribution length does not match the matrix")
    if steps < 0:
        raise ValueError("steps must be >= 0")
    total = sum(initial)
    if total <= 0:
        raise ValueError("initial distribution must sum to a positive value")
    dist = [v / total for v in initial]
    for _ in range(steps):
        nxt = [0.0] * n
        for i in range(n):
            if dist[i] == 0.0:
                continue
            row = matrix[i]
            for j in range(n):
                nxt[j] += dist[i] * row[j]
        dist = nxt
    return dist


def simulate(matrix, states, start, steps, seed=None):
    """Simulate a walk of ``steps`` transitions starting from ``start``.

    Returns the list of visited states, including the start state, so the
    result has ``steps + 1`` entries.  The walk is reproducible when
    ``seed`` is given.  A row that sums to zero (a degenerate row) is
    treated as "stay in place" instead of crashing.
    """
    _check_matrix(matrix)
    if start not in states:
        raise ValueError(f"unknown start state: {start!r}")
    if steps < 0:
        raise ValueError("steps must be >= 0")
    rng = random.Random(seed)
    index = {s: i for i, s in enumerate(states)}
    walk = [start]
    current = index[start]
    for _ in range(steps):
        row = matrix[current]
        total = sum(row)
        if total <= 0:
            nxt = current  # degenerate row: stay put
        else:
            r = rng.random() * total
            acc = 0.0
            nxt = len(row) - 1
            for j, p in enumerate(row):
                acc += p
                if r < acc:
                    nxt = j
                    break
        walk.append(states[nxt])
        current = nxt
    return walk


def entropy_rate(matrix, stationary=None):
    """Entropy rate of the chain in bits per step.

    ``H = -sum_i pi_i * sum_j p_ij * log2(p_ij)`` where ``pi`` is the
    stationary distribution (computed by power iteration when not given).
    A deterministic chain has entropy rate 0.
    """
    _check_matrix(matrix)
    if stationary is None:
        stationary, _, _ = stationary_distribution(matrix)
    rate = 0.0
    for pi_i, row in zip(stationary, matrix):
        if pi_i == 0.0:
            continue
        for p in row:
            if p > 0:
                rate -= pi_i * p * math.log2(p)
    return rate


def _reachable_to_target(matrix, target):
    """States from which ``target`` can be reached (including target)."""
    n = len(matrix)
    # Reverse graph: predecessors of each state.
    predecessors = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if matrix[i][j] > 0:
                predecessors[j].append(i)
    seen = {target}
    stack = [target]
    while stack:
        node = stack.pop()
        for pred in predecessors[node]:
            if pred not in seen:
                seen.add(pred)
                stack.append(pred)
    return seen


def solve_linear(a, b):
    """Solve ``a x = b`` by Gaussian elimination with partial pivoting.

    Pure Python; raises ``ValueError`` when the system is singular.
    """
    n = len(a)
    if n == 0:
        return []
    if len(b) != n or any(len(row) != n for row in a):
        raise ValueError("incompatible system dimensions")
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular linear system")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def hitting_times(matrix, states, target):
    """Expected number of steps to first reach ``target`` from each state.

    Solves the linear system ``h_i = 1 + sum_j p_ij h_j`` for all states
    except the target, where ``h_target = 0``.  States from which the
    target can never be reached get ``math.inf`` instead of crashing the
    solve.  Returns a dict ``{state: expected steps}``.
    """
    _check_matrix(matrix)
    if target not in states:
        raise ValueError(f"unknown target state: {target!r}")
    n = len(states)
    index = {s: i for i, s in enumerate(states)}
    t = index[target]

    reachable = _reachable_to_target(matrix, t)
    result = {}
    for i, state in enumerate(states):
        if i == t:
            result[state] = 0.0
        elif i not in reachable:
            result[state] = math.inf

    unknowns = [i for i in range(n) if i != t and i in reachable]
    if unknowns:
        # A state with a positive-probability transition to a state that
        # can never reach the target has infinite expected hitting time,
        # because the walk can get stuck there forever.
        doomed = set()
        for i in unknowns:
            for j in range(n):
                if matrix[i][j] > 0 and j not in reachable:
                    doomed.add(i)
                    break
        # Propagate doom backwards within the unknown set: any state that
        # can reach a doomed state is doomed too.
        changed = True
        while changed:
            changed = False
            for i in unknowns:
                if i in doomed:
                    continue
                if any(matrix[i][j] > 0 and j in doomed for j in range(n)):
                    doomed.add(i)
                    changed = True
        keep = [i for i in unknowns if i not in doomed]
        for i in doomed:
            result[states[i]] = math.inf
        if keep:
            pos = {state: k for k, state in enumerate(keep)}
            size = len(keep)
            a = [[0.0] * size for _ in range(size)]
            b = [1.0] * size
            for k, i in enumerate(keep):
                a[k][k] = 1.0
                for j in keep:
                    a[k][pos[j]] -= matrix[i][j]
            try:
                solved = solve_linear(a, b)
            except ValueError:
                for i in keep:
                    result[states[i]] = math.inf
            else:
                for k, i in enumerate(keep):
                    result[states[i]] = solved[k]
    return result


def matrix_from_json(text):
    """Parse ``{"states": [...], "matrix": [[...]]}`` into (states, matrix)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON matrix file: {exc}") from exc
    if not isinstance(data, dict) or "states" not in data or "matrix" not in data:
        raise ValueError("matrix JSON must contain 'states' and 'matrix'")
    states = list(data["states"])
    matrix = [[float(v) for v in row] for row in data["matrix"]]
    if len(matrix) != len(states):
        raise ValueError("matrix row count does not match the number of states")
    _check_matrix(matrix)
    return states, matrix


def matrix_to_json(states, matrix, extra=None):
    """Serialise (states, matrix) as indented JSON, plus any extra fields."""
    data = {"states": list(states), "matrix": matrix}
    if extra:
        data.update(extra)
    return json.dumps(data, indent=2)


def format_matrix_table(states, matrix):
    """Render the transition matrix as an aligned plain-text table."""
    width = max([len(str(s)) for s in states] + [5])
    cell = width + 2
    lines = []
    lines.append(" " * width + "  " + "".join(f"{str(s):>{cell}}" for s in states))
    for state, row in zip(states, matrix):
        lines.append(
            f"{str(state):>{width}}  " + "".join(f"{v:>{cell}.3f}" for v in row)
        )
    return "\n".join(lines)
