"""Unit tests for markov_lab.chain.

Reference values below were worked out by hand, not copied from the
implementation, so they genuinely check the maths.
"""

import math
import unittest
import warnings

from markov_lab.chain import (
    entropy_rate,
    fit,
    format_matrix_table,
    hitting_times,
    matrix_from_json,
    n_step_distribution,
    parse_sequence,
    simulate,
    solve_linear,
    stationary_distribution,
)

# The running example: P = [[0.9, 0.1], [0.5, 0.5]].
# Stationary: pi0 = 0.9*pi0 + 0.5*pi1, pi0 + pi1 = 1  =>  pi = [5/6, 1/6].
TWO_STATE = [[0.9, 0.1], [0.5, 0.5]]
TWO_STATE_STATES = ["A", "B"]


class TestParseSequence(unittest.TestCase):
    def test_one_per_line(self):
        self.assertEqual(parse_sequence("A\nB\nA\n"), ["A", "B", "A"])

    def test_whitespace_separated(self):
        self.assertEqual(parse_sequence("A B  A\tC"), ["A", "B", "A", "C"])

    def test_empty(self):
        self.assertEqual(parse_sequence("  \n "), [])


class TestFit(unittest.TestCase):
    def test_counts_hand_checked(self):
        # Pairs: (A,A), (A,B), (B,A), (A,B), (B,B), (B,A)
        #   => A->A once, A->B twice, B->A twice, B->B once.
        states, matrix, counts = fit(["A", "A", "B", "A", "B", "B", "A"])
        self.assertEqual(states, ["A", "B"])
        self.assertEqual(counts, [[1.0, 2.0], [2.0, 1.0]])
        self.assertAlmostEqual(matrix[0][0], 1 / 3)
        self.assertAlmostEqual(matrix[0][1], 2 / 3)
        self.assertAlmostEqual(matrix[1][0], 2 / 3)
        self.assertAlmostEqual(matrix[1][1], 1 / 3)

    def test_rows_sum_to_one(self):
        _, matrix, _ = fit("sunny rainy sunny sunny cloudy rainy".split())
        for row in matrix:
            self.assertAlmostEqual(sum(row), 1.0)

    def test_laplace_smoothing(self):
        # Same sequence as above, alpha=1:
        # A row counts [1,2] -> [2,3]/5; B row counts [2,1] -> [3,2]/5.
        _, matrix, _ = fit(["A", "A", "B", "A", "B", "B", "A"], alpha=1.0)
        self.assertAlmostEqual(matrix[0][0], 0.4)
        self.assertAlmostEqual(matrix[0][1], 0.6)
        self.assertAlmostEqual(matrix[1][0], 0.6)
        self.assertAlmostEqual(matrix[1][1], 0.4)

    def test_empty_sequence_raises(self):
        with self.assertRaises(ValueError):
            fit([])

    def test_negative_alpha_raises(self):
        with self.assertRaises(ValueError):
            fit(["A", "B"], alpha=-1.0)

    def test_state_seen_only_as_last_observation(self):
        # C never starts a transition: its row is uniform, with a warning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            states, matrix, _ = fit(["A", "B", "C"])
        self.assertEqual(len(caught), 1)
        self.assertEqual(states, ["A", "B", "C"])
        self.assertEqual(matrix[2], [1 / 3, 1 / 3, 1 / 3])

    def test_single_state_chain(self):
        states, matrix, _ = fit(["A", "A", "A"])
        self.assertEqual(states, ["A"])
        self.assertEqual(matrix, [[1.0]])

    def test_single_observation(self):
        states, matrix, _ = fit(["A"])
        self.assertEqual(matrix, [[1.0]])

    def test_explicit_state_order(self):
        states, matrix, _ = fit(["B", "A", "B"], states=["A", "B"])
        self.assertEqual(states, ["A", "B"])
        self.assertAlmostEqual(matrix[0][1], 1.0)

    def test_unknown_state_with_explicit_states(self):
        with self.assertRaises(ValueError):
            fit(["A", "C"], states=["A", "B"])


class TestStationary(unittest.TestCase):
    def test_two_state_hand_checked(self):
        dist, converged, _ = stationary_distribution(TWO_STATE)
        self.assertTrue(converged)
        self.assertAlmostEqual(dist[0], 5 / 6, places=9)
        self.assertAlmostEqual(dist[1], 1 / 6, places=9)

    def test_deterministic_cycle(self):
        cycle = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        dist, converged, _ = stationary_distribution(cycle)
        self.assertTrue(converged)
        for value in dist:
            self.assertAlmostEqual(value, 1 / 3, places=9)

    def test_single_state(self):
        dist, converged, _ = stationary_distribution([[1.0]])
        self.assertTrue(converged)
        self.assertEqual(dist, [1.0])

    def test_absorbing_state(self):
        # A is absorbing; all mass ends up in A.
        dist, converged, _ = stationary_distribution([[1.0, 0.0], [0.5, 0.5]])
        self.assertTrue(converged)
        self.assertAlmostEqual(dist[0], 1.0, places=9)
        self.assertAlmostEqual(dist[1], 0.0, places=9)

    def test_periodic_chain_warns_not_crashes(self):
        # A period-2 chain with unequal partition sizes: power iteration
        # oscillates between [1/3, 1/3, 1/3] and [2/3, 1/6, 1/6] forever.
        # (The stationary distribution [0.5, 0.25, 0.25] exists, but the
        # iteration never settles on it.)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dist, converged, _ = stationary_distribution(
                [[0.0, 0.5, 0.5], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                max_iter=50,
            )
        self.assertFalse(converged)
        self.assertEqual(len(caught), 1)
        self.assertAlmostEqual(sum(dist), 1.0)

    def test_rejects_non_square(self):
        with self.assertRaises(ValueError):
            stationary_distribution([[0.5, 0.5]])


class TestNStep(unittest.TestCase):
    def test_one_step(self):
        dist = n_step_distribution(TWO_STATE, [1.0, 0.0], 1)
        self.assertAlmostEqual(dist[0], 0.9)
        self.assertAlmostEqual(dist[1], 0.1)

    def test_two_steps_hand_checked(self):
        # [0.9, 0.1] * P = [0.9*0.9 + 0.1*0.5, 0.9*0.1 + 0.1*0.5].
        dist = n_step_distribution(TWO_STATE, [1.0, 0.0], 2)
        self.assertAlmostEqual(dist[0], 0.86)
        self.assertAlmostEqual(dist[1], 0.14)

    def test_zero_steps_returns_initial(self):
        self.assertEqual(n_step_distribution(TWO_STATE, [0.25, 0.75], 0),
                         [0.25, 0.75])

    def test_converges_to_stationary(self):
        dist = n_step_distribution(TWO_STATE, [1.0, 0.0], 200)
        self.assertAlmostEqual(dist[0], 5 / 6, places=6)
        self.assertAlmostEqual(dist[1], 1 / 6, places=6)

    def test_bad_length_raises(self):
        with self.assertRaises(ValueError):
            n_step_distribution(TWO_STATE, [1.0], 1)


class TestSimulate(unittest.TestCase):
    def test_reproducible_with_seed(self):
        first = simulate(TWO_STATE, TWO_STATE_STATES, "A", 50, seed=42)
        second = simulate(TWO_STATE, TWO_STATE_STATES, "A", 50, seed=42)
        self.assertEqual(first, second)

    def test_different_seeds_differ(self):
        a = simulate(TWO_STATE, TWO_STATE_STATES, "A", 50, seed=1)
        b = simulate(TWO_STATE, TWO_STATE_STATES, "A", 50, seed=2)
        self.assertNotEqual(a, b)

    def test_length_and_start(self):
        walk = simulate(TWO_STATE, TWO_STATE_STATES, "B", 10, seed=7)
        self.assertEqual(len(walk), 11)
        self.assertEqual(walk[0], "B")
        self.assertTrue(all(s in TWO_STATE_STATES for s in walk))

    def test_deterministic_chain(self):
        cycle = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        walk = simulate(cycle, ["A", "B", "C"], "A", 5, seed=3)
        self.assertEqual(walk, ["A", "B", "C", "A", "B", "C"])

    def test_single_state(self):
        self.assertEqual(simulate([[1.0]], ["A"], "A", 4, seed=1),
                         ["A"] * 5)

    def test_unknown_start_raises(self):
        with self.assertRaises(ValueError):
            simulate(TWO_STATE, TWO_STATE_STATES, "Z", 5, seed=1)


class TestEntropyRate(unittest.TestCase):
    def test_deterministic_cycle_is_zero(self):
        cycle = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        self.assertAlmostEqual(entropy_rate(cycle), 0.0, places=12)

    def test_single_state_is_zero(self):
        self.assertAlmostEqual(entropy_rate([[1.0]]), 0.0)

    def test_two_state_hand_checked(self):
        # H = (5/6)*H(0.9,0.1) + (1/6)*H(0.5,0.5)
        #   = (5/6)*0.4689955935892812 + (1/6)*1.0 = 0.5574963279910677
        self.assertAlmostEqual(entropy_rate(TWO_STATE), 0.5574963279910677,
                               places=9)

    def test_fair_coin_chain_is_one_bit(self):
        self.assertAlmostEqual(entropy_rate([[0.5, 0.5], [0.5, 0.5]]), 1.0)

    def test_absorbing_state_contributes_nothing(self):
        # Stationary mass concentrates on the absorbing state, whose row
        # is deterministic, so the entropy rate is 0.
        self.assertAlmostEqual(
            entropy_rate([[1.0, 0.0], [0.5, 0.5]]), 0.0, places=9)


class TestSolveLinear(unittest.TestCase):
    def test_known_system(self):
        # 2x + y = 5, x + 3y = 10  =>  x = 1, y = 3.
        self.assertEqual(solve_linear([[2, 1], [1, 3]], [5, 10]), [1.0, 3.0])

    def test_singular_raises(self):
        with self.assertRaises(ValueError):
            solve_linear([[1, 1], [1, 1]], [1, 2])


class TestHittingTimes(unittest.TestCase):
    def test_simple_chain_hand_checked(self):
        # A -> B -> C (absorbing).  h_C = 0, h_B = 1, h_A = 2.
        matrix = [[0, 1, 0], [0, 0, 1], [0, 0, 1]]
        times = hitting_times(matrix, ["A", "B", "C"], "C")
        self.assertEqual(times, {"A": 2.0, "B": 1.0, "C": 0.0})

    def test_branching_chain_hand_checked(self):
        # A -> B w.p. 1; B -> A w.p. 0.5, B -> C w.p. 0.5; C absorbing.
        # h_B = 1 + 0.5*h_A, h_A = 1 + h_B  =>  h_A = 4, h_B = 3.
        matrix = [[0, 1, 0], [0.5, 0, 0.5], [0, 0, 1]]
        times = hitting_times(matrix, ["A", "B", "C"], "C")
        self.assertAlmostEqual(times["A"], 4.0)
        self.assertAlmostEqual(times["B"], 3.0)
        self.assertEqual(times["C"], 0.0)

    def test_target_itself_is_zero(self):
        times = hitting_times(TWO_STATE, TWO_STATE_STATES, "A")
        self.assertEqual(times["A"], 0.0)
        self.assertAlmostEqual(times["B"], 2.0)  # B -> A w.p. 0.5 each step

    def test_unreachable_state_is_inf(self):
        # A never leaves A, so it can never hit B.
        matrix = [[1.0, 0.0], [0.0, 1.0]]
        times = hitting_times(matrix, ["A", "B"], "B")
        self.assertTrue(math.isinf(times["A"]))
        self.assertEqual(times["B"], 0.0)

    def test_leak_to_dead_end_is_inf(self):
        # From A, half the time we fall into dead-end D and never hit C.
        matrix = [
            [0.0, 0.5, 0.0, 0.5],  # A -> B or D
            [0.0, 0.0, 1.0, 0.0],  # B -> C
            [0.0, 0.0, 1.0, 0.0],  # C absorbing
            [0.0, 0.0, 0.0, 1.0],  # D absorbing (dead end)
        ]
        times = hitting_times(matrix, ["A", "B", "C", "D"], "C")
        self.assertTrue(math.isinf(times["A"]))
        self.assertEqual(times["B"], 1.0)
        self.assertEqual(times["C"], 0.0)
        self.assertTrue(math.isinf(times["D"]))

    def test_single_state(self):
        self.assertEqual(hitting_times([[1.0]], ["A"], "A"), {"A": 0.0})

    def test_unknown_target_raises(self):
        with self.assertRaises(ValueError):
            hitting_times(TWO_STATE, TWO_STATE_STATES, "Z")


class TestMatrixJson(unittest.TestCase):
    def test_round_trip(self):
        text = '{"states": ["A", "B"], "matrix": [[0.9, 0.1], [0.5, 0.5]]}'
        states, matrix = matrix_from_json(text)
        self.assertEqual(states, ["A", "B"])
        self.assertEqual(matrix, TWO_STATE)

    def test_bad_json_raises(self):
        with self.assertRaises(ValueError):
            matrix_from_json("not json")

    def test_missing_keys_raise(self):
        with self.assertRaises(ValueError):
            matrix_from_json('{"states": ["A"]}')


class TestFormatMatrixTable(unittest.TestCase):
    def test_contains_states_and_values(self):
        table = format_matrix_table(["A", "B"], TWO_STATE)
        self.assertIn("A", table)
        self.assertIn("0.900", table)
        self.assertIn("0.100", table)
        self.assertIn("0.500", table)


if __name__ == "__main__":
    unittest.main()
