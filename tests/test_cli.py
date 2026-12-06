"""End-to-end CLI tests: run the real entry point as a subprocess."""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MATRIX_JSON = json.dumps({
    "states": ["A", "B"],
    "matrix": [[0.9, 0.1], [0.5, 0.5]],
})

SEQUENCE = "A A B A B B A\n"


def run_cli(*args, stdin_text=None):
    """Run `python -m markov_lab.cli ...` and return the CompletedProcess."""
    return subprocess.run(
        [sys.executable, "-m", "markov_lab.cli", *args],
        cwd=ROOT,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=30,
    )


class CliTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, content):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
        return path

    def assertOk(self, result):
        self.assertEqual(result.returncode, 0,
                         f"stderr: {result.stderr}\nstdout: {result.stdout}")


class TestFitCli(CliTestCase):
    def test_fit_table(self):
        path = self.write("seq.txt", SEQUENCE)
        result = run_cli("fit", path)
        self.assertOk(result)
        # A row [1/3, 2/3], B row [2/3, 1/3].
        self.assertIn("0.333", result.stdout)
        self.assertIn("0.667", result.stdout)

    def test_fit_json(self):
        path = self.write("seq.txt", SEQUENCE)
        result = run_cli("fit", path, "--json")
        self.assertOk(result)
        data = json.loads(result.stdout)
        self.assertEqual(data["states"], ["A", "B"])
        self.assertAlmostEqual(data["matrix"][0][0], 1 / 3)
        self.assertAlmostEqual(data["matrix"][0][1], 2 / 3)

    def test_fit_from_stdin(self):
        result = run_cli("fit", "-", stdin_text=SEQUENCE)
        self.assertOk(result)
        self.assertIn("0.333", result.stdout)

    def test_fit_smoothing_flag(self):
        path = self.write("seq.txt", SEQUENCE)
        result = run_cli("fit", path, "--alpha", "1", "--json")
        self.assertOk(result)
        data = json.loads(result.stdout)
        self.assertAlmostEqual(data["matrix"][0][0], 0.4)

    def test_fit_empty_input_fails(self):
        result = run_cli("fit", "-", stdin_text="   \n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)


class TestStationaryCli(CliTestCase):
    def test_stationary_from_matrix(self):
        path = self.write("m.json", MATRIX_JSON)
        result = run_cli("stationary", "--matrix", path)
        self.assertOk(result)
        self.assertIn("0.833333", result.stdout)  # 5/6
        self.assertIn("0.166667", result.stdout)  # 1/6
        self.assertIn("converged", result.stdout)

    def test_stationary_from_sequence(self):
        path = self.write("seq.txt", SEQUENCE)
        result = run_cli("stationary", "--sequence", path, "--json")
        self.assertOk(result)
        data = json.loads(result.stdout)
        self.assertAlmostEqual(sum(data["stationary"]), 1.0)
        self.assertTrue(data["converged"])

    def test_stationary_json_fields(self):
        path = self.write("m.json", MATRIX_JSON)
        result = run_cli("stationary", "--matrix", path, "--json")
        self.assertOk(result)
        data = json.loads(result.stdout)
        self.assertAlmostEqual(data["stationary"][0], 5 / 6, places=9)
        self.assertTrue(data["converged"])
        self.assertGreater(data["iterations"], 0)


class TestNStepCli(CliTestCase):
    def test_nstep_from_start(self):
        path = self.write("m.json", MATRIX_JSON)
        result = run_cli("nstep", "--matrix", path, "--start", "A", "--steps", "2")
        self.assertOk(result)
        self.assertIn("0.860000", result.stdout)
        self.assertIn("0.140000", result.stdout)

    def test_nstep_from_distribution(self):
        path = self.write("m.json", MATRIX_JSON)
        result = run_cli("nstep", "--matrix", path, "--dist", "0.5,0.5",
                         "--steps", "1", "--json")
        self.assertOk(result)
        data = json.loads(result.stdout)
        # [0.5, 0.5] * P = [0.7, 0.3]
        self.assertAlmostEqual(data["distribution"][0], 0.7)
        self.assertAlmostEqual(data["distribution"][1], 0.3)

    def test_nstep_unknown_start_fails(self):
        path = self.write("m.json", MATRIX_JSON)
        result = run_cli("nstep", "--matrix", path, "--start", "Z", "--steps", "1")
        self.assertNotEqual(result.returncode, 0)


class TestSimulateCli(CliTestCase):
    def test_simulate_reproducible(self):
        path = self.write("m.json", MATRIX_JSON)
        args = ["simulate", "--matrix", path, "--start", "A", "--steps", "20",
                "--seed", "42"]
        first = run_cli(*args)
        second = run_cli(*args)
        self.assertOk(first)
        self.assertEqual(first.stdout, second.stdout)

    def test_simulate_length(self):
        path = self.write("m.json", MATRIX_JSON)
        result = run_cli("simulate", "--matrix", path, "--start", "A",
                         "--steps", "10", "--seed", "1")
        self.assertOk(result)
        self.assertEqual(len(result.stdout.split()), 11)


class TestEntropyCli(CliTestCase):
    def test_entropy_value(self):
        path = self.write("m.json", MATRIX_JSON)
        result = run_cli("entropy", "--matrix", path)
        self.assertOk(result)
        self.assertIn("0.557496", result.stdout)
        self.assertIn("bits/step", result.stdout)

    def test_entropy_json(self):
        path = self.write("m.json", MATRIX_JSON)
        result = run_cli("entropy", "--matrix", path, "--json")
        self.assertOk(result)
        data = json.loads(result.stdout)
        self.assertAlmostEqual(data["entropy_rate_bits"], 0.5574963279910677,
                               places=9)


class TestHittingCli(CliTestCase):
    def test_hitting_values(self):
        matrix = json.dumps({
            "states": ["A", "B", "C"],
            "matrix": [[0, 1, 0], [0.5, 0, 0.5], [0, 0, 1]],
        })
        path = self.write("m.json", matrix)
        result = run_cli("hitting", "--matrix", path, "--target", "C")
        self.assertOk(result)
        self.assertIn("4.000000", result.stdout)
        self.assertIn("3.000000", result.stdout)
        self.assertIn("0.000000", result.stdout)

    def test_hitting_unreachable_shows_inf(self):
        matrix = json.dumps({
            "states": ["A", "B"],
            "matrix": [[1.0, 0.0], [0.0, 1.0]],
        })
        path = self.write("m.json", matrix)
        result = run_cli("hitting", "--matrix", path, "--target", "B", "--json")
        self.assertOk(result)
        data = json.loads(result.stdout)
        self.assertIsNone(data["hitting_times"]["A"])  # inf serialised as null
        self.assertEqual(data["hitting_times"]["B"], 0.0)


class TestGenerateCli(CliTestCase):
    TEXT = ("the cat sat on the mat the cat ran to the mat "
            "the dog sat on the mat\n")

    def test_generate_word_level(self):
        path = self.write("text.txt", self.TEXT)
        result = run_cli("generate", "--file", path, "--order", "1",
                         "--tokens", "12", "--seed", "42")
        self.assertOk(result)
        tokens = result.stdout.split()
        self.assertEqual(len(tokens), 12)
        self.assertTrue(all(t in set(self.TEXT.split()) for t in tokens))

    def test_generate_reproducible(self):
        path = self.write("text.txt", self.TEXT)
        args = ["generate", "--file", path, "--order", "2", "--tokens", "15",
                "--seed", "7"]
        self.assertEqual(run_cli(*args).stdout, run_cli(*args).stdout)

    def test_generate_char_level(self):
        path = self.write("text.txt", "abcabcabcabc")
        result = run_cli("generate", "--file", path, "--level", "char",
                         "--order", "2", "--tokens", "12", "--seed", "1",
                         "--start", "ab")
        self.assertOk(result)
        self.assertEqual(result.stdout.strip(), "abcabcabcabc")

    def test_generate_empty_input_fails(self):
        result = run_cli("generate", "--file", "-", stdin_text="  \n")
        self.assertNotEqual(result.returncode, 0)

    def test_generate_from_stdin(self):
        result = run_cli("generate", "--order", "1", "--tokens", "5",
                         "--seed", "1", stdin_text=self.TEXT)
        self.assertOk(result)
        self.assertEqual(len(result.stdout.split()), 5)


class TestVersionAndHelp(CliTestCase):
    def test_version_flag(self):
        result = run_cli("--version")
        self.assertOk(result)
        self.assertIn("0.1.0", result.stdout)

    def test_no_command_prints_help(self):
        result = run_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage", result.stdout.lower() + result.stderr.lower())

    def test_bad_matrix_file_fails(self):
        path = self.write("bad.json", "{not json")
        result = run_cli("stationary", "--matrix", path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)

    def test_missing_file_fails(self):
        result = run_cli("fit", os.path.join(self.tmp.name, "nope.txt"))
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
