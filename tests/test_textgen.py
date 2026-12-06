"""Unit tests for markov_lab.textgen."""

import unittest

from markov_lab.textgen import MarkovTextModel, tokenize, train_text

SAMPLE = "the cat sat on the mat the cat ran to the mat"


class TestTokenize(unittest.TestCase):
    def test_word_level(self):
        self.assertEqual(tokenize("the cat sat", "word"), ["the", "cat", "sat"])

    def test_char_level(self):
        self.assertEqual(tokenize("ab c", "char"), ["a", "b", " ", "c"])

    def test_unknown_level_raises(self):
        with self.assertRaises(ValueError):
            tokenize("abc", "syllable")


class TestMarkovTextModel(unittest.TestCase):
    def test_train_counts(self):
        model = train_text("a b a b a c", order=1)
        self.assertEqual(dict(model.transitions[("a",)]), {"b": 2, "c": 1})
        self.assertEqual(dict(model.transitions[("b",)]), {"a": 2})

    def test_train_order_two(self):
        model = train_text("a b a b a c", order=2)
        self.assertEqual(dict(model.transitions[("a", "b")]), {"a": 2})
        self.assertEqual(dict(model.transitions[("b", "a")]), {"b": 1, "c": 1})

    def test_train_empty_raises(self):
        with self.assertRaises(ValueError):
            train_text("", order=1)
        with self.assertRaises(ValueError):
            train_text("   ", order=1)

    def test_order_zero_raises(self):
        with self.assertRaises(ValueError):
            MarkovTextModel(order=0)

    def test_generate_reproducible(self):
        model = train_text(SAMPLE, order=1)
        first = model.generate_text(20, seed=42)
        second = model.generate_text(20, seed=42)
        self.assertEqual(first, second)

    def test_generate_length_word_level(self):
        model = train_text(SAMPLE, order=1)
        self.assertEqual(len(model.generate(15, seed=1)), 15)

    def test_generate_only_uses_vocabulary(self):
        model = train_text(SAMPLE, order=2)
        vocab = set(SAMPLE.split())
        tokens = model.generate(30, seed=5)
        self.assertTrue(all(t in vocab for t in tokens))

    def test_generate_with_start(self):
        model = train_text(SAMPLE, order=1)
        text = model.generate_text(8, seed=1, start="the cat")
        self.assertTrue(text.startswith("the cat"))

    def test_deterministic_text(self):
        # "a b" repeats: order 1, from "a" the only continuation is "b".
        model = train_text("a b a b a b", order=1)
        self.assertEqual(model.generate_text(6, seed=99, start="a"),
                         "a b a b a b")

    def test_char_level_round_trip(self):
        model = train_text("abcabcabc", order=2, level="char")
        text = model.generate_text(9, seed=1, start="ab")
        self.assertEqual(text, "abcabcabc")

    def test_dead_end_restarts_instead_of_stopping(self):
        # Tiny corpus: generation must still reach the requested length.
        model = train_text("x y z", order=2)
        self.assertEqual(len(model.generate(10, seed=3)), 10)

    def test_vocabulary_and_contexts(self):
        model = train_text(SAMPLE, order=1)
        self.assertEqual(model.vocabulary, set(SAMPLE.split()))
        self.assertGreater(model.n_contexts, 0)


if __name__ == "__main__":
    unittest.main()
