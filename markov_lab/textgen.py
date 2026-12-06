"""k-order Markov text generation (word-level or character-level).

Trains a Markov model on plain text and generates new text from it.
Pure standard library; the model is just a dict of context -> Counter.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict

__all__ = ["MarkovTextModel", "tokenize", "train_text"]


def tokenize(text, level="word"):
    """Split text into tokens.

    ``level="word"`` splits on whitespace; ``level="char"`` yields every
    character (including spaces and newlines) so spacing is preserved.
    """
    if level == "word":
        return text.split()
    if level == "char":
        return list(text)
    raise ValueError(f"unknown token level: {level!r} (use 'word' or 'char')")


class MarkovTextModel:
    """A k-order Markov model over tokens.

    ``order`` is the number of previous tokens used as context.  The model
    maps each context tuple to a Counter of possible next tokens, and
    remembers the contexts that start the training text so generation can
    begin from a realistic opening.
    """

    def __init__(self, order=1, level="word"):
        if order < 1:
            raise ValueError("order must be >= 1")
        if level not in ("word", "char"):
            raise ValueError(f"unknown token level: {level!r}")
        self.order = order
        self.level = level
        self.transitions = defaultdict(Counter)  # context tuple -> Counter
        self.starts = []  # contexts observed at the start of the text
        self.vocabulary = set()

    def train(self, text):
        """Train on a string of text (or an iterable of tokens)."""
        tokens = list(text) if isinstance(text, str) and self.level == "char" \
            else tokenize(text, self.level) if isinstance(text, str) \
            else list(text)
        if not tokens:
            raise ValueError("cannot train on empty text")
        self.vocabulary.update(tokens)
        if len(tokens) >= self.order:
            self.starts.append(tuple(tokens[: self.order]))
        for i in range(len(tokens) - self.order):
            context = tuple(tokens[i : i + self.order])
            self.transitions[context][tokens[i + self.order]] += 1
        return self

    @property
    def n_contexts(self):
        return len(self.transitions)

    def _sample(self, rng, counter):
        total = sum(counter.values())
        r = rng.random() * total
        acc = 0.0
        for token, count in counter.items():
            acc += count
            if r < acc:
                return token
        return next(iter(counter))  # floating-point fallback

    def generate(self, n_tokens, seed=None, start=None):
        """Generate ``n_tokens`` tokens.

        ``start`` optionally seeds generation with a string (or token list);
        its last ``order`` tokens become the initial context.  Without a
        start, a context observed at the beginning of the training text is
        chosen at random.  If generation reaches a context with no known
        continuation (a dead end), it restarts from a random known context
        instead of stopping, so the requested length is always produced.
        A fixed ``seed`` makes the output reproducible.
        """
        if n_tokens < 0:
            raise ValueError("n_tokens must be >= 0")
        if not self.transitions and not self.starts:
            raise ValueError("model has not been trained")
        rng = random.Random(seed)
        if start is not None:
            start_tokens = (
                tokenize(start, self.level) if isinstance(start, str) else list(start)
            )
            if len(start_tokens) >= self.order:
                context = tuple(start_tokens[-self.order :])
                output = list(start_tokens)
            else:
                context = tuple(start_tokens)
                output = list(start_tokens)
        elif self.starts:
            context = rng.choice(self.starts)
            output = list(context)
        else:
            context = rng.choice(list(self.transitions))
            output = list(context)

        while len(output) < n_tokens:
            counter = self.transitions.get(context)
            if not counter:
                # Dead end: restart from a random known context.
                context = rng.choice(list(self.transitions))
                continue
            nxt = self._sample(rng, counter)
            output.append(nxt)
            context = tuple(output[-self.order :])
        return output[:n_tokens]

    def generate_text(self, n_tokens, seed=None, start=None):
        """Generate text: tokens joined with spaces (word) or '' (char)."""
        tokens = self.generate(n_tokens, seed=seed, start=start)
        return "".join(tokens) if self.level == "char" else " ".join(tokens)


def train_text(text, order=1, level="word"):
    """Convenience: build and train a :class:`MarkovTextModel` in one call."""
    return MarkovTextModel(order=order, level=level).train(text)
