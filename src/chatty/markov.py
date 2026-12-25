"""Markov chain text generation, from scratch.

Training counts, for each state (the last ``order`` words), how often
each word follows it. Generation samples the next word in proportion
to those counts — the same "predict the next token" idea as a large
language model, with counts instead of learned weights.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z']+|[.!?]")


def tokenize_words(text: str) -> list[str]:
    """Lowercase word/punctuation tokens, e.g. ``["hi", "."]``."""
    return _TOKEN_RE.findall(text.lower())


class MarkovChain:
    """An order-N Markov chain over word tokens."""

    def __init__(self, order: int = 2) -> None:
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        # state (tuple of `order` tokens) -> Counter of next tokens
        self.transitions: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        self.starts: list[tuple[str, ...]] = []
        self.token_count = 0

    # -- training ------------------------------------------------------
    def train(self, text: str) -> int:
        """Train on ``text``; returns the number of tokens consumed."""
        tokens = tokenize_words(text)
        if len(tokens) <= self.order:
            return 0
        for i in range(len(tokens) - self.order):
            state = tuple(tokens[i : i + self.order])
            nxt = tokens[i + self.order]
            self.transitions[state][nxt] += 1
            # A state right after sentence-ending punctuation (or at the
            # very start) is a plausible place to begin generating.
            if i == 0 or tokens[i - 1] in ".!?":
                self.starts.append(state)
        self.token_count += len(tokens)
        return len(tokens)

    def train_file(self, path: str | Path) -> int:
        """Train on a UTF-8 text file supplied by the user."""
        return self.train(Path(path).read_text(encoding="utf-8"))

    @property
    def vocabulary_size(self) -> int:
        vocab = {tok for state in self.transitions for tok in state}
        vocab.update(tok for counter in self.transitions.values() for tok in counter)
        return len(vocab)

    # -- generation ----------------------------------------------------
    def _sample(self, counter: Counter[str], rng: random.Random) -> str:
        # Weighted choice. Sorting first makes the mapping from RNG
        # draws to words stable across runs and Python versions.
        words = sorted(counter)
        return rng.choices(words, weights=[counter[w] for w in words], k=1)[0]

    def generate(
        self,
        seed: int | None = None,
        max_words: int = 40,
        prompt: str | None = None,
    ) -> str:
        """Generate up to ``max_words`` words.

        ``seed`` makes generation fully deterministic: same chain +
        same seed + same prompt => same text, every run. ``prompt``,
        if its last ``order`` words form a known state, steers where
        generation starts.
        """
        if not self.transitions:
            raise ValueError("chain is untrained: call train() first")
        rng = random.Random(seed)

        state: tuple[str, ...] | None = None
        if prompt:
            prompt_tokens = tokenize_words(prompt)
            if len(prompt_tokens) >= self.order:
                candidate = tuple(prompt_tokens[-self.order :])
                if candidate in self.transitions:
                    state = candidate
        if state is None:
            state = rng.choice(self.starts or list(self.transitions))

        output = list(state)
        while len(output) < max_words:
            counter = self.transitions.get(state)
            if not counter:
                break
            nxt = self._sample(counter, rng)
            output.append(nxt)
            if nxt in ".!?" and len(output) >= 8:
                break  # stop at a natural sentence end
            state = tuple(output[-self.order :])
        return _detokenize(output)


def _detokenize(tokens: list[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r" ([.!?])", r"\1", text)
    # Capitalise the first letter of every sentence.
    return re.sub(
        r"(^|[.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), text
    )
