import tempfile
import unittest
from pathlib import Path

from chatty.knowledge import BUILTIN_CORPUS
from chatty.markov import MarkovChain


class TestMarkov(unittest.TestCase):
    def setUp(self):
        self.chain = MarkovChain(order=2)
        self.chain.train(BUILTIN_CORPUS)

    def test_deterministic_with_seed(self):
        a = self.chain.generate(seed=42)
        b = self.chain.generate(seed=42)
        self.assertEqual(a, b)
        self.assertTrue(a)

    def test_different_seeds_usually_differ(self):
        outputs = {self.chain.generate(seed=s) for s in range(10)}
        self.assertGreater(len(outputs), 1)

    def test_respects_max_words(self):
        text = self.chain.generate(seed=1, max_words=12)
        self.assertLessEqual(len(text.split()), 12)

    def test_prompt_steers_start(self):
        # "the little" is a known state in the built-in corpus.
        text = self.chain.generate(seed=3, prompt="tell me about the little")
        self.assertTrue(text.lower().startswith("the little"))

    def test_untrained_raises(self):
        with self.assertRaises(ValueError):
            MarkovChain().generate(seed=1)

    def test_train_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.txt"
            path.write_text("red fox runs. red fox jumps. red fox sleeps.\n" * 5)
            chain = MarkovChain(order=2)
            tokens = chain.train_file(path)
            self.assertGreater(tokens, 0)
            self.assertIn("fox", chain.generate(seed=5).lower())


if __name__ == "__main__":
    unittest.main()
