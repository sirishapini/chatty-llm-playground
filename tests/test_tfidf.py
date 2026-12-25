import unittest

from chatty.knowledge import KNOWLEDGE_BASE
from chatty.tfidf import Document, TfidfIndex, cosine, tokenize


class TestTokenize(unittest.TestCase):
    def test_lowercase_and_punctuation(self):
        self.assertEqual(tokenize("Hello, TF-IDF!"), ["hello", "tf", "idf"])

    def test_stopwords_dropped(self):
        self.assertEqual(tokenize("what is the cat"), ["cat"])


class TestCosine(unittest.TestCase):
    def test_identical_vectors_score_one(self):
        v = {"cat": 1.0, "dog": 2.0}
        self.assertAlmostEqual(cosine(v, v), 1.0)

    def test_disjoint_vectors_score_zero(self):
        self.assertEqual(cosine({"cat": 1.0}, {"dog": 1.0}), 0.0)
        self.assertEqual(cosine({}, {"dog": 1.0}), 0.0)


class TestTfidfRanking(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex(
            [
                Document("Cats", "cats sleep all day and cats purr"),
                Document("Dogs", "dogs bark and dogs run in parks"),
                Document("Cooking", "boil pasta in salted water then drain"),
            ]
        )

    def test_relevant_document_ranks_first(self):
        hits = self.index.search("why do cats purr")
        self.assertEqual(hits[0].document.title, "Cats")
        self.assertGreater(hits[0].score, 0)

    def test_scores_sorted_descending(self):
        hits = self.index.search("cats and dogs")
        scores = [h.score for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_no_overlap_returns_nothing(self):
        self.assertEqual(self.index.search("quantum chromodynamics"), [])

    def test_builtin_knowledge_base(self):
        index = TfidfIndex([Document(t, x) for t, x in KNOWLEDGE_BASE])
        hits = index.search("how does a Markov chain generate text")
        self.assertEqual(hits[0].document.title, "Markov chains")
        hits = index.search("inverse document frequency term frequency")
        self.assertEqual(hits[0].document.title, "TF-IDF explained")


if __name__ == "__main__":
    unittest.main()
