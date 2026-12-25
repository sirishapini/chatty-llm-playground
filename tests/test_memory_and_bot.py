import io
import unittest

from chatty.bot import ChatBot
from chatty.cli import run_demo
from chatty.memory import Memory


class TestMemory(unittest.TestCase):
    def test_name_recall(self):
        memory = Memory()
        self.assertIsNotNone(memory.learn("My name is Ada"))
        self.assertIn("Ada", memory.recall("What's my name?"))

    def test_facts_likes_and_city(self):
        memory = Memory()
        memory.learn("I live in Hyderabad")
        memory.learn("I like monsoon rain")
        memory.learn("My favourite topic is transformers")
        self.assertIn("Hyderabad", memory.recall("Where do I live?"))
        self.assertIn("monsoon rain", memory.recall("What do I like?"))
        self.assertIn("transformers", memory.recall("What is my favourite topic?"))

    def test_unknown_fact_is_honest(self):
        self.assertIn("haven't told me", Memory().recall("What's my name?"))

    def test_questions_are_not_learned(self):
        memory = Memory()
        self.assertIsNone(memory.learn("What is my name?"))
        self.assertEqual(memory.facts, {})

    def test_remember_notes_and_forget(self):
        memory = Memory()
        memory.learn("Remember that the demo is on Friday")
        self.assertIn("Friday", memory.recall("What did I ask you to remember?"))
        memory.forget_all()
        self.assertIn("don't know", memory.summary())


class TestBot(unittest.TestCase):
    def test_mode_switching(self):
        bot = ChatBot(seed=7)
        self.assertIn("markov", bot.reply("/mode markov"))
        self.assertEqual(bot.mode, "markov")
        self.assertIn("retrieve", bot.reply("/mode tfidf"))  # alias
        self.assertEqual(bot.mode, "retrieve")
        self.assertIn("Unknown mode", bot.reply("/mode banana"))
        self.assertEqual(bot.mode, "retrieve")

    def test_memory_works_in_every_mode(self):
        bot = ChatBot(seed=7)
        bot.reply("/mode markov")
        bot.reply("My name is Ada")
        self.assertIn("Ada", bot.reply("What's my name?"))

    def test_retrieve_mode_answers_from_kb(self):
        bot = ChatBot(seed=7)
        bot.reply("/mode retrieve")
        self.assertIn("TF-IDF", bot.reply("What is TF-IDF?"))

    def test_markov_mode_generates_deterministically(self):
        a, b = ChatBot(seed=7), ChatBot(seed=7)
        for bot in (a, b):
            bot.reply("/mode markov")
        self.assertEqual(
            a.reply("tell me a story"), b.reply("tell me a story")
        )

    def test_demo_runs_and_shows_all_modes(self):
        out = io.StringIO()
        run_demo(ChatBot(seed=7), out=out)
        transcript = out.getvalue()
        for needle in ("Ada", "TF-IDF", "Mode: markov", "Mode: retrieve"):
            self.assertIn(needle, transcript)


if __name__ == "__main__":
    unittest.main()
