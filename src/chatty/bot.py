"""The chatbot: routes each message to memory, retrieval or Markov.

Modes
-----
auto      memory first, then TF-IDF retrieval if a document matches
          well enough, otherwise Markov generation as a fallback.
retrieve  always answer from the knowledge base (best TF-IDF hit).
markov    always generate with the Markov chain.

Switch any time with ``/mode <name>``. Memory statements and recall
questions are honoured in every mode — forgetting your name because
you switched mode would be rude.
"""

from __future__ import annotations

from pathlib import Path

from .knowledge import BUILTIN_CORPUS, KNOWLEDGE_BASE
from .markov import MarkovChain
from .memory import Memory
from .tfidf import Document, TfidfIndex

MODES = ("auto", "retrieve", "markov")
_ALIASES = {"tfidf": "retrieve", "search": "retrieve", "generate": "markov"}

HELP = """Commands:
  /mode auto|retrieve|markov   switch answering mode
  /memory                      show everything I remember about you
  /forget                      wipe conversation memory
  /train <path>                train the Markov chain on a text file
  /seed <n>                    set the generation seed (deterministic)
  /help                        this list
  /quit                        leave
Anything else is a message. Try: "my name is Ada", "what is TF-IDF?",
"what's my name?", or switch to /mode markov and ask for a story."""

# Below this cosine score, auto mode treats retrieval as "no match"
# and falls back to generation instead of answering off-topic.
RETRIEVAL_THRESHOLD = 0.12


class ChatBot:
    def __init__(self, seed: int = 7, order: int = 2) -> None:
        self.mode = "auto"
        self.seed = seed
        self._turn = 0
        self.memory = Memory()
        self.chain = MarkovChain(order=order)
        self.chain.train(BUILTIN_CORPUS)
        self.index = TfidfIndex(
            [Document(title, text) for title, text in KNOWLEDGE_BASE]
        )

    # -- public API ----------------------------------------------------
    def reply(self, message: str) -> str:
        """One turn: message in, reply out. Pure and unit-testable."""
        text = message.strip()
        if not text:
            return "Say something and I'll do my best."
        if text.startswith("/"):
            return self._command(text)

        # Memory works in every mode.
        if (ack := self.memory.learn(text)) is not None:
            return ack
        if (answer := self.memory.recall(text)) is not None:
            return answer

        self._turn += 1
        if self.mode == "markov":
            return self._generate(text)
        if self.mode == "retrieve":
            return self._retrieve(text, fallback=False)
        # auto: retrieval if confident, generation otherwise
        return self._retrieve(text, fallback=True)

    # -- modes ---------------------------------------------------------
    def _retrieve(self, text: str, *, fallback: bool) -> str:
        hits = self.index.search(text, top_k=2)
        if hits and hits[0].score >= RETRIEVAL_THRESHOLD:
            best = hits[0]
            reply = f"{best.document.text}\n  [{best.document.title} · score {best.score:.2f}]"
            if len(hits) > 1 and hits[1].score >= RETRIEVAL_THRESHOLD:
                reply += f"\n  (see also: {hits[1].document.title})"
            return reply
        if fallback:
            return self._generate(text)
        return (
            "Nothing in my knowledge base matches that. "
            "Try asking about TF-IDF, Markov chains, transformers or RAG — "
            "or /mode markov and I'll improvise."
        )

    def _generate(self, text: str) -> str:
        # Seed advances per turn: reproducible for a given conversation,
        # but consecutive replies are not identical.
        return self.chain.generate(seed=self.seed + self._turn, prompt=text)

    # -- commands ------------------------------------------------------
    def _command(self, text: str) -> str:
        parts = text[1:].split(maxsplit=1)
        command = parts[0].lower() if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""

        if command == "help":
            return HELP
        if command in {"quit", "exit"}:
            return "Bye! (type /quit in the terminal to actually leave)"
        if command == "mode":
            mode = _ALIASES.get(arg.lower(), arg.lower())
            if mode in MODES:
                self.mode = mode
                return f"Mode: {mode}."
            return f"Unknown mode {arg!r}. Choose one of: {', '.join(MODES)}."
        if command == "memory":
            return self.memory.summary()
        if command == "forget":
            self.memory.forget_all()
            return "Memory wiped. Who are you again?"
        if command == "seed":
            try:
                self.seed = int(arg)
            except ValueError:
                return f"Usage: /seed <integer>  (current seed: {self.seed})"
            return f"Seed set to {self.seed}."
        if command == "train":
            if not arg:
                return "Usage: /train <path-to-text-file>"
            try:
                tokens = self.chain.train_file(Path(arg).expanduser())
            except OSError as exc:
                return f"Couldn't read {arg}: {exc.strerror or exc}."
            return (
                f"Trained on {tokens} tokens from {arg}. "
                f"Vocabulary is now {self.chain.vocabulary_size} words — "
                "try /mode markov."
            )
        return f"Unknown command /{command}. Type /help."
