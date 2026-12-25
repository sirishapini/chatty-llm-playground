"""chatty — a terminal LLM playground in pure stdlib Python."""

from .bot import ChatBot
from .markov import MarkovChain
from .memory import Memory
from .tfidf import Document, TfidfIndex, cosine, tokenize

__version__ = "0.1.0"
__all__ = [
    "ChatBot",
    "Document",
    "MarkovChain",
    "Memory",
    "TfidfIndex",
    "cosine",
    "tokenize",
    "__version__",
]
