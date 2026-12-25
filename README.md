# chatty — a tiny LLM playground 💬

A terminal chatbot that shows how the pieces of a language-model system
fit together — **generation, retrieval and memory** — implemented from
scratch in pure Python standard library. No API key, no network, no
dependencies. Every score and every generated word can be inspected,
traced and unit-tested.

| Mode | What it does | The real-world analogue |
|---|---|---|
| `markov` | Order-2 Markov chain generates text by sampling the next word from counted transitions | Next-token prediction / sampling |
| `retrieve` | TF-IDF (tokenizer → IDF → cosine) ranks a built-in knowledge base | RAG retrieval step |
| `auto` | Memory first, then retrieval if confident, else generation | A routed assistant |
| *(always on)* | Remembers name / city / likes / facts you state, recalls them later | Conversation memory |

## Quick start

```bash
git clone <this-repo> && cd chatty-llm-playground

# Option A: run without installing
PYTHONPATH=src python3 -m chatty demo     # scripted tour of every mode
PYTHONPATH=src python3 -m chatty chat     # interactive chat
PYTHONPATH=src python3 -m chatty ask "what is cosine similarity?"

# Option B: install the `chatty` command
pip install .
chatty demo
chatty chat
```

Requires Python ≥ 3.10. Nothing else.

## Demo (actual output)

`chatty demo` is scripted and seeded, so it prints exactly this on
every machine:

```text
=== chatty demo (scripted, deterministic) ===

you> My name is Ada
chatty> Got it — your name is Ada.

you> I live in Hyderabad
chatty> Got it — your city is Hyderabad.

you> I like monsoon rain
chatty> Noted — you like monsoon rain.

you> My favourite topic is transformers
chatty> Got it — your favourite topic is transformers.

you> What is TF-IDF?
chatty> TF-IDF scores how important a word is to a document. Term frequency counts how often the word appears in the document. Inverse document frequency down-weights words that appear in many documents, such as the and is. Multiplying the two gives a weight per word per document.
  [TF-IDF explained · score 0.34]
  (see also: Why no API key?)

you> How does cosine similarity rank documents?
chatty> Cosine similarity measures the angle between two vectors. It is the dot product divided by the product of the vector lengths. A score of 1 means the vectors point the same way, 0 means they share nothing. Retrieval systems rank documents by cosine similarity to the query vector.
  [Cosine similarity · score 0.50]

you> What is retrieval augmented generation?
chatty> Retrieval augmented generation, or RAG, first searches a knowledge base for relevant passages, then gives those passages to a language model as context for its answer. RAG grounds answers in source documents and lets knowledge update without retraining the model.
  [Retrieval augmented generation · score 0.47]

you> /mode markov
chatty> Mode: markov.

you> tell me a story about the robot
chatty> The robot from the garden hummed a tune whenever the bees came to visit.

you> and then what happened in the garden
chatty> The garden hummed a tune whenever somebody asked it why.

you> /mode retrieve
chatty> Mode: retrieve.

you> How does temperature affect sampling?
chatty> When generating text, temperature controls randomness. Low temperature makes the model pick its most likely next token almost always. High temperature flattens the distribution and produces wilder, more surprising output. Top-k and top-p sampling truncate the unlikely tail.
  [Temperature and sampling · score 0.48]

you> /mode auto
chatty> Mode: auto.

you> What's my name?
chatty> Your name is Ada.

you> What do I like?
chatty> You like monsoon rain.

you> What do you remember about me?
chatty> Here's what I remember: your name is Ada; your city is Hyderabad; your favourite topic is transformers; you like monsoon rain.

you> /memory
chatty> Here's what I remember: your name is Ada; your city is Hyderabad; your favourite topic is transformers; you like monsoon rain.

=== demo done — run `chatty chat` to talk yourself ===
```

## Chat commands

```text
/mode auto|retrieve|markov   switch answering mode (aliases: tfidf, generate)
/memory                      show everything remembered about you
/forget                      wipe conversation memory
/train <path>                train the Markov chain on your own text file
/seed <n>                    set the generation seed (deterministic output)
/help                        command list
/quit                        leave
```

Things to try in `chatty chat`:

- `my name is …`, `I live in …`, `I like …`, `my favourite X is …`,
  `remember that …` — then ask `what's my name?`, `what do I like?`
- `what is attention?`, `how does gradient descent work?`,
  `explain overfitting` — retrieval over the 18-document knowledge base
- `/train ~/some-book.txt` then `/mode markov` — generation in that
  text's voice. The bigger and more repetitive the file, the better.

## How it works

```mermaid
flowchart TD
    U[your message] --> C{starts with / ?}
    C -- yes --> CMD[command: mode / memory / train / seed]
    C -- no --> M{memory: fact stated<br/>or recall question?}
    M -- yes --> MEM[(facts · likes · notes)]
    M -- no --> MODE{current mode}
    MODE -- retrieve --> TF[TF-IDF index<br/>tokenize → idf → cosine]
    MODE -- markov --> MK[Markov chain<br/>sample next word from counts]
    MODE -- auto --> TF
    TF -- score ≥ 0.12 --> A[best document + score]
    TF -- no match, auto only --> MK
    MK --> G[generated sentence]
```

**Markov generation** (`src/chatty/markov.py`) — training counts, for
each state (the last 2 words), how often each word follows it.
Generation samples the next word in proportion to those counts. It is
the same "predict the next token" loop as an LLM, with counts instead
of learned weights. A seed makes it fully deterministic; a prompt
whose last words form a known state steers where generation starts.

**TF-IDF retrieval** (`src/chatty/tfidf.py`) — a regex tokenizer with
stopword removal, smoothed IDF `ln((1+N)/(1+df)) + 1`, sublinear term
frequency `1 + ln(count)`, sparse `dict` vectors, and cosine
similarity. No numpy, no sklearn — the whole ranking is ~60 lines you
can read in one sitting.

**Memory** (`src/chatty/memory.py`) — transparent pattern extraction:
`my X is Y`, `I live in …`, `I like …`, `remember that …`. Recall
answers only from what you actually said, and says so when it doesn't
know. `/memory` shows everything stored; `/forget` wipes it.

## Project layout

```text
chatty-llm-playground/
├── pyproject.toml            # packaging + `chatty` console script
├── src/chatty/
│   ├── cli.py                # chat / demo / ask subcommands
│   ├── bot.py                # routing + mode switching
│   ├── markov.py             # Markov chain generation
│   ├── tfidf.py              # tokenizer, IDF, cosine retrieval
│   ├── memory.py             # fact extraction + recall
│   └── knowledge.py          # built-in corpus + 18-doc knowledge base
└── tests/                    # unittest suite (24 tests, <0.1s)
```

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
# Ran 24 tests in 0.054s — OK
```

Covered: Markov determinism under a seed, prompt steering, training
from a user file, tokenizer/stopwords, cosine edge cases, TF-IDF
ranking (relevant doc first, scores sorted, no-overlap → empty),
memory learn/recall/forget, mode switching, and the full demo.

## Ideas to extend it

- Order-3 chains, or temperature-style sharpening of the sampling weights
- Add your own documents to `KNOWLEDGE_BASE` and watch rankings change
- Persist memory to a JSON file between sessions
- Swap TF-IDF vectors for embeddings and compare retrieval quality

## License

MIT — see [LICENSE](LICENSE). Built by Sirisha Pinisetti.
