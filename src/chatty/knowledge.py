"""Built-in corpus and knowledge base — no downloads, no API key."""

from __future__ import annotations

# Original, hand-written corpus for the Markov chain. Repetition of
# structure is deliberate: it gives an order-2 chain interesting paths
# to wander without ever copying a real author's text.
BUILTIN_CORPUS = """
the little robot woke up in the morning and looked at the sky.
the little robot made a cup of tea and opened a book about stars.
a curious cat watched the robot from the garden wall.
the cat said good morning and the robot said good morning back.
in the garden the flowers were learning how to count the rain.
the robot counted the rain and the cat counted the flowers.
every morning the robot wrote a small poem about the weather.
every evening the cat read the poem and asked for another one.
the stars came out slowly over the quiet town and the river.
the river carried paper boats under the bridge and past the library.
inside the library the robot found a map of forgotten islands.
the map showed a lighthouse and a harbour and a hill of bells.
the robot packed a bag with bread and pencils and a warm scarf.
the cat packed nothing but followed the robot anyway.
they walked along the river while the town was still sleeping.
they crossed the bridge while the bells were ringing softly.
on the hill they could see the harbour and the lighthouse together.
the lighthouse keeper offered them soup and told them stories.
the stories were about sailors and storms and brave small boats.
the robot listened carefully and wrote every story in a notebook.
the cat listened carefully and fell asleep in a patch of sun.
when the wind changed the paper boats sailed home by themselves.
when the rain returned the flowers opened their umbrellas.
a good question is a lantern you carry into a dark room.
a good answer is a window you open in the morning.
the robot believed that learning was a kind of travelling.
the cat believed that travelling was a kind of napping.
together they built a machine that turned questions into songs.
together they built a garden that turned sunlight into lunch.
the machine hummed a tune whenever somebody asked it why.
the garden hummed a tune whenever the bees came to visit.
some days the robot practised piano and the cat practised patience.
some days the cat practised climbing and the robot practised falling.
falling down is only flying that has not finished yet.
getting up is only dancing that has not started yet.
the notebook filled with maps and poems and lists of stars.
the garden filled with flowers and bees and quiet green shadows.
at night the robot charged its batteries and dreamed in binary.
at night the cat dreamed in fish and feathers and warm windowsills.
in the morning they compared dreams over toast and tea.
in the morning they decided where the next adventure would go.
the best adventures begin with a question and a friend.
the best questions begin with wonder and a little courage.
so the little robot and the curious cat set off once more.
so the morning opened like a book that nobody had read before.
"""

# Each document: (title, text). The TF-IDF index is built over
# "title + text" so title words count towards retrieval too.
KNOWLEDGE_BASE: list[tuple[str, str]] = [
    (
        "What is a language model?",
        "A language model predicts the next token in a sequence given the "
        "previous tokens. Large language models are neural networks trained "
        "on huge text corpora. Small models, like a Markov chain, make the "
        "same prediction with simple counts instead of learned weights.",
    ),
    (
        "Markov chains",
        "A Markov chain generates text by choosing the next word based only "
        "on the last few words, called the state or order. Training counts "
        "how often each word follows each state. Generation samples from "
        "those counts, so frequent continuations are more likely. Higher "
        "order chains sound more coherent but memorise the training text.",
    ),
    (
        "TF-IDF explained",
        "TF-IDF scores how important a word is to a document. Term frequency "
        "counts how often the word appears in the document. Inverse document "
        "frequency down-weights words that appear in many documents, such as "
        "the and is. Multiplying the two gives a weight per word per document.",
    ),
    (
        "Cosine similarity",
        "Cosine similarity measures the angle between two vectors. It is the "
        "dot product divided by the product of the vector lengths. A score "
        "of 1 means the vectors point the same way, 0 means they share "
        "nothing. Retrieval systems rank documents by cosine similarity to "
        "the query vector.",
    ),
    (
        "Tokenization",
        "Tokenization splits text into pieces a model can work with. Word "
        "tokenizers split on spaces and punctuation. Subword tokenizers such "
        "as byte pair encoding split rare words into frequent fragments, "
        "which keeps the vocabulary small while covering any input.",
    ),
    (
        "Transformers and attention",
        "A transformer processes a whole sequence in parallel using "
        "attention. Attention lets each token look at earlier tokens and "
        "weight the ones that matter most. Queries, keys and values are "
        "learned projections; scaled dot product attention compares queries "
        "with keys to mix values.",
    ),
    (
        "Embeddings",
        "An embedding is a dense vector that represents a word, sentence or "
        "document. Similar meanings end up as nearby vectors, so nearest "
        "neighbour search over embeddings finds semantically related text "
        "even when the exact words differ.",
    ),
    (
        "Retrieval augmented generation",
        "Retrieval augmented generation, or RAG, first searches a knowledge "
        "base for relevant passages, then gives those passages to a language "
        "model as context for its answer. RAG grounds answers in source "
        "documents and lets knowledge update without retraining the model.",
    ),
    (
        "Prompt engineering",
        "Prompt engineering is writing instructions that steer a language "
        "model. Clear goals, examples of the desired format, and step by "
        "step reasoning requests usually improve answers. Few shot prompts "
        "include a handful of worked examples before the real question.",
    ),
    (
        "Neural networks",
        "A neural network is layers of simple units. Each unit computes a "
        "weighted sum of its inputs, adds a bias, and applies a non-linear "
        "activation such as ReLU. Stacking layers lets the network learn "
        "hierarchical features from data.",
    ),
    (
        "Gradient descent",
        "Gradient descent trains a model by repeatedly nudging its parameters "
        "downhill on a loss function. The gradient says which direction "
        "increases the loss, so parameters move the opposite way, scaled by "
        "a learning rate. Backpropagation computes gradients efficiently.",
    ),
    (
        "Overfitting",
        "Overfitting is when a model memorises training data instead of "
        "learning general patterns, so it fails on new examples. Regularisation, "
        "more data, early stopping and simpler models all fight overfitting. "
        "A held out validation set reveals it.",
    ),
    (
        "Temperature and sampling",
        "When generating text, temperature controls randomness. Low "
        "temperature makes the model pick its most likely next token almost "
        "always. High temperature flattens the distribution and produces "
        "wilder, more surprising output. Top-k and top-p sampling truncate "
        "the unlikely tail.",
    ),
    (
        "Python basics",
        "Python is a readable, batteries included programming language. "
        "Lists, dictionaries and sets are built in. Functions are defined "
        "with def, classes with class, and modules organise code into files. "
        "The standard library covers files, maths, dates and networking.",
    ),
    (
        "Chatbots",
        "A chatbot holds a conversation. Rule based chatbots match patterns "
        "in the user's message. Retrieval chatbots search a knowledge base "
        "for the best matching answer. Generative chatbots produce new text "
        "with a language model. Many real systems mix all three.",
    ),
    (
        "Natural language processing",
        "Natural language processing, or NLP, is the field of teaching "
        "computers to understand and generate human language. Classic NLP "
        "uses counts and statistics like TF-IDF. Modern NLP uses large "
        "pretrained transformer models fine tuned for each task.",
    ),
    (
        "Conversation memory",
        "Conversation memory lets a chatbot remember facts a user states, "
        "such as their name or preferences, and recall them later. Simple "
        "systems store key value facts extracted with patterns. Larger "
        "systems summarise history or store embeddings of past turns.",
    ),
    (
        "Why no API key?",
        "This playground runs entirely offline with the Python standard "
        "library. The Markov chain and the TF-IDF retriever are implemented "
        "from scratch, so every score and every generated word can be "
        "inspected, traced and unit tested without a network or a key.",
    ),
]
