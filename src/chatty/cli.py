"""Command line interface: interactive ``chat`` and scripted ``demo``."""

from __future__ import annotations

import argparse
import sys

from .bot import ChatBot

BANNER = """\
chatty — a tiny LLM playground (Markov + TF-IDF + memory, no API key)
Type /help for commands, /quit to leave."""

# A scripted conversation that exercises every mode. Deterministic:
# the bot is seeded, so `chatty demo` prints the same transcript
# on every machine — which is also what the README shows.
DEMO_SCRIPT = [
    "My name is Ada",
    "I live in Hyderabad",
    "I like monsoon rain",
    "My favourite topic is transformers",
    "What is TF-IDF?",
    "How does cosine similarity rank documents?",
    "What is retrieval augmented generation?",
    "/mode markov",
    "tell me a story about the robot",
    "and then what happened in the garden",
    "/mode retrieve",
    "How does temperature affect sampling?",
    "/mode auto",
    "What's my name?",
    "What do I like?",
    "What do you remember about me?",
    "/memory",
]


def run_demo(bot: ChatBot | None = None, out=sys.stdout) -> None:
    bot = bot or ChatBot(seed=7)
    print("=== chatty demo (scripted, deterministic) ===", file=out)
    for line in DEMO_SCRIPT:
        print(f"\nyou> {line}", file=out)
        print(f"chatty> {bot.reply(line)}", file=out)
    print("\n=== demo done — run `chatty chat` to talk yourself ===", file=out)


def run_chat(bot: ChatBot | None = None) -> int:
    bot = bot or ChatBot()
    print(BANNER)
    while True:
        try:
            line = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if line.strip().lower() in {"/quit", "/exit", "quit", "exit"}:
            print("chatty> Bye!")
            return 0
        print(f"chatty> {bot.reply(line)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chatty",
        description="Terminal chatbot playground: Markov generation, "
        "TF-IDF retrieval and conversation memory. Stdlib only, no API key.",
    )
    parser.add_argument("--seed", type=int, default=7, help="generation seed")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("chat", help="interactive chat (default)")
    sub.add_parser("demo", help="scripted conversation showing every mode")
    ask = sub.add_parser("ask", help="ask one question and exit")
    ask.add_argument("question", nargs="+")

    args = parser.parse_args(argv)
    bot = ChatBot(seed=args.seed)
    if args.command == "demo":
        run_demo(bot)
        return 0
    if args.command == "ask":
        print(bot.reply(" ".join(args.question)))
        return 0
    return run_chat(bot)


if __name__ == "__main__":
    raise SystemExit(main())
