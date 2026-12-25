"""Conversation memory: remember facts the user states, recall them.

Deliberately pattern-based and transparent — every stored fact came
from a sentence the user actually typed, and ``/memory`` shows them all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# "my name is Ada" / "my favourite colour is teal" / "my city is Pune"
_MY_X_IS = re.compile(r"\bmy ([\w ]+?) is ([\w' -]+?)[.!?]*$", re.IGNORECASE)
# "i live in Hyderabad" / "i'm from Hyderabad"
_LIVE_IN = re.compile(r"\bi (?:live in|am from|'m from) ([\w' -]+?)[.!?]*$", re.IGNORECASE)
# "i like monsoon rain" / "i love chess" / "i enjoy long walks"
_LIKE = re.compile(r"\bi (?:really )?(?:like|love|enjoy) ([\w' -]+?)[.!?]*$", re.IGNORECASE)
# "remember that the demo is on Friday"
_REMEMBER = re.compile(r"\bremember (?:that )?(.+?)[.!?]*$", re.IGNORECASE)
# "call me Sam"
_CALL_ME = re.compile(r"\bcall me ([\w'-]+)", re.IGNORECASE)
# "i am a student" — only stored when it is not a question/filler.
_I_AM = re.compile(r"\bi am (?:a |an )?([\w' -]+?)[.!?]*$", re.IGNORECASE)

_NOT_A_FACT = {"fine", "good", "ok", "okay", "here", "not sure", "sorry"}


@dataclass
class Memory:
    facts: dict[str, str] = field(default_factory=dict)  # "name" -> "Ada"
    likes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # -- learning ------------------------------------------------------
    def learn(self, message: str) -> str | None:
        """Extract a fact from ``message``.

        Returns a short acknowledgement if something was stored,
        otherwise ``None`` (the message was not a statement of fact).
        """
        text = message.strip()
        lowered = text.lower()
        if lowered.endswith("?"):
            return None  # questions state nothing

        if match := _CALL_ME.search(text):
            return self._store("name", match.group(1).strip().title())
        if match := _MY_X_IS.search(text):
            key = match.group(1).strip().lower()
            value = match.group(2).strip()
            if key == "name":
                value = value.title()
            return self._store(key, value)
        if match := _LIVE_IN.search(text):
            return self._store("city", match.group(1).strip().title())
        if match := _LIKE.search(text):
            like = match.group(1).strip().lower()
            if like not in self.likes:
                self.likes.append(like)
            return f"Noted — you like {like}."
        if match := _REMEMBER.search(text):
            note = match.group(1).strip()
            self.notes.append(note)
            return f"Remembered: {note}."
        if match := _I_AM.search(text):
            value = match.group(1).strip().lower()
            if value not in _NOT_A_FACT and len(value.split()) <= 4:
                return self._store("role", value)
        return None

    def _store(self, key: str, value: str) -> str:
        self.facts[key] = value
        return f"Got it — your {key} is {value}."

    # -- recall --------------------------------------------------------
    def recall(self, message: str) -> str | None:
        """Answer a question about the user, or ``None`` if not one."""
        text = message.strip().lower().rstrip("?.! ")

        if text in {
            "what do you remember",
            "what do you remember about me",
            "what do you know about me",
        }:
            return self.summary()

        patterns: list[tuple[re.Pattern[str], str]] = [
            (re.compile(r"what(?:'s| is) my name"), "name"),
            (re.compile(r"where do i live"), "city"),
            (re.compile(r"what do i do"), "role"),
        ]
        for pattern, key in patterns:
            if pattern.search(text):
                if key in self.facts:
                    return f"Your {key} is {self.facts[key]}."
                return f"You haven't told me your {key} yet."

        if match := re.search(r"what(?:'s| is) my ([\w ]+)", text):
            key = match.group(1).strip()
            if key in self.facts:
                return f"Your {key} is {self.facts[key]}."
            return f"You haven't told me your {key} yet."

        if re.search(r"what do i (?:like|love|enjoy)", text):
            if self.likes:
                return "You like " + ", ".join(self.likes) + "."
            return "You haven't told me what you like yet."

        if re.search(r"(?:what|anything) (?:did i|have i) (?:ask you to )?remember", text):
            if self.notes:
                return "You asked me to remember: " + "; ".join(self.notes) + "."
            return "You haven't asked me to remember anything yet."

        return None

    def summary(self) -> str:
        parts = [f"your {k} is {v}" for k, v in self.facts.items()]
        if self.likes:
            parts.append("you like " + ", ".join(self.likes))
        if self.notes:
            parts.append("notes: " + "; ".join(self.notes))
        if not parts:
            return "I don't know anything about you yet — tell me your name!"
        return "Here's what I remember: " + "; ".join(parts) + "."

    def forget_all(self) -> None:
        self.facts.clear()
        self.likes.clear()
        self.notes.clear()
