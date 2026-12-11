"""Session-local visual facts that incidental conversation cannot overwrite."""
import re
from dataclasses import dataclass


def change_question(question):
    return bool(re.search(r"\b(changed?|changes|different|difference|swapped|replaced)\b", question, re.I))


def recall_question(question):
    return bool(re.search(r"\b(previous|earlier|before|previously|used to)\b", question, re.I))


@dataclass(frozen=True)
class Fact:
    prompt: str
    label: str
    kind: str


class VisualMemory:
    def __init__(self):
        self.current = None
        self.previous = None

    def observe(self, question, answer):
        q = question.lower()
        label = answer.strip().strip(".!?")
        if re.search(r"\bhow (hard|long|tightly|high|low)\b", q):
            return
        if not label or recall_question(q) or change_question(q):
            return
        held = re.search(r"\b(hold\w*|hand|object|item)\b", q)
        if re.search(r"\bcolou?r\b", q):
            if self.current and self.current.kind == "object":
                return
            fact = Fact(question, label, "attribute")
        elif held or re.search(r"what(?:'s| is) (?:this|that)", q):
            if label.lower() in ("no", "nothing", "right", "yes"):
                match = re.search(r"(?:is (?:there |this |that )?)(?:any |an? |the )?([\w -]+?) in my hand", q)
                if label.lower() != "yes" or not match:
                    return
                label = match.group(1)
            fact = Fact("What object is the person holding in their hand?", label, "object")
        else:
            return
        self.remember(fact)

    def remember(self, fact):
        if self.current and self.current.label.casefold() != fact.label.casefold():
            self.previous = self.current
        self.current = fact
