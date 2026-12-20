"""
Word matching: the plain-code part of keyword search.

WHY THIS FILE EXISTS
  Keyword search has three small jobs that need no database and no AI:
    1. tokenize  - cut a text into clean, comparable words;
    2. score     - count how many of the question's words a document contains;
    3. snippet   - pick one short, readable line from a document to show.
  Keeping them here means we can test them with plain strings, instantly.

THE IDEA (a toy example)
  Ticket words : earbuds, arrived, damaged, replacement          (4 words)
  Refund doc   : contains "damaged" and "replacement"            -> score 2
  Shipping doc : contains "arrived"                              -> score 1
  Refund wins. Same idea as AirTribe's baseline script (we reuse its stop-word
  list and its "ignore words of 1-2 letters" rule), so our numbers are easy to
  compare with theirs.

KNOWN LIMITS (we say them out loud in the README)
  - No stemming: "damaged" and "damage" are different words.
  - Words of 1-2 letters are dropped, so a bare "6" in "6 business days" is lost.
  - A word counts once per document, however many times it appears.
  Fine for 8 policy documents. A bigger knowledge base would need a real index.

Plain Python only: no database, no AI, no web code.
"""

import re

from app.domain.knowledge import META_LINE

# Copied from AirTribe's baseline script on purpose (same filler words).
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
        "for", "from", "has", "have", "i", "if", "in", "is", "it", "me",
        "my", "no", "not", "of", "on", "or", "our", "please", "the", "this",
        "to", "was", "with", "you", "your",
    }
)

_WORD = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> frozenset[str]:
    """Turn text into a SET of clean words (lower case, no filler, longer than 2 letters).

    A set means each word counts once, so a customer who shouts "refund refund
    refund" does not get extra weight.
    """
    return frozenset(
        word for word in _WORD.findall(text.lower()) if word not in STOPWORDS and len(word) > 2
    )


def overlap_score(query_tokens: frozenset[str], document_tokens: frozenset[str]) -> int:
    """How many of the question's words appear in the document."""
    return len(query_tokens & document_tokens)


def make_snippet(content: str, query_tokens: frozenset[str], max_chars: int = 200) -> str:
    """Pick the one line of a document that best matches the question.

    Rules:
      - Headings (lines starting with #) are never used.
      - Header lines (Doc ID / Audience / Version, above the first "## ") are never used,
        so a snippet can never show the trust label as if it were policy text.
      - The line sharing the most words with the question wins; the earliest line wins a tie.
      - If no line matches, we show the first body line instead.
      - Long lines are cut at a word boundary and end with "...".
    """
    candidates: list[str] = []
    in_header = True  # becomes False at the first "## " section heading
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            in_header = False
        if not line or line.startswith("#"):
            continue
        if in_header and META_LINE.match(line):
            continue
        candidates.append(line)

    if not candidates:
        return ""

    best = candidates[0]
    best_score = overlap_score(query_tokens, tokenize(best))
    for line in candidates[1:]:
        score = overlap_score(query_tokens, tokenize(line))
        if score > best_score:  # strictly greater: the earliest line keeps a tie
            best, best_score = line, score

    if len(best) <= max_chars:
        return best
    cut = best[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:.")
    return f"{cut}..."
