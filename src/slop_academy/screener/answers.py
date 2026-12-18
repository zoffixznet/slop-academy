"""Deterministic checks on a candidate's answer, made without the grader.

Before grading: `non_answer()` recognises a reply that does not attempt the question (empty,
"I don't know" and its variants, the question said back, or too few words to cover anything),
and the screener scores it 0 without a model call. After grading: `quote_in_answer()` and
`is_evidence()` decide whether a quote the grader gave for a covered rubric point really is
the candidate's own words and points at the part of the answer that covers that point, so a
point the answer never covered cannot be counted as covered.

Matching works on words: case, whitespace, punctuation and apostrophes are ignored, so
"I don't know." and "i dont know" compare equal, and a quote matches only whole words of the
answer in the same order.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

NonAnswer = Literal["empty", "dont-know", "restatement", "too-short"]

# An answer has to hold at least this many different content words (words that are not
# filler) to be sent to the grader, at least one of them its own. Two ("cosine similarity")
# can cover a rubric point, even when the question already used one of them. With this many
# words of its own an answer is graded unless it is a near copy of the question
# (`NEAR_COPY_NEW_SHARE`). A single word is graded only when it is a term of the material the
# question is graded against: "BM25" can answer "which keyword ranking function", "bananas"
# cannot.
MIN_NEW_WORDS = 2

# An answer that says back at least half of the question's content words is a restatement
# when no more than this share of its own content words are new: the question copied with a
# word swapped or misspelt and one added ("make certain" for "make sure", then "obviously")
# is still the question. A new word that is a term of the material the question is graded
# against makes it an answer all the same: the question said back in a full sentence that
# ends in "BM25" says what the bare "BM25" says.
NEAR_COPY_NEW_SHARE = 0.25

# A stem at least this long matches a longer word it begins ("quantiz" and "quantization").
_PREFIX_STEM = 5

# A quote of all or nearly all (this share of the words) of an answer longer than
# `LONG_ANSWER_WORDS` words does not show which part covers a point: it counts only for a
# point it shares a content word with that the question did not already use. A shorter
# answer can be one statement that covers a point by itself, so all of it is a fair quote.
LONG_ANSWER_WORDS = 20
WHOLE_ANSWER_SHARE = 0.8

# Function words, chat ("mate", "bro") and the vocabulary of not knowing: none of them, on
# their own, says anything about the question's subject. A word that is also a technical term
# ("learned" embeddings, an HTTP "GET", Python's "None", a forward "pass") is not here: it is
# filler only inside a phrase of `_DONT_KNOW` ("I haven't learned this", "I don't get it").
_FILLER_WORDS = """
a an the and or but if then so of to in on at by for with from as into than too very
is are was were be been being am it its this that these those there here
i im ive id me my mine we our you your he she they them their his her
do does did doing done dont doesnt didnt not no nor yes yeah yep nope ok okay
um uh er erm hmm hm well just really honestly frankly actually sorry please maybe perhaps
probably absolutely totally completely whatsoever unfortunately afraid lol haha
think guess know knew known idea clue sure unsure remember forgot forget help say tell
topic subject thing things stuff
can cant cannot could couldnt would wouldnt should shouldnt will wont
have has had havent hasnt got
what which who whom whose when where why how about any all some something anything
nothing one answer question idk dunno next
never ever heard hear yet familiar unfamiliar
blank drawing mind comes come give giving up beats clueless foggiest seen before
na anything everything much enough man dude repeat again later
mate bro bruh buddy pal fam lmao meh nah eh oops whatever
someone somebody anyone anybody everyone everybody nobody else
ill youre youve thats whats theres lets see
"""
_FILLER = frozenset(_FILLER_WORDS.split())

# Phrases that say "I don't know" (or "skip this", or "look it up somewhere else"), after
# normalisation. Their words are taken out of an answer before its content words are counted,
# so a phrase may hold a word that is content anywhere else: "recall" is filler in "I can't
# recall" and a retrieval metric in "precision and recall".
_DONT_KNOW = (
    "idk",
    "dunno",
    "dont know",
    "do not know",
    "no idea",
    "not sure",
    "unsure",
    "no clue",
    "pass",
    "skip",
    "dont remember",
    "do not remember",
    "cant remember",
    "cannot remember",
    "no answer",
    "give up",
    "giving up",
    "beats me",
    "never heard",
    "not familiar",
    "unfamiliar",
    "clueless",
    "drawing a blank",
    "comes to mind",
    "cant recall",
    "cannot recall",
    "dont recall",
    "do not recall",
    "havent learned",
    "have not learned",
    "havent learnt",
    "have not learnt",
    "never learned",
    "never learnt",
    "not learned",
    "not learnt",
    "didnt learn",
    "did not learn",
    "ive learned",
    "ive learnt",
    "havent studied",
    "have not studied",
    "never studied",
    "not studied",
    "didnt study",
    "did not study",
    "ive studied",
    "dont get",
    "do not get",
    "didnt get",
    "did not get",
    # Sending the question elsewhere is not answering it.
    "let me google",
    "google it",
    "google that",
    "google this",
    "would google",
    "id google",
    "just google",
    "ask google",
    "ask chatgpt",
    "ask someone",
    "ask somebody",
    "ask anyone",
    "ask the internet",
    "look it up",
    "look that up",
    "search me",
    "rtfm",
    "you tell me",
    "next question",
    "move on",
    "no comment",
    "not a clue",
)

# Phrases that say nothing about the subject without saying "I don't know" either: taken out
# like `_DONT_KNOW` before content words are counted, so "good question, mate" is too short
# and "Good question!" before the question said back is a restatement.
_PADDING = ("good question", "tough one", "hard one", "tricky one", "let me")

_FLATTEN = str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "´": "'", "`": " ", "“": '"', "”": '"'})


def words(text: str) -> list[str]:
    """The words of `text`: case-folded, apostrophes dropped ("don't" is "dont"), every other
    run of punctuation or whitespace a separator."""
    text = unicodedata.normalize("NFKC", text or "").translate(_FLATTEN).casefold()
    text = text.replace("'", "")
    return re.sub(r"[^\w]+", " ", text).split()


def _stem(word: str) -> str:
    """A rough stem, enough to see "ensures" and "ensuring" as the question's "ensure"."""
    for suffix in ("ings", "ing", "ers", "er", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def _is_content(word: str) -> bool:
    """A word that can say something about the subject: not filler, and not a lone letter or
    symbol ("I D K" spelled out, the pieces of a shrug emoticon). A number counts."""
    if word in _FILLER or not any(c.isalnum() for c in word):
        return False
    return len(word) > 1 or word.isdigit()


def _content(text: str) -> list[str]:
    return [w for w in words(text) if _is_content(w)]


def new_words(text: str, question: str) -> list[str]:
    """The different content words of `text` that the question does not already contain, in
    the order they first appear. A word said twice counts once."""
    asked = {_stem(w) for w in words(question)}
    found: dict[str, str] = {}
    for w in _content(text):
        stem = _stem(w)
        if stem not in asked:
            found.setdefault(stem, w)
    return list(found.values())


def _without_dont_know(text: str) -> tuple[str, bool]:
    """The words of `text` with every phrase of `_DONT_KNOW` and `_PADDING` taken out, and
    whether there was one of `_DONT_KNOW`."""
    padded = f" {' '.join(words(text))} "
    found = False
    for phrase in (*_DONT_KNOW, *_PADDING):
        while f" {phrase} " in padded:
            padded = padded.replace(f" {phrase} ", " ")
            found = found or phrase in _DONT_KNOW
    return padded.strip(), found


def _is_term(word: str, material: str) -> bool:
    """Whether `word` is a word of `material`, word endings aside."""
    stem = _stem(word)
    for other in {_stem(w) for w in words(material)}:
        short, long = sorted((stem, other), key=len)
        if short == long or (len(short) >= _PREFIX_STEM and long.startswith(short)):
            return True
    return False


def non_answer(answer: str, question: str, material: str = "") -> NonAnswer | None:
    """Why `answer` is not an attempt at `question`, or None when it should be graded.
    `material` is the text the answer is graded against (the rubric and the reference
    documents), which tells a one-word answer that names a term of the subject from one that
    does not.

    "empty": nothing but whitespace or punctuation. "dont-know": "I don't know", "idk", "no
    idea", "not sure", "pass", "skip", "dunno" and the like, with nothing of substance
    besides. "restatement": at least half of the question's own content words said back, with
    next to nothing added (`NEAR_COPY_NEW_SHARE`), however many words that is, and no added
    word a term of `material`. "too-short": no
    content word the question did not already use, or a single one that is not a term of
    `material`; too little to cover any rubric point.

    A short answer that reuses a word of the question is still an answer: "cosine similarity"
    to a question about similarity metrics is graded, and so is "not sure, cosine similarity?"
    (an attempt after "I don't know" is judged on the attempt). So is one word that names a
    term of the material, "BM25" to a question about keyword ranking functions."""
    if not words(answer):
        return "empty"
    rest, dont_know = _without_dont_know(answer)
    fresh = new_words(rest, question)
    said = {_stem(w) for w in _content(rest)}
    asked = {_stem(w) for w in _content(question)}
    restated = (
        bool(asked)
        and 2 * len(said & asked) >= len(asked)
        and len(fresh) <= NEAR_COPY_NEW_SHARE * len(said)
        and not (material and any(_is_term(w, material) for w in fresh))
    )
    if not restated:
        if len(fresh) >= MIN_NEW_WORDS or (fresh and len(said) >= MIN_NEW_WORDS):
            return None
        if len(said) == len(fresh) == 1 and _is_term(fresh[0], material):
            return None
    if dont_know:
        return "dont-know"
    return "restatement" if restated else "too-short"


def quote_in_answer(quote: str, answer: str) -> bool:
    """Whether `quote` is a run of whole words of `answer`, ignoring case, whitespace and
    punctuation. An empty quote is never found."""
    q = words(quote)
    if not q:
        return False
    return f" {' '.join(q)} " in f" {' '.join(words(answer))} "


def _said_in_question(quote: str, question: str) -> bool:
    """Whether the content words of `quote` are a phrase of the question: the same words in
    the same order, filler and word endings aside."""
    said = [_stem(w) for w in _content(quote)]
    asked = [_stem(w) for w in _content(question)]
    return any(asked[i : i + len(said)] == said for i in range(len(asked) - len(said) + 1))


def _addresses(quote: str, answer: str, question: str, point: str) -> bool:
    """Whether `quote` is specific enough to stand for `point`: a part of the answer, or all of
    an answer short enough to be one statement, or else a quote that shares a content word
    with the point beyond the question's own."""
    said = words(answer)
    if len(said) <= LONG_ANSWER_WORDS or len(words(quote)) < WHOLE_ANSWER_SHARE * len(said):
        return True
    asked = {_stem(w) for w in words(question)}
    point_stems = {_stem(w) for w in _content(point)} - asked
    return any(_stem(w) in point_stems for w in _content(quote))


def is_evidence(quote: str, answer: str, question: str, point: str | None = None) -> bool:
    """Whether `quote` can show that the answer covered a rubric point: it appears in the
    answer, it holds a content word (a quote of filler alone shows nothing), it is not a
    phrase lifted from the question, and, given the rubric `point`, it addresses that point.

    A quote made only of the question's vocabulary still counts when it puts those words
    together in a way the question did not: a debugging or design question describes a whole
    scenario, and a correct answer ("no chunks are retrieved") is often built from its terms.

    A quote of all or nearly all of a long answer does not address a point by itself (it
    would count for every point alike): it counts only when it shares a word with the point
    that the question did not use. A short answer quoted whole, "cosine similarity" or one
    sentence, is fine (`LONG_ANSWER_WORDS`)."""
    if not quote_in_answer(quote, answer) or not _content(quote):
        return False
    if point is not None and not _addresses(quote, answer, question, point):
        return False
    return bool(new_words(quote, question)) or not _said_in_question(quote, question)
