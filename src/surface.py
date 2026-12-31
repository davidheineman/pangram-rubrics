import re

import numpy as np

HEDGES = {"often", "typically", "generally", "usually", "may", "might", "can", "could", "tends", "tend",
          "likely", "perhaps", "somewhat", "arguably", "probably"}
AI_WORDS = {"crucial", "delve", "vital", "essential", "robust", "nuanced", "ultimately", "overall", "key",
            "foster", "landscape", "tapestry", "seamless", "seamlessly", "enhance", "leverage", "pivotal",
            "comprehensive", "intricate", "notably", "valuable", "meaningful", "thoughtful", "balance",
            "balanced", "resilience", "holistic", "navigate", "realm", "underscore", "vibrant"}
FIRST = {"i", "me", "my", "mine", "we", "us", "our", "i'm", "i've", "i'd", "i'll"}
SECOND = {"you", "your", "yours", "you're", "you'll", "you've", "you'd"}
CLOSERS = ("overall", "in short", "ultimately", "in the end", "in summary", "in conclusion", "all in all",
           "the bottom line", "the key is", "the point is")

# (name, description) for every surface feature, in column order
FEATURES = [
    ("words", "word count"),
    ("sent_len_mean", "mean sentence length (words)"),
    ("sent_len_sd", "std. dev. of sentence length"),
    ("em_dash", "em dashes per 100 words"),
    ("semicolon", "semicolons per 100 words"),
    ("colon", "colons per 100 words"),
    ("comma", "commas per 100 words"),
    ("parens", "parentheses per 100 words"),
    ("quotes", "quotation marks per 100 words"),
    ("curly", "uses curly quotes/apostrophes"),
    ("question", "question marks per 100 words"),
    ("exclaim", "exclamation marks per 100 words"),
    ("contraction", "contractions per 100 words"),
    ("first_person", "first-person pronouns per 100 words"),
    ("second_person", "second-person pronouns per 100 words"),
    ("hedge", "hedge words per 100 words"),
    ("ai_words", "stereotyped 'AI vocabulary' per 100 words"),
    ("ttr", "type-token ratio (first 120 words)"),
    ("word_len", "mean word length (chars)"),
    ("digits", "digits per 100 words"),
    ("tricolon", "'X, Y, and Z' lists per 100 words"),
    ("not_but", "'not (just) X but Y' constructions"),
    ("closer", "last sentence opens with a summary phrase"),
    ("unfinished", "text ends mid-sentence"),
]


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def compute(text):
    words = re.findall(r"[A-Za-z’']+|\d+", text)
    lower = [w.lower().replace("’", "'") for w in words]
    n = max(1, len(words))
    per = 100 / n
    lens = [len(s.split()) for s in sentences(text)]
    last = sentences(text)[-1].lower() if sentences(text) else ""
    row = {
        "words": len(words),
        "sent_len_mean": float(np.mean(lens)) if lens else 0.0,
        "sent_len_sd": float(np.std(lens)) if lens else 0.0,
        "em_dash": text.count("—") * per,
        "semicolon": text.count(";") * per,
        "colon": text.count(":") * per,
        "comma": text.count(",") * per,
        "parens": text.count("(") * per,
        "quotes": (text.count('"') + text.count("“") + text.count("”")) * per,
        "curly": float(any(c in text for c in "“”’‘")),
        "question": text.count("?") * per,
        "exclaim": text.count("!") * per,
        "contraction": sum("'" in w for w in lower) * per,
        "first_person": sum(w in FIRST for w in lower) * per,
        "second_person": sum(w in SECOND for w in lower) * per,
        "hedge": sum(w in HEDGES for w in lower) * per,
        "ai_words": sum(w in AI_WORDS for w in lower) * per,
        "ttr": len(set(lower[:120])) / max(1, len(lower[:120])),
        "word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "digits": len(re.findall(r"\d+", text)) * per,
        "tricolon": len(re.findall(r"\b[\w-]+(?: [\w-]+)?, [\w-]+(?: [\w-]+)?,? and [\w-]+", text)) * per,
        "not_but": float(bool(re.search(r"\bnot (?:just |only |merely |simply )?[^.;]{1,60}?\bbut\b|"
                                         r"\bit'?s not [^.;]{1,40}[,;—-] it'?s\b", text.lower()))),
        "closer": float(last.startswith(CLOSERS)),
        "unfinished": float(not text.rstrip().endswith((".", "!", "?", '"', "”", ")"))),
    }
    return [row[name] for name, _ in FEATURES]
