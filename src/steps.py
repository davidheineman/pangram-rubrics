import json
import random
import re

from data import read_jsonl, write_jsonl
from tinker_client import Call, parse_json, user

NOTE = "Note: the detector reads lowercased text with emoji removed, so capitalization and emoji cannot matter."

PROPOSE = """You are studying an AI-text detector. Each pair below contains two responses to the same instruction, written by the same language model. The detector scored Text A as much MORE likely to be AI-generated than Text B. {note}

{pairs}

What systematic differences in writing style, structure, word choice, or content distinguish the A texts from the B texts? {extra}Propose 10 hypotheses. Each must be a property of a single text that a reader can check with a yes/no question (e.g. "Does the text end with a sentence that restates the main point?"). Include properties typical of A texts and properties typical of B texts. Be specific and concrete; avoid vague properties like "sounds more natural".

Return only JSON: a list of objects with keys "name" (2-5 words), "question" (a yes/no question about one text), and "more_in" ("A" or "B")."""

DEDUPE = """Below are {n} candidate hypotheses about what an AI-text detector responds to ("A" = more common in texts the detector flags as AI, "B" = more common in texts it scores as human). Many are duplicates or near-duplicates. Merge them into at most {k} distinct, non-overlapping features. Prefer features proposed many times. Each feature must be checkable from a single text with a yes/no question. Drop features about capitalization or emoji.{exclude}

{items}

Return only JSON: a list of objects with keys "name" (2-5 words), "question" (yes/no question about one text), "more_in" ("A" or "B"), and "support" (number of candidates merged into it)."""

LABEL = """Answer each yes/no question about the text at the end. Judge only the text itself.

Questions:
{questions}

Return only JSON mapping each question id to 1 (yes) or 0 (no), for example {{"{first}": 1}}.

Text:
<<<
{text}
>>>"""

JUDGE = """Two responses to the same instruction are shown below. An AI-text detector scored one of them as more likely to be AI-generated. Which one did it flag?
{rubric}
Instruction: {instruction}

Text 1:
<<<
{a}
>>>

Text 2:
<<<
{b}
>>>

Answer with only "1" or "2"."""

EDIT = {
    "remove": 'Edit the text below so that the answer to this question becomes NO: "{question}"',
    "add": 'Edit the text below so that the answer to this question becomes YES: "{question}"',
    "shorter_words": "Rewrite the text below, replacing long, formal, or Latinate words with shorter everyday words wherever a plain synonym exists (for example 'utilize' -> 'use', 'demonstrate' -> 'show'). Do not change the sentences, meaning, word count, or structure otherwise.",
    "longer_words": "Rewrite the text below, replacing short everyday words with longer, more formal or Latinate synonyms wherever one fits naturally (for example 'use' -> 'utilize', 'show' -> 'demonstrate'). Do not change the sentences, meaning, word count, or structure otherwise.",
    "control": "Make a small, meaning-preserving edit to the text below: reword a few words in one or two sentences without changing its style, structure, length, or tone.",
}
EDIT_TAIL = """
Make the smallest change that achieves this. Keep everything else (length, content, tone, and all other wording) as close to the original as possible. Return only the edited text, as one paragraph, with no commentary.

Text:
<<<
{text}
>>>"""


def fmt_pairs(pairs):
    blocks = []
    for i, (a, b) in enumerate(pairs, 1):
        blocks.append(f"Pair {i}\nInstruction: {a['instruction']}\n"
                      f"Text A (detector score {a['score']:.2f}): {a['text']}\n"
                      f"Text B (detector score {b['score']:.2f}): {b['text']}")
    return "\n\n".join(blocks)


def propose(client, batches, tag, extra=""):
    calls = [Call(tag, user(PROPOSE.format(note=NOTE, pairs=fmt_pairs(b), extra=extra)), 16000, 1.0, "medium", i)
             for i, b in enumerate(batches)]
    hyps = []
    for out in client.map(calls, tag):
        parsed = parse_json(out)
        if isinstance(parsed, list):
            hyps += [h for h in parsed if isinstance(h, dict) and {"name", "question", "more_in"} <= h.keys()]
    return hyps


def dedupe(client, hyps, k, tag, exclude=None):
    if len(hyps) < 10:
        raise RuntimeError(f"{tag}: only {len(hyps)} hypotheses to merge")
    items = "\n".join(f"- [{h['more_in']}] {h['name']}: {h['question']}" for h in hyps)
    note = ""
    if exclude:
        note = (" Also drop anything already covered by these existing features:\n"
                + "\n".join(f"  * {f['name']}: {f['question']}" for f in exclude))
    for attempt in range(3):
        call = Call(tag, user(DEDUPE.format(n=len(hyps), k=k, items=items, exclude=note)), 32000, 0.3, "low", attempt)
        parsed = parse_json(client.map([call], tag)[0])
        if isinstance(parsed, list) and len(parsed) >= min(k, 10):
            break
    else:
        raise RuntimeError(f"{tag}: could not parse merged features")
    return [f for f in parsed if isinstance(f, dict) and {"name", "question", "more_in"} <= f.keys()][:k]


def label(client, texts, features, chunk, tag):
    groups = [features[i:i + chunk] for i in range(0, len(features), chunk)]
    calls, index = [], []
    for g in groups:
        questions = "\n".join(f"{f['id']}: {f['question']}" for f in g)
        for t in texts:
            calls.append(Call(tag, user(LABEL.format(questions=questions, first=g[0]["id"], text=t["text"])),
                              1200, 0.0, "none"))
            index.append((t["id"], g))
    labels = {t["id"]: {} for t in texts}
    for (tid, g), out in zip(index, client.map(calls, tag)):
        parsed = parse_json(out)
        if not isinstance(parsed, dict):
            continue
        for f in g:
            value = parsed.get(f["id"])
            if value in (0, 1, "0", "1", True, False):
                labels[tid][f["id"]] = int(value)
    return labels


def judge(client, pairs, rubric, tag):
    calls, flips = [], []
    rng = random.Random(0)
    for a, b in pairs:
        flip = rng.random() < 0.5
        x, y = (b, a) if flip else (a, b)
        calls.append(Call(tag, user(JUDGE.format(rubric=rubric, instruction=a["instruction"],
                                                 a=x["text"], b=y["text"])), 3000, 0.0, "low"))
        flips.append(flip)
    picks = []
    for out, flip in zip(client.map(calls, tag), flips):
        digits = re.findall(r"[12]", out or "")
        if not digits:
            picks.append(None)
            continue
        first = digits[-1] == "1"
        picks.append(first != flip)  # True means the judge picked a (the first element of the pair)
    return picks


def edit(client, jobs, tag):
    calls = []
    for j in jobs:
        prompt = EDIT[j["direction"]].format(question=j.get("question", "")) + EDIT_TAIL.format(text=j["text"])
        calls.append(Call(tag, user(prompt), 4000, 0.7, "low"))
    outs = []
    for out in client.map(calls, tag):
        if out is None:
            outs.append(None)
            continue
        out = out.strip().strip("<>").strip()
        outs.append(" ".join(out.split()))
    return outs
