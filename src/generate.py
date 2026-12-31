import json
import os
import random
import threading
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from data import artifacts

URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/completions"
MODEL = "thinkingmachines/Inkling-2-Mini"
SYSTEM = "Talk like a human. Answer briefly, within 250 words."
# $ per 1M tokens (Inkling 2 Mini)
PREFILL, CACHED, SAMPLE = 0.15, 0.015, 0.50


@dataclass(frozen=True)
class Length:
    minimum: int = 145
    target: int = 170
    maximum: int = 190


LENGTH = Length()


def user_prompt(instruction, length=LENGTH):
    return (instruction + f"\nAnswer in one standalone English paragraph. Aim for {length.target} words "
            f"({length.minimum}–{length.maximum} inclusive). No title, markup, or commentary.")


def valid(text, length=LENGTH):
    return length.minimum <= len(text.split()) <= length.maximum and not artifacts(text)


class Inkling:
    # Reasoning happens in its own span; the visible answer is a separate assistant turn. Leaving the model room to
    # reason is what keeps drafting notes ("Need final only paragraph...") out of the answer.
    def __init__(self, model=MODEL, effort=0.0):
        from transformers import AutoTokenizer

        self.model = model
        self.effort = effort
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        ids = self.tok.convert_tokens_to_ids(["<|message_model|>", "<|content_thinking|>", "<|end_message|>", "<|content_text|>"])
        if ids != [200001, 200008, 200010, 200004]:
            raise RuntimeError("Unexpected Inkling control token IDs")
        self.assistant, self.thinking, self.end, self.text = ids
        self.headers = {"Authorization": f"Bearer {os.environ['TINKER_API_KEY']}", "Content-Type": "application/json",
                        "User-Agent": "pangram-rubrics/0.1"}
        self.usage = {"prefill": 0, "cached": 0, "sample": 0, "calls": 0}
        self.lock = threading.Lock()

    def prompt_ids(self, instruction):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(instruction)}]
        ids = self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                           reasoning_effort=self.effort)
        if not ids or ids[-1] != self.end:
            raise RuntimeError("Unexpected Inkling chat template ending")
        return list(ids)

    def complete(self, ids, max_tokens, temperature=1.0):
        payload = {"model": self.model, "prompt": ids, "temperature": temperature, "max_tokens": max_tokens,
                   "stop_token_ids": [self.end], "return_token_ids": True}
        for attempt in range(6):
            try:
                with urlopen(Request(URL, json.dumps(payload).encode(), self.headers), timeout=120) as r:
                    data = json.load(r)
                break
            except (HTTPError, URLError, TimeoutError, ConnectionError, ValueError) as exc:
                if getattr(exc, "code", 500) < 500 and getattr(exc, "code", None) != 429:
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))
        else:
            raise RuntimeError("Tinker completion failed after retries")
        u = data["usage"]
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        call = {"prefill": u["prompt_tokens"] - cached, "cached": cached, "sample": u["completion_tokens"], "calls": 1}
        with self.lock:
            for k, v in call.items():
                self.usage[k] += v
        choice = data["choices"][0]
        return choice["finish_reason"], choice["token_ids"], call

    def reason(self, instruction):
        finish, tokens, _ = self.complete(self.prompt_ids(instruction) + [self.assistant, self.thinking], 1500)
        return tokens if finish == "stop" else None

    def answer(self, instruction, reasoning=(), prefix=""):
        # reasoning=() gives an empty thinking span, which matches the template's "Thinking effort level: 0"
        prefix_ids = self.tok.encode(prefix, add_special_tokens=False) if prefix else []
        ids = self.prompt_ids(instruction)
        if reasoning or self.effort > 0:
            ids += [self.assistant, self.thinking] + list(reasoning) + [self.end]
        ids += [self.assistant, self.text]  # at effort 0 the tml_v0 renderer opens the answer directly, with no thinking span
        finish, tokens, usage = self.complete(ids + prefix_ids, 450)
        if finish != "stop" or self.thinking in tokens:
            return None, usage
        return " ".join(self.tok.decode(prefix_ids + tokens, skip_special_tokens=True).split()), usage

    def cost(self, usage=None):
        u = usage or self.usage
        return (u["prefill"] * PREFILL + u["cached"] * CACHED + u["sample"] * SAMPLE) / 1e6
