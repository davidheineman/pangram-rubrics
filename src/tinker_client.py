import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tqdm import tqdm

URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"
MODEL = "thinkingmachines/Inkling-2-Small"
# $ per 1M tokens (Inkling 2 Small, 64K context)
PREFILL, CACHED, SAMPLE = 0.30, 0.03, 1.00


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Call:
    tag: str
    messages: tuple
    max_tokens: int
    temperature: float
    effort: str
    sample: int = 0

    def key(self):
        raw = json.dumps([MODEL, self.messages, self.max_tokens, self.temperature, self.effort, self.sample])
        return hashlib.sha256(raw.encode()).hexdigest()


def user(text, system=None):
    messages = [] if system is None else [{"role": "system", "content": system}]
    return tuple(messages + [{"role": "user", "content": text}])


def cost(usage):
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return ((usage["prompt_tokens"] - cached) * PREFILL + cached * CACHED
            + usage["completion_tokens"] * SAMPLE) / 1e6


def parse_json(text):
    if text is None:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


class Client:
    def __init__(self, root: Path, budget_usd: float, workers: int):
        self.cache_path = root / "tinker-cache.jsonl"
        self.usage_path = root / "tinker-usage.jsonl"
        self.budget = budget_usd
        self.workers = workers
        self.lock = threading.Lock()
        self.headers = {"Authorization": f"Bearer {os.environ['TINKER_API_KEY']}",
                        "Content-Type": "application/json", "User-Agent": "pangram-rubrics/0.1"}
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.open():
                row = json.loads(line)
                self.cache[row["key"]] = row["content"]
        self.spent = 0.0
        if self.usage_path.exists():
            self.spent = sum(json.loads(line)["usd"] for line in self.usage_path.open())

    def post(self, call):
        payload = {"model": MODEL, "messages": list(call.messages), "max_completion_tokens": call.max_tokens,
                   "temperature": call.temperature, "reasoning_effort": call.effort}
        for attempt in range(6):
            try:
                req = Request(URL, json.dumps(payload).encode(), self.headers)
                with urlopen(req, timeout=180) as response:
                    return json.load(response)
            except (HTTPError, URLError, TimeoutError, ConnectionError, ValueError) as exc:
                status = getattr(exc, "code", None)
                if status is not None and status < 500 and status != 429:
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))
        raise RuntimeError(f"Tinker request failed after retries ({call.tag})")

    def __call__(self, call: Call):
        key = call.key()
        if key in self.cache:
            return self.cache[key]
        if self.spent >= self.budget:
            raise BudgetExceeded(f"spent ${self.spent:.2f} of ${self.budget:.2f}")
        data = self.post(call)
        choice = data["choices"][0]
        content = choice["message"]["content"] if choice["finish_reason"] in ("stop", "length") else None
        usd = cost(data["usage"])
        with self.lock:
            self.spent += usd
            self.cache[key] = content
            with self.usage_path.open("a") as f:
                f.write(json.dumps({"tag": call.tag, "at": time.time(), "usd": usd, **{
                    k: data["usage"].get(k) for k in ("prompt_tokens", "completion_tokens")},
                    "cached": (data["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)}) + "\n")
            with self.cache_path.open("a") as f:
                f.write(json.dumps({"key": key, "tag": call.tag, "content": content}) + "\n")
        return content

    def map(self, calls: list, desc: str):
        results = [None] * len(calls)
        todo = []
        for i, call in enumerate(calls):
            key = call.key()
            if key in self.cache:
                results[i] = self.cache[key]
            else:
                todo.append(i)
        if not todo:
            return results
        start = self.spent
        with ThreadPoolExecutor(self.workers) as pool, tqdm(total=len(todo), desc=desc) as bar:
            futures = {pool.submit(self, calls[i]): i for i in todo}
            for future in as_completed(futures):
                try:
                    results[futures[future]] = future.result()
                except BudgetExceeded:
                    for other in futures:
                        other.cancel()
                    raise
                except Exception as exc:
                    tqdm.write(f"call failed: {exc}")
                bar.set_postfix(usd=f"{self.spent - start:.2f}", total=f"{self.spent:.2f}")
                bar.update()
        return results
