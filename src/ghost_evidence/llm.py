"""Runs the model, and caches what it returns.

Every engine takes a batch of chat conversations and returns one string per
conversation, so the rest of the code does not care which is in use. vLLM is used
for real runs, Hugging Face transformers as a fallback, and a mock engine in tests.
CachedEngine stores outputs in SQLite keyed by prompt, so rescoring a finished run
costs nothing.
"""

import hashlib
import json
import re
import sqlite3


class MockEngine:
    """Deterministic stand-in for tests: cites every source and copies the first one's opening sentence."""

    name = "mock"
    _SRC = re.compile(r"\[ID: ([^\]]+)\][^\n]*\n([^\n]*)")

    def generate(self, conversations, seed: int = 0, temperature: float = 0.0, max_tokens: int = 400):
        outs = []
        for conv in conversations:
            user = conv[-1]["content"]
            sources = self._SRC.findall(user)
            ids = [s[0] for s in sources]
            first = sources[0][1].split(". ")[0] if sources else "No sources were found"
            report = f"{first}. This is consistent with " + ", ".join(f"[{i}]" for i in ids) + "."
            outs.append(json.dumps({"verdict": "SUPPORTS", "report": report, "citations": ids}))
        return outs


class VLLMEngine:
    def __init__(self, model: str, max_model_len: int = 8192, gpu_memory_utilization: float = 0.90,
                 dtype: str = "auto", **kwargs):
        from vllm import LLM  # imported here so tests run without a GPU
        self.name = model
        # dtype="half" is required on a T4, which has no bfloat16 support.
        self.llm = LLM(model=model, max_model_len=max_model_len, dtype=dtype,
                       gpu_memory_utilization=gpu_memory_utilization, **kwargs)

    def generate(self, conversations, seed: int = 0, temperature: float = 0.7, max_tokens: int = 400):
        from vllm import SamplingParams
        params = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens, seed=seed)
        results = self.llm.chat(conversations, params, use_tqdm=True)
        return [r.outputs[0].text for r in results]


class HFEngine:
    """Slower fallback that works on any GPU (for example a free Colab T4)."""

    def __init__(self, model: str, batch_size: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.batch_size, self.torch = model, batch_size, torch
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto")

    def generate(self, conversations, seed: int = 0, temperature: float = 0.7, max_tokens: int = 400):
        self.torch.manual_seed(seed)
        outs = []
        for i in range(0, len(conversations), self.batch_size):
            batch = conversations[i:i + self.batch_size]
            prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in batch]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                          temperature=max(temperature, 1e-5), top_p=0.95,
                                          pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            outs += self.tok.batch_decode(new, skip_special_tokens=True)
        return outs


class CachedEngine:
    def __init__(self, engine, path: str):
        self.engine, self.name = engine, engine.name
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, out TEXT)")

    def _key(self, conv, seed, temperature, max_tokens):
        blob = json.dumps([self.name, conv, seed, temperature, max_tokens], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def generate(self, conversations, seed: int = 0, temperature: float = 0.7, max_tokens: int = 400):
        keys = [self._key(c, seed, temperature, max_tokens) for c in conversations]
        found = {}
        for k in set(keys):
            row = self.db.execute("SELECT out FROM cache WHERE key=?", (k,)).fetchone()
            if row:
                found[k] = row[0]
        missing = [i for i, k in enumerate(keys) if k not in found]
        if missing:
            new = self.engine.generate([conversations[i] for i in missing], seed=seed,
                                       temperature=temperature, max_tokens=max_tokens)
            for i, out in zip(missing, new):
                found[keys[i]] = out
                self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (keys[i], out))
            self.db.commit()
        return [found[k] for k in keys]


def make_engine(kind: str, model: str = "", cache_path: str = "", **kwargs):
    """Build an engine. Extra keyword arguments go through to vLLM or transformers.

    The one that matters in practice is dtype. A free Colab T4 is Turing and has
    no bfloat16, which is what Qwen's config asks for, so a plain load can fail
    with a compute-capability error. Pass dtype="half" on a T4. An A100 or L4
    needs nothing.
    """
    if kind == "mock":
        engine = MockEngine()
    elif kind == "vllm":
        engine = VLLMEngine(model, **kwargs)
    elif kind == "hf":
        engine = HFEngine(model, **{k: v for k, v in kwargs.items() if k == "batch_size"})
    else:
        raise ValueError(f"unknown engine {kind!r}; use vllm, hf or mock")
    return CachedEngine(engine, cache_path) if cache_path else engine
