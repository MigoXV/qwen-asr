"""Compare complete token paths and raw next-token distributions."""

import asyncio
from collections.abc import Callable
from hashlib import sha256
import math

import numpy as np

from asr_logits_demo.engine import MAX_TOKENS, TOP_K, DirectEngine, context_text


BEAM_WIDTH = 16
WIDER_BEAM = 32
BITS = math.log(2)


def distribution_metrics(p: np.ndarray, q: np.ndarray) -> dict:
    def entropy(values):
        positive = values[values > 0]
        return -float(np.sum(positive * np.log2(positive)))

    first, second = entropy(p), entropy(q)
    js = entropy((p + q) / 2) - (first + second) / 2
    return {
        "entropy_baseline": first, "entropy_contextual": second, "delta_entropy": second - first,
        "js": max(0.0, js), "tv": float(np.abs(p - q).sum() / 2),
    }


async def gather(*operations):
    tasks = [asyncio.create_task(operation) for operation in operations]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class DetailedComparison:
    def __init__(self, engine: DirectEngine, audio: np.ndarray, context: str):
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        self.engine = engine
        self.audio = {"audio": [audio]}
        self.audio_ids = {"audio": [sha256(memoryview(audio)).hexdigest()]}
        self.tokenizer = engine.tokenizer
        self.eos = self.tokenizer.eos_token_id
        if self.eos is None:
            raise ValueError("The model tokenizer has no EOS token")
        self.vocab_size = engine.engine.model_config.get_vocab_size()
        self.prompts = [self.encode(engine.prompt(value)) for value in ("", context)]
        self.output_kind = RequestOutputKind.FINAL_ONLY
        self.sampling_params = SamplingParams
        self.score_params = self.params(prompt_logprobs=0)
        self.full_params = self.params(logprobs=self.vocab_size, flat_logprobs=True)

    def encode(self, value: str) -> list[int]:
        return self.tokenizer.encode(value, add_special_tokens=False)

    def decode(self, ids: list[int], *, skip_special: bool = False) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special, clean_up_tokenization_spaces=False)

    def params(self, **options):
        return self.sampling_params(
            temperature=0, max_tokens=1, output_kind=self.output_kind, detokenize=False, **options,
        )

    async def request(self, condition: int, suffix, params):
        return await self.engine.generate({
            "prompt_token_ids": self.prompts[condition] + list(suffix),
            "multi_modal_data": self.audio,
            "multi_modal_uuids": self.audio_ids,
        }, params=params)

    async def search(self, condition: int, width: int) -> set[str]:
        params = self.params(logprobs=2 * width)
        active = [(0.0, ())]
        completed = {}
        for _ in range(MAX_TOKENS):
            expanded = []
            outputs = await gather(*(self.request(condition, ids, params) for _, ids in active))
            for (previous, ids), output in zip(active, outputs, strict=True):
                for token, value in output.outputs[0].logprobs[0].items():
                    total = previous + value.logprob
                    if token == self.eos:
                        text = self.decode(list(ids), skip_special=True).strip()
                        if text and total > completed.get(text, -math.inf):
                            completed[text] = total
                    else:
                        expanded.append((total, (*ids, token)))
            active = sorted(expanded, reverse=True)[:width]
            best = sorted(completed.values(), reverse=True)
            if not active or (len(best) >= width and best[width - 1] >= active[0][0]):
                break
        return set(sorted(completed, key=lambda text: (-completed[text], text))[:width])

    async def sequence_logprob(self, condition: int, ids: list[int]) -> float:
        suffix = [*ids, self.eos]
        output = await self.request(condition, suffix, self.score_params)
        if list(output.prompt_token_ids[-len(suffix):]) != suffix:
            raise RuntimeError("Audio preprocessing changed the candidate suffix")
        return math.fsum(output.prompt_logprobs[i - len(suffix)][token].logprob
                         for i, token in enumerate(suffix))

    async def candidates(self, progress: Callable) -> dict:
        sources = []
        for condition in range(2):
            progress("beam", condition, 2)
            found = await self.search(condition, BEAM_WIDTH)
            if len(found) < TOP_K:
                found.update(await self.search(condition, WIDER_BEAM))
            sources.append(found)
        progress("beam", 2, 2)
        pool = {}
        for text in sorted(set.union(*sources)):
            path = tuple(self.encode(text))
            pool.setdefault(path, text)
        if len(pool) < TOP_K:
            raise RuntimeError(f"Only {len(pool)} complete sentence candidates were found")
        scored = []
        paths_and_texts = list(pool.items())
        progress("score", 0, len(pool))
        for offset in range(0, len(pool), 4):
            batch = paths_and_texts[offset:offset + 4]
            paths = [list(ids) for ids, _ in batch]
            values = await gather(*(self.sequence_logprob(j, path) for path in paths for j in range(2)))
            for index, (ids, text) in enumerate(batch):
                first, second = values[index * 2:index * 2 + 2]
                scored.append({
                    "text": text, "tokens": len(ids) + 1, "logp": [first, second],
                    "p": [math.exp(first), math.exp(second)], "ranks": [None, None],
                })
            progress("score", min(offset + 4, len(pool)), len(pool))
        # Only one canonical token path per displayed transcript.
        for condition in range(2):
            ordered = sorted(scored, key=lambda row: (-row["logp"][condition], row["text"]))
            for rank, row in enumerate(ordered[:TOP_K], 1):
                row["ranks"][condition] = rank
        rows = [row for row in scored if any(row["ranks"])]
        rows.sort(key=lambda row: (min(rank for rank in row["ranks"] if rank), row["text"]))
        p = np.array([row["p"] for row in rows], dtype=np.float64).T
        mass = p.sum(axis=1)
        if np.any(mass > 1 + 1e-5):
            raise RuntimeError("Mutually exclusive candidate probabilities exceed 1")
        other = np.maximum(0, 1 - mass)
        distributions = np.column_stack([p, other])
        distributions /= distributions.sum(axis=1, keepdims=True)
        return {
            "rows": rows, "pool_size": len(pool), "beam_width": BEAM_WIDTH,
            "top10_mass": [math.fsum(row["p"][j] for row in rows if row["ranks"][j]) for j in range(2)],
            "union_mass": mass.tolist(), "other_mass": other.tolist(),
            **distribution_metrics(*distributions),
        }

    async def next_distribution(self, condition: int, prefix: list[int]) -> np.ndarray:
        output = await self.request(condition, prefix, self.full_params)
        raw = output.outputs[0].logprobs
        # The sampled token is first, followed by the full vocabulary ordered by probability.
        begin, end = raw.start_indices[0] + 1, raw.end_indices[0]
        ids = np.asarray(raw.token_ids[begin:end], dtype=np.int64)
        if len(ids) != self.vocab_size or np.unique(ids).size != self.vocab_size:
            raise RuntimeError("vLLM did not return every vocabulary entry")
        logs = np.empty(self.vocab_size, dtype=np.float64)
        logs[ids] = raw.logprobs[begin:end]
        return logs

    def token_label(self, token: int, prefix: list[int], before: str) -> str:
        if token == self.eos:
            return "〈结束〉"
        continuation = self.decode([*prefix, token])
        if continuation.startswith(before):
            text = continuation[len(before):]
            if text and "\ufffd" not in text:
                return text
        return self.tokenizer.convert_ids_to_tokens(token) or f"#{token}"

    def token_pair(self, first: np.ndarray, second: np.ndarray, prefix: list[int], target: int) -> dict:
        p, q = np.exp(first), np.exp(second)
        if not np.allclose([p.sum(), q.sum()], 1, atol=2e-6, rtol=0):
            raise RuntimeError("Raw vocabulary probabilities failed the normalization check")
        top = [np.argsort(-values, kind="stable")[:TOP_K].tolist() for values in (first, second)]
        before = self.decode(prefix)
        rows = []
        for token in dict.fromkeys([*top[0], *top[1], target]):
            rows.append({
                "id": token, "text": self.token_label(token, prefix, before),
                "p": [float(p[token]), float(q[token])],
                "ranks": [int(np.count_nonzero(values > values[token]) + 1) for values in (first, second)],
                "top": [token in ids for ids in top],
            })
        return {
            "prefix": before, "target": target, "rows": rows,
            "top10_mass": [float(values[ids].sum()) for values, ids in zip((p, q), top, strict=True)],
            "information": [-float(first[target]) / BITS, -float(second[target]) / BITS],
            **distribution_metrics(p / p.sum(), q / q.sum()),
        }

    async def run(self, reference: str, result: dict, progress: Callable) -> dict:
        sentences = await self.candidates(progress)
        if reference:
            path = "reference"
        else:
            path = "baseline"
            reference = result["baseline"]["text"]
        ids = [*self.encode(reference), self.eos]
        steps = []
        progress("tokens", 0, len(ids))
        for index, target in enumerate(ids):
            prefix = ids[:index]
            logs = await gather(*(self.next_distribution(j, prefix) for j in range(2)))
            steps.append(self.token_pair(*logs, prefix, target))
            progress("tokens", index + 1, len(ids))
        return {
            "sentences": sentences, "steps": steps, "path": path,
            "summary": summarize_steps(steps),
        }


def summarize_steps(steps: list[dict]) -> dict:
    return {
        "positions": len(steps),
        "information": [math.fsum(step["information"][j] for step in steps) for j in range(2)],
        **{key: math.fsum(step[key] for step in steps) / len(steps)
           for key in ("entropy_baseline", "entropy_contextual", "delta_entropy", "js", "tv")},
    }


async def compare_detailed(engine, audio, domain, terms, *, reference="", target=None, progress=lambda *_: None):
    progress("quick", 0, 1)
    result = await engine.compare(audio, domain, terms, reference=reference, target=target)
    result["detail"] = await DetailedComparison(engine, audio, context_text(domain, terms)).run(
        reference, result, progress,
    )
    return result
