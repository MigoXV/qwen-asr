"""Run every validation pair, then rescore the strongest corrections in detail."""

import argparse
import asyncio
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path

from asr_logits_demo.distributions import DetailedComparison, compare_detailed, gather
from asr_logits_demo.engine import DirectEngine, MODEL_LABEL, context_text, decode_audio
from asr_logits_demo.report import measure, normalize, summarize, summarize_distributions, write_json


def screen_metrics(sample, result, reference_logprobs):
    metrics = result["metrics"]
    term = result["result"].get("term_score")
    reference_gain = (reference_logprobs[1] - reference_logprobs[0]) / math.log(2)
    selection = {
        "corrected": metrics["baseline"]["hit"] is False and metrics["contextual"]["hit"] is True,
        "regressed": metrics["baseline"]["hit"] is True and metrics["contextual"]["hit"] is False,
        "edits_removed": metrics["baseline"]["edits"] - metrics["contextual"]["edits"],
        "reference_gain_bits": reference_gain,
    }
    if term:
        first, second = (term[name]["logprob"] for name in ("baseline", "contextual"))
        selection.update({
            "term_p": [math.exp(first), math.exp(second)],
            "term_gain_bits": (second - first) / math.log(2),
        })
    return {**sample, **result, "screening": selection}


def ranked_by_term_gain(rows):
    scored = [row for row in rows if "term_p" in row["screening"]]
    return sorted(scored, key=lambda row: (
        row["screening"]["term_p"][1] - row["screening"]["term_p"][0],
        row["screening"]["term_gain_bits"], row["screening"]["edits_removed"],
    ), reverse=True)


def choose_cases(rows):
    corrected = [row for row in ranked_by_term_gain(rows) if row["screening"]["corrected"]]
    gain = sorted((row for row in corrected if row["screening"]["term_p"][1] >= 0.25),
                  key=lambda row: row["screening"]["term_gain_bits"], reverse=True)
    reference = sorted((row for row in corrected if row["screening"]["edits_removed"] >= 0),
                       key=lambda row: row["screening"]["reference_gain_bits"], reverse=True)
    selected = {}

    def pick(row, reason):
        case = selected.setdefault(row["id"], {**row, "highlight_reasons": []})
        case["highlight_reasons"].append(reason)

    for row in corrected[:4]:
        pick(row, "实际转写纠正，术语概率百分点增幅靠前")
    if gain:
        pick(gain[0], "实际转写纠正，且上下文组概率至少为 25% 的最大术语概率倍数")
    if reference:
        pick(reference[0], "实际转写纠正，且整句参考概率增幅最大")
    for row in corrected:
        if len(selected) >= 6:
            break
        if row["id"] not in selected:
            pick(row, "实际转写纠正，术语概率百分点增幅靠前")
    return list(selected.values())


def read_audio(root, row):
    raw = (root / row["audio"]).read_bytes()
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Audio checksum mismatch for {row['id']}")
    return decode_audio(raw)


async def detail_case(engine, root, row, context, terms):
    def progress(stage, done, total):
        if done == total:
            print(f"{row['id']} 详细分析 {stage} {done}/{total}", flush=True)

    return await compare_detailed(engine, read_audio(root, row), context, terms,
                                  reference=row["reference"], target=row["target"], progress=progress)


async def rank_existing(manifest_path: Path, model: Path, limit: int):
    root = manifest_path.parent
    screening = json.loads((root / "screening.json").read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (screening["summary"]["complete"] != len(manifest["samples"])
            or any(screening[key] != manifest[key] for key in ("dataset", "revision", "context", "terms"))
            or {row["id"]: row["sha256"] for row in screening["samples"]}
            != {row["id"]: row["sha256"] for row in manifest["samples"]}):
        raise ValueError("The screening results do not match the complete manifest")
    ranked = ranked_by_term_gain(screening["samples"])[:limit]
    if len(ranked) != limit:
        raise ValueError(f"Requested {limit} cases, but only {len(ranked)} scored cases are available")

    cached = {}
    for path in (root / "highlights.json", root / f"top-{limit}.partial.json"):
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if all(data.get(key) == screening[key] for key in ("dataset", "revision", "context", "terms", "runtime")):
            cached.update({row["id"]: row for row in data["samples"]
                           if row.get("result", {}).get("detail")})
    context, terms = screening["context"], screening["terms"]
    metadata = {key: value for key, value in screening.items() if key not in {"samples", "summary"}}
    metadata.update(format_version=2, ranking_metric="term_probability_delta",
                    screening_summary=screening["summary"], created_at=datetime.now(timezone.utc).isoformat())
    chosen = []
    engine = None
    try:
        for rank, candidate in enumerate(ranked, 1):
            prior = cached.get(candidate["id"])
            if prior and prior["sha256"] == candidate["sha256"]:
                result = prior["result"]
            else:
                if engine is None:
                    engine = DirectEngine(model.resolve())
                result = await detail_case(engine, root, candidate, context, terms)
            metrics = measure(candidate, result, terms)
            if any(metrics[name]["hit"] != candidate["metrics"][name]["hit"] for name in ("baseline", "contextual")):
                raise RuntimeError(f"{candidate['id']} did not reproduce its screened term outcomes")
            chosen.append({**candidate, "rank": rank, "result": result, "metrics": metrics,
                           "highlight_reasons": ["按术语联合概率的百分点增幅降序入选"]})
            write_json(root / f"top-{limit}.partial.json", {**metadata, "samples": chosen})
            print(f"排序病例 {rank}/{limit} {candidate['id']} {candidate['target']}", flush=True)
        write_json(root / f"top-{limit}.json", {
            **metadata, "samples": chosen, "summary": summarize(chosen),
            "distribution_summary": summarize_distributions(chosen),
        })
    finally:
        if engine is not None:
            engine.close()


async def run(manifest_path: Path, model: Path):
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    context, terms = manifest["context"], manifest["terms"]
    engine = DirectEngine(model.resolve())
    rows = []
    common_context = context_text(context, terms)
    metadata = {key: value for key, value in manifest.items() if key != "samples"}
    metadata.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime": {"model": MODEL_LABEL, "dtype": "float16", "vllm": version("vllm"),
                    "torch": version("torch"), "logprobs": "raw_logprobs", "decoding": "greedy"},
    })
    try:
        context_length = len(engine.tokenizer.encode(engine.prompt(common_context), add_special_tokens=False))
        print(f"共享词表 {len(terms)} 项，上下文模板 {context_length} token", flush=True)

        async def screen(row):
            audio = await asyncio.to_thread(read_audio, root, row)
            ref = row["reference"]
            target = row["target"]
            comparison = await gather(engine.transcribe(audio, ""), engine.transcribe(audio, common_context))
            result = dict(zip(("baseline", "contextual"), comparison, strict=True))
            metrics = measure(row, result, terms)
            scorer = DetailedComparison(engine, audio, common_context)
            ids = scorer.encode(ref)
            ref_logprobs = await gather(*(scorer.sequence_logprob(side, ids) for side in range(2)))
            if target:
                term_ref = ref
                if target.casefold() not in ref.casefold():
                    term_ref, target = normalize(ref), normalize(target)
                scores = await gather(engine.score_term(audio, "", term_ref, target),
                                      engine.score_term(audio, common_context, term_ref, target))
                result["term_score"] = dict(zip(("baseline", "contextual"), scores, strict=True))
            for condition in ("baseline", "contextual"):
                result[condition].pop("steps")
            return screen_metrics(row, {"result": result, "metrics": metrics,
                                        "reference_logprobs": ref_logprobs}, ref_logprobs)

        configured = manifest["samples"]
        for offset in range(0, len(configured), 6):
            batch = configured[offset:offset + 6]
            outcomes = await asyncio.gather(*(screen(row) for row in batch), return_exceptions=True)
            for row, outcome in zip(batch, outcomes, strict=True):
                if isinstance(outcome, Exception):
                    print(f"筛选失败 {row['id']}: {outcome}", flush=True)
                    rows.append({**row, "error": str(outcome)})
                else:
                    rows.append(outcome)
            print(f"全量对照 {len(rows)}/{len(configured)}", flush=True)

        # Rows with a label absent in the reference still contribute to character error rate.
        # Only count an insertion if that glossary entry is absent in its reference.
        for row in rows:
            if "metrics" in row and not row["target"]:
                ref = normalize(row["reference"])
                for condition in ("baseline", "contextual"):
                    entries = row["metrics"][condition]["inserts"]
                    row["metrics"][condition]["inserts"] = [term for term in entries if normalize(term) not in ref]
        screening_summary = summarize(rows)
        complete = [row for row in rows if "screening" in row]
        screening_summary.update({
            "term_corrections": sum(row["screening"]["corrected"] for row in complete),
            "term_regressions": sum(row["screening"]["regressed"] for row in complete),
        })
        write_json(root / "screening.json", {**metadata, "summary": screening_summary, "samples": rows})
        if len(complete) != len(configured):
            raise RuntimeError(f"Only {len(complete)}/{len(configured)} validation rows completed")

        chosen = choose_cases(rows)
        if not chosen:
            raise RuntimeError("No corrected terms available for detailed analysis")
        for row in chosen:
            row["result"] = await detail_case(engine, root, row, context, terms)
            print(f"入选样本 {row['id']} 详细分析完成", flush=True)
        write_json(root / "highlights.json", {
            **metadata, "format_version": 2, "screening_summary": screening_summary,
            "summary": summarize(chosen), "distribution_summary": summarize_distributions(chosen),
            "samples": chosen,
        })
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--top-ranked", type=int, help="Reuse the existing complete scan and detail the largest term probability gains.")
    args = parser.parse_args()
    if args.top_ranked is None:
        asyncio.run(run(args.manifest, args.model))
    elif args.top_ranked > 0:
        asyncio.run(rank_existing(args.manifest, args.model, args.top_ranked))
    else:
        parser.error("--top-ranked must be positive")
