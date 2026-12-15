"""Metrics and atomic publication of a precomputed comparison."""

import json
import math
from pathlib import Path
import unicodedata
from uuid import uuid4


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def characters(text: str) -> str:
    return "".join(
        char for char in normalize(text)
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for index, char in enumerate(left, 1):
        current = [index]
        for column, other in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[column] + 1, previous[column - 1] + (char != other)))
        previous = current
    return previous[-1]


def measure(sample: dict, result: dict, terms: list[str]) -> dict:
    target = sample["target"]
    reference = characters(sample["reference"])
    scores: dict = {"reference_length": len(reference)}
    for condition in ("baseline", "contextual"):
        text = result[condition]["text"]
        scores[condition] = {
            "edits": edit_distance(reference, characters(text)),
            "hit": normalize(target) in normalize(text) if target else None,
            "inserts": [term for term in terms if normalize(term) in normalize(text)] if not target else [],
        }
    return scores


def summarize(samples: list[dict]) -> dict:
    complete = [row for row in samples if "metrics" in row]
    targets = [row for row in complete if row["target"]]
    controls = [row for row in complete if not row["target"]]
    reference_chars = sum(row["metrics"]["reference_length"] for row in complete)
    summary = {
        "total": len(samples), "complete": len(complete), "targets": len(targets),
        "controls": len(controls), "reference_chars": reference_chars,
    }
    for condition in ("baseline", "contextual"):
        edits = sum(row["metrics"][condition]["edits"] for row in complete)
        summary[condition] = {
            "cer": edits / reference_chars if reference_chars else None,
            "hits": sum(row["metrics"][condition]["hit"] for row in targets),
            "insertions": sum(bool(row["metrics"][condition]["inserts"]) for row in controls),
        }
    differences = [row["metrics"]["baseline"]["edits"] - row["metrics"]["contextual"]["edits"]
                   for row in complete]
    summary["improved"] = sum(delta > 0 for delta in differences)
    summary["unchanged"] = sum(delta == 0 for delta in differences)
    summary["regressed"] = sum(delta < 0 for delta in differences)
    return summary


def summarize_distributions(samples: list[dict]) -> dict:
    details = [row["result"]["detail"] for row in samples if "detail" in row.get("result", {})]
    positions = sum(item["summary"]["positions"] for item in details)
    result = {"samples": len(details), "positions": positions}
    if not positions:
        return result
    bits = [math.fsum(item["summary"]["information"][j] for item in details) for j in range(2)]
    changes = [item["summary"]["information"][1] - item["summary"]["information"][0] for item in details]
    fewer = sum(change < -0.001 for change in changes)
    more = sum(change > 0.001 for change in changes)
    return {
        **result, "information": bits, "bits_per_token": [total / positions for total in bits],
        "path_changes": {"less": fewer, "more": more, "stable": len(changes) - fewer - more},
        "mean_top10_mass": [
            math.fsum(item["sentences"]["top10_mass"][j] for item in details) / len(details) for j in range(2)
        ],
        **{key: math.fsum(item["summary"][key] * item["summary"]["positions"]
                          for item in details) / positions
           for key in ("entropy_baseline", "entropy_contextual", "delta_entropy", "js", "tv")},
    }


def probability_example(samples: list[dict]) -> dict | None:
    examples = []
    for row in samples:
        metrics = row.get("metrics")
        scores = row.get("result", {}).get("term_score")
        if not scores or not metrics or metrics["baseline"]["hit"] or not metrics["contextual"]["hit"]:
            continue
        baseline, contextual = scores["baseline"], scores["contextual"]
        difference = contextual["logprob"] - baseline["logprob"]
        if difference <= 0:
            continue
        first, second = max(
            zip(baseline["steps"], contextual["steps"], strict=True),
            key=lambda pair: pair[1]["logprob"] - pair[0]["logprob"],
        )
        token = next(entry for entry in second["candidates"] if entry["id"] == second["selected"])
        examples.append({
            "id": row["id"], "term": row["target"], "token": token["text"] or str(token["id"]),
            "before": next(entry["probability"] for entry in first["candidates"]
                           if entry["id"] == first["selected"]),
            "after": token["probability"], "delta_logprob": difference,
        })
    return max(examples, key=lambda example: example["delta_logprob"], default=None)


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
