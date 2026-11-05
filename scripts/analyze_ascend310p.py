"""按真实压测时间窗口关联 NPU 采样，并核对原生参考转写。"""

import collections
import json
import re
from pathlib import Path

import numpy as np
import typer

from benchmark_ascend310p import metrics

app = typer.Typer(add_completion=False)


def resources(text):
    pattern = r"^\|\s*(\d+)\s+(\d+)\s*\|[^|]+\|\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s*\|"
    return {int(device): {"util": int(util), "memory_mib": int(used), "total_mib": int(total)}
            for chip, device, util, used, total in re.findall(pattern, text, re.MULTILINE)}


@app.command()
def main(
    directory: Path = typer.Argument(..., exists=True),
    output: Path = typer.Option(...),
    reference: Path | None = typer.Option(None, exists=True),
):
    metadata = json.loads((directory / "metadata.json").read_text())
    rounds = [json.loads(r) for r in (directory / "raw.jsonl").read_text().splitlines()]
    samples = [json.loads(r) for r in (directory / "resources.jsonl").read_text().splitlines()]
    oracle = {r["pcm_sha256"]: r["transcript"] for r in json.loads(reference.read_text())} if reference else {}
    hashes = {r["name"]: r["sha256"] for r in metadata["inputs"]}
    groups = collections.defaultdict(list)
    for row in rounds:
        groups[row["case"], row["clients"]].append(row)
    summaries = []
    for (case, clients), rows in groups.items():
        records = [r for row in rows for r in row["records"]]
        stats = {"case": case, "clients": clients, **metrics(records, sum(r["elapsed_s"] for r in rows)),
                 "round_throughput_x": [r["throughput_x"] for r in rows],
                 "median_throughput_x": float(np.median([r["throughput_x"] for r in rows]))}
        matched = [r for r in records if hashes.get(r["input"]) in oracle]
        stats["reference_checked"] = len(matched)
        stats["reference_mismatches"] = sum(r["transcript"] != oracle[hashes[r["input"]]] for r in matched)
        devices = collections.defaultdict(list)
        for sample in samples:
            if any(r["started_unix"] <= sample["time_unix"] <= r["ended_unix"] for r in rows):
                for device, values in resources(sample["npu_smi"]).items():
                    devices[device].append(values)
        stats["devices"] = {str(device): {
            "samples": len(values), "util_p50": float(np.median([v["util"] for v in values])),
            "util_p95": float(np.percentile([v["util"] for v in values], 95)),
            "util_max": max(v["util"] for v in values),
            "memory_peak_mib": max(v["memory_mib"] for v in values),
        } for device, values in devices.items()}
        summaries.append(stats)
    output.write_text(json.dumps({"metadata": metadata, "summaries": summaries}, ensure_ascii=False, indent=2))
    typer.echo(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
