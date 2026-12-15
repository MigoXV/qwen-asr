"""Fetch a reproducible, paired experiment manifest from the private Hub."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import random
import time
import unicodedata
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPCookieProcessor, Request, build_opener


REPO = "ulang/power-electronics-reviewed-speech-clean-10h-train-val-v2"
REVISION = "e16dc6f4c4a0e2aed0d4df5a6489511db351f582"
DOMAIN = "这是电力电子领域的语音。请按实际听到的内容转写，以下术语仅用于识别参考。"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def fetch_full_split(request, files, output: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as parquet

    def download_shard(item):
        name = item["rfilename"]
        size = item["size"]
        route = f"/datasets/{REPO}/resolve/{REVISION}/{quote(name)}"
        pieces = []
        for offset in range(0, size, 1024 * 1024):
            end = min(size, offset + 1024 * 1024)
            chunk = request(route, headers={"Range": f"bytes={offset}-{end - 1}"})
            if len(chunk) != end - offset:
                raise ValueError(f"Unexpected byte range length for {name}")
            pieces.append(chunk)
        raw = b"".join(pieces)
        if sha256(raw).hexdigest() != item["lfs"]["sha256"]:
            raise ValueError(f"Parquet checksum mismatch for {name}")
        table = parquet.read_table(pa.BufferReader(raw), columns=["id", "audio", "text", "duration_seconds", "keyword"])
        return name, table.to_pylist()

    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    selections = []
    glossary = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for shard, (path, records) in enumerate(pool.map(download_shard, files), 1):
            for offset, item in enumerate(records):
                term = (item["keyword"] or "").strip()
                key = normalize(term)
                target = term if term and key in normalize(item["text"] or "") else None
                if target:
                    glossary.setdefault(key, target)
                identifier = f"sample-{len(selections) + 1:03}"
                raw = item["audio"]["bytes"]
                if not raw or raw[:4] not in {b"RIFF", b"RF64"}:
                    raise ValueError(f"Expected embedded WAV for {identifier}")
                path_audio = f"audio/{identifier}.wav"
                (output / path_audio).write_bytes(raw)
                selections.append({
                    "id": identifier, "audio": path_audio, "sha256": sha256(raw).hexdigest(),
                    "source_id": item["id"], "reference": item["text"], "keyword": term, "target": target,
                    "duration": item["duration_seconds"], "path": path, "row": offset,
                })
            print(f"取得 {shard}/{len(files)} 个验证分片，共 {len(selections)} 条", flush=True)
    return {"dataset": REPO, "revision": REVISION, "seed": None, "context": DOMAIN,
            "terms": list(glossary.values()), "samples": selections}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--endpoint", default="http://192.168.0.223:49888")
    parser.add_argument("--all", action="store_true", help="Keep every validation row and build one shared glossary.")
    args = parser.parse_args()
    session = build_opener(HTTPCookieProcessor(CookieJar()))

    def request(route, body=None, *, headers=None):
        payload = json.dumps(body).encode() if body is not None else None
        request_headers = {**(headers or {}), **({"Content-Type": "application/json"} if payload else {})}
        req = Request(
            args.endpoint.rstrip("/") + route, data=payload,
            headers=request_headers,
        )
        for attempt in range(4):
            try:
                with session.open(req, timeout=45) as response:
                    return response.read()
            except HTTPError as error:
                if error.code not in {429, 502, 503, 504} or attempt == 3:
                    raise RuntimeError(f"Hub HTTP {error.code} on {route}") from None
                time.sleep(max(2 ** attempt, int(error.headers.get("Retry-After", "0") or 0)))

    request("/api/auth/login", {
        "username": os.environ["DEMO_HUB_USER"], "password": os.environ["DEMO_HUB_PASSWORD"],
    })
    meta = json.loads(request(f"/api/datasets/{REPO}/revision/{REVISION}"))
    shards = sorted((
        item for item in meta["siblings"]
        if item["rfilename"].startswith("data/validation/") and item["rfilename"].endswith(".parquet")
    ), key=lambda item: item["rfilename"])
    if args.all:
        manifest = fetch_full_split(request, shards, args.output)
        (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    files = [item["rfilename"] for item in shards]
    route = f"/api/dataset-viewer/{REPO}/rows"
    candidates = []
    for path in files:
        offset = 0
        while True:
            page = json.loads(request(route, {
                "path": path, "revision": REVISION, "offset": offset, "limit": 100,
            }))
            columns = page["columns"]
            for index, values in enumerate(page["rows"], offset):
                item = dict(zip(columns, values, strict=True))
                if item["id"] and item["text"] and 1 <= item["duration_seconds"] <= 30:
                    candidates.append({
                        "source_id": item["id"], "reference": item["text"], "keyword": item["keyword"] or "",
                        "duration": item["duration_seconds"], "path": path, "row": index,
                        "audio_column": columns.index("audio"),
                    })
            if not page["has_more"]:
                break
            offset += len(page["rows"])
    selected = []
    glossary = {}
    candidates = list({row["source_id"]: row for row in candidates}.values())
    random.Random(42).shuffle(candidates)
    for row in candidates:
        term = normalize(row["keyword"].strip())
        if term and term not in glossary and term in normalize(row["reference"]):
            glossary[term] = row["keyword"].strip()
            selected.append({**row, "target": glossary[term]})
        if len(selected) == 16:
            break
    controls = [
        {**row, "target": None} for row in candidates
        if not any(term in normalize(row["reference"]) for term in glossary)
    ][:4]
    if len(selected) != 16 or len(controls) != 4:
        raise ValueError("Validation split does not contain enough eligible examples")
    rows = [*selected, *controls]
    print(f"验证集样本 {len(rows)} 条，统一词表 {len(glossary)} 个术语", flush=True)
    (args.output / "audio").mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, 1):
        row["id"] = f"sample-{index:02}"
        row["audio"] = f"audio/{row['id']}.wav"
        raw = request(route, {
            "path": row["path"], "revision": REVISION, "offset": row["row"], "limit": 1,
            "audio": {"row": 0, "column": row.pop("audio_column")},
        })
        if raw[:4] not in {b"RIFF", b"RF64"}:
            raise ValueError(f"Expected WAV audio for {row['id']}")
        (args.output / row["audio"]).write_bytes(raw)
        row["sha256"] = sha256(raw).hexdigest()

        print(f"取得验证样本 {index}/{len(rows)}", flush=True)
    manifest = {
        "dataset": REPO, "revision": REVISION, "seed": 42, "context": DOMAIN,
        "terms": list(glossary.values()), "samples": rows,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
