"""从 Audio Harness 的 ai-meeting 派生 Qwen-ASR 测试工作流。"""

import argparse
import json
import ssl
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

MODEL = "ai-meeting-qwen-asr"
ENGINE = "qwen-asr-speaker-demo"


def meeting_document(document, engine_id):
    nodes = {node["id"]: node for node in document["nodes"]}
    edges = {(edge["target"]["node_id"], edge["target"]["port"]): edge for edge in document["edges"]}
    unused_embeddings = set()
    for node in document["nodes"]:
        if node["kind"] != "vector_search":
            continue
        node["config"].update(execution="dummy", include_embedding=False)
        edge = edges.get((node["id"], "embeddings"))
        if edge is not None:
            embedding_id = edge["source"]["node_id"]
            if nodes[embedding_id]["kind"] != "audio_embedding":
                raise ValueError("人物搜索需要来自音频向量化节点的输入")
            edge["source"] = edges[embedding_id, "segments"]["source"].copy()
            edge["target"]["port"] = "segments"
            unused_embeddings.add(embedding_id)

    used = {ref.get("node_id") for ref in (
        [edge["source"] for edge in document["edges"]] + [output["source"] for output in document["outputs"]]
    )}
    removed = unused_embeddings - used
    document["nodes"] = [node for node in document["nodes"] if node["id"] not in removed]
    document["edges"] = [edge for edge in document["edges"] if edge["target"]["node_id"] not in removed]
    for node_id in removed:
        (document.get("layout") or {}).pop(node_id, None)

    for node in document["nodes"]:
        if node["kind"] == "asr":
            node["engine_id"] = engine_id
        elif node["kind"] == "speaker_diarization":
            node.update(engine_id=None, execution="dummy")
            node["config"].update(min_batch_seconds=0, max_batch_seconds=30)
        elif node["kind"] == "semantic_vad":
            node["config"]["max_buffer_seconds"] = 30
        elif node["kind"] == "physical_vad":
            # 为 FireRed 的前置音频留出空间。
            config = node["config"]
            config["max_segment_seconds"] = min(config["max_segment_seconds"], 30 - config["speech_pre_roll_seconds"])
    return document


def configure(args):
    tls = ssl.create_default_context(cafile=args.ca_file) if args.ca_file else None

    def api(path, payload=None):
        request = Request(args.base_url.rstrip("/") + "/api/v1" + path,
                          data=None if payload is None else json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, context=tls, timeout=90) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"{exc.code} {path} {exc.read().decode()}") from exc

    workflows = {entry["slug"]: entry for entry in api("/audio-workflows")}
    if MODEL in workflows:
        raise ValueError(f"路由 {MODEL} 已存在，请在 Audio Harness 检查现有工作流")
    source = workflows.get("ai-meeting")
    if source is None or source["active_revision"] is None:
        raise ValueError("需要一份已发布的 ai-meeting 工作流")
    doc = api(f"/audio-workflows/{source['id']}/active")["document"]
    if not {"diarization_local", "speaker_transcript"} <= {o["name"] for o in doc["outputs"]}:
        raise ValueError("ai-meeting 缺少说话人输出")

    catalog = api("/engines?" + urlencode({"q": ENGINE}))
    engine = next((entry for entry in catalog["items"] if entry["slug"] == ENGINE), None)
    if engine is None:
        engine = api("/engines", {"slug": ENGINE, "name": "Qwen-ASR 说话人示例",
                                  "kind": "asr", "api": "ux_speech", "protocol": "grpc",
                                  "target": args.asr_target, "request_timeout_seconds": 60, "enabled": True})
    elif (engine["target"], engine["api"], engine["enabled"]) != (args.asr_target, "ux_speech", True):
        raise ValueError(f"已存在不同配置的引擎 {ENGINE}")

    workflow = api("/audio-workflows", {"slug": MODEL, "name": "Qwen-ASR 说话人转写验证",
                                        "document": meeting_document(doc, engine["id"])})
    path = f"/audio-workflows/{workflow['id']}"
    validated = api(path + "/validate", {})
    if not validated["valid"]:
        raise RuntimeError(f"工作流草稿校验失败 {validated['diagnostics']}")
    active = api(path + "/publish", {"expected_revision": workflow["draft_revision"]})
    print(json.dumps(active, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Audio Harness HTTP(S) 服务根地址")
    parser.add_argument("--ca-file")
    parser.add_argument("--asr-target", required=True, help="Audio Harness 可达的 Qwen-ASR gRPC host:port")
    configure(parser.parse_args())


if __name__ == "__main__":
    main()
