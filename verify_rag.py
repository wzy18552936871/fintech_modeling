"""验证向量库 RAG：bge-m3 向量化 -> Qdrant 入库 -> 检索。

纯标准库，无需装包。成功最后一行打印 RAG OK。
配置从项目根 .env 或环境变量读取：QDRANT_URL / OLLAMA_URL /
OLLAMA_EMBED_MODEL / QDRANT_COLLECTION。地址变量默认留空，必须自行填写。

English: Verify the vector-store RAG: bge-m3 embeddings -> Qdrant
ingestion -> retrieval. Pure standard library, nothing to install.
On success the last line prints RAG OK. Configuration is read from the
project-root .env or environment variables: QDRANT_URL / OLLAMA_URL /
OLLAMA_EMBED_MODEL / QDRANT_COLLECTION. Address variables are empty
by default and must be filled in by the user.
"""

import glob
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load_env_file():
    """Load project-root .env without overwriting system environment.

    中文：加载项目根 .env，且不覆盖系统环境变量。
    """
    path = os.path.join(ROOT, ".env")
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif value.startswith("#"):
            value = ""
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key and key not in os.environ:
            os.environ[key] = value


_load_env_file()
QDRANT_URL = os.environ.get("QDRANT_URL", "").strip().rstrip("/")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "").strip().rstrip("/")
MODEL = os.environ.get("OLLAMA_EMBED_MODEL") or "bge-m3"
COLLECTION = os.environ.get("QDRANT_COLLECTION") or "fintech_risk_kb"
QUESTIONS = [
    "PSI 超过多少要熔断暂停建模",
    "IV 多少以下特征要剔除",
    "OOT 评估为什么用时间外样本",
    "KS 和 AUC 多少算模型可用",
]


def http_json(method, url, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else {}


def chunk_markdown(text, source, max_chars=800):
    chunks, title, buf = [], os.path.basename(source), []

    def flush():
        body = "\n".join(buf).strip()
        for i in range(0, len(body), max_chars):
            if body:
                chunks.append({"source": source, "title": title, "text": body[i : i + max_chars]})
        buf.clear()

    for line in text.splitlines():
        if re.match(r"^#{1,3}\s", line):
            flush()
            title = line.lstrip("# ").strip()
        else:
            buf.append(line)
    flush()
    return chunks


def embed(texts):
    out = http_json(
        "POST", f"{OLLAMA_URL}/api/embed", {"model": MODEL, "input": texts}, timeout=300
    )
    return out["embeddings"]


def main():
    if not QDRANT_URL or not OLLAMA_URL:
        raise RuntimeError(
            "QDRANT_URL / OLLAMA_URL 未配置：请在项目根 .env 或环境变量中填写"
            "你自己的 Qdrant / Ollama 服务地址（仓库不预置地址）"
        )
    print(f"Qdrant / Ollama: 已从配置读取（地址不打印）  模型: {MODEL}")
    chunks = []
    for sub in ("references", "docs"):
        for path in sorted(glob.glob(os.path.join(ROOT, sub, "*.md"))):
            with open(path, encoding="utf-8") as f:
                chunks.extend(chunk_markdown(f.read(), os.path.relpath(path, ROOT)))
    print(f"知识块: {len(chunks)} 个，开始 bge-m3 向量化...")
    vectors = []
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]
    for i in range(0, len(texts), 32):
        vectors.extend(embed(texts[i : i + 32]))
        print(f"  向量化 {min(i + 32, len(texts))}/{len(texts)}")
    dim = len(vectors[0])
    print(f"向量维度: {dim}")
    try:
        http_json("DELETE", f"{QDRANT_URL}/collections/{COLLECTION}")
    except Exception:
        pass
    http_json(
        "PUT",
        f"{QDRANT_URL}/collections/{COLLECTION}",
        {"vectors": {"size": dim, "distance": "Cosine"}},
    )
    points = [
        {"id": i, "vector": v, "payload": c}
        for i, (c, v) in enumerate(zip(chunks, vectors, strict=False))
    ]
    for i in range(0, len(points), 64):
        http_json(
            "PUT",
            f"{QDRANT_URL}/collections/{COLLECTION}/points?wait=true",
            {"points": points[i : i + 64]},
        )
    print(f"已入库 collection={COLLECTION}，共 {len(points)} 点")
    for q in QUESTIONS:
        qv = embed([q])[0]
        out = http_json(
            "POST",
            f"{QDRANT_URL}/collections/{COLLECTION}/points/search",
            {"vector": qv, "limit": 3, "with_payload": True},
        )
        print(f"\n问题: {q}")
        for r in out.get("result", []):
            p = r["payload"]
            print(f"  [{r['score']:.4f}] {p['source']} · {p['title']}")
    print("\nRAG OK")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n失败: {exc}")
        print("检查: QDRANT_URL/OLLAMA_URL 是否可达、Qdrant 与 Ollama 服务是否运行中。")
        sys.exit(1)
    finally:
        if sys.stdin.isatty():
            input("按回车关闭...")
