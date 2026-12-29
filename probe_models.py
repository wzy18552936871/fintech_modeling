"""探测接口上哪些模型可用、哪个最快。

读项目根 .env 的 LLM_API_KEY / LLM_BASE_URL（不打印 key），
逐个候选模型发最小 chat 请求，输出可用性和耗时，最后推荐最快的。
纯标准库，无第三方依赖。

English: Probe which models are available on the endpoint and which is
fastest. Reads LLM_API_KEY / LLM_BASE_URL from the project-root .env
(the key is never printed), sends a minimal chat request to each
candidate model, reports availability and latency, then recommends the
fastest. Pure standard library, no third-party dependencies.
"""

import json
import os
import socket
import time
import urllib.error
import urllib.request

CANDIDATES = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "minimaxai/minimax-m3.1-flash",
    "qwen/qwen4-35b-a3b",
    "google/gemma-3-4b-it",
    "stepfun-ai/step-5-preview",
    "poolside/laguna-xs-2.1",
    "meta/llama-3.1-8b-instruct",
    "z-ai/glm-5.3-flash",
]


def load_env():
    """读同目录 .env，系统环境变量优先。返回 dict，不打印任何值。

    English: Read the .env next to this file; system environment
    variables win. Returns a dict and never prints any value.
    """
    env = {}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip()
                if " #" in v:
                    v = v.split(" #", 1)[0].strip()
                env[k] = v.strip("\"'")
    for k in ("LLM_API_KEY", "LLM_BASE_URL"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def probe(base_url, api_key, model):
    """发最小 chat 请求，返回 (状态, 耗时秒)。

    English: Send a minimal chat request; return (status, elapsed seconds).
    """
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + api_key)
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            resp.read()
        return "OK", time.time() - start
    except urllib.error.HTTPError as e:
        return str(e.code), time.time() - start
    except (urllib.error.URLError, TimeoutError) as e:
        reason = getattr(e, "reason", e)
        if isinstance(reason, (socket.timeout, TimeoutError)) or "timed out" in str(e).lower():
            return "超时", time.time() - start
        return "其他:" + type(reason).__name__, time.time() - start
    except Exception as e:  # noqa: BLE001
        # 上一行 noqa: BLE001 表示忽略宽泛异常捕获警告
        return "其他:" + type(e).__name__, time.time() - start


def main():
    env = load_env()
    api_key = env.get("LLM_API_KEY", "")
    base_url = env.get("LLM_BASE_URL", "").strip()
    if not api_key or not base_url:
        print(
            "没读到 LLM_API_KEY / LLM_BASE_URL，请在项目根 .env 里填写这两项"
            "（仓库不预置接口地址）。"
        )
        input("按回车关闭...")
        return
    print("接口: 已从配置读取（地址不打印）")
    print("逐个探测候选模型（每个最多等 60 秒）...\n")
    print(f"{'模型':55s} {'状态':10s} 耗时秒")
    print("-" * 78)
    results = []
    for model in CANDIDATES:
        status, elapsed = probe(base_url, api_key, model)
        results.append((model, status, elapsed))
        print(f"{model:55s} {status:10s} {elapsed:.1f}")
    ok = [(m, t) for m, s, t in results if s == "OK"]
    print()
    if ok:
        best = min(ok, key=lambda x: x[1])
        print(f"推荐：把 .env 里 LLM_MODEL 改成 {best[0]}（最快，{best[1]:.1f} 秒）")
    else:
        print("没有一个模型可用：检查 key 是否有效、代理是否拦截了接口域名。")
    print("PROBE DONE")
    input("按回车关闭...")


if __name__ == "__main__":
    main()
