"""Ollama HTTP 客户端（纯标准库，无第三方依赖）。"""

import json
import os
import urllib.error
import urllib.request

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def chat(model, system, messages, num_ctx=None, temperature=None, timeout=600, num_predict=None):
    payload = {"model": model, "system": system, "messages": messages, "stream": False}
    options = {}
    if num_ctx:
        options["num_ctx"] = num_ctx
    if temperature is not None:
        options["temperature"] = temperature
    if num_predict is not None:
        options["num_predict"] = num_predict
    if options:
        payload["options"] = options

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_HOST.rstrip("/") + "/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def describe_error(e) -> str:
    if isinstance(e, urllib.error.HTTPError):
        try:
            body = e.read().decode("utf-8", "ignore")
        except Exception:
            body = ""
        return f"Ollama 返回 {e.code}: {body}"
    if isinstance(e, urllib.error.URLError):
        return f"无法连接 Ollama（{OLLAMA_HOST}）。请确认已运行 `ollama serve`。原因：{e.reason}"
    return str(e)
