"""Disposable New API control. Inside an isolated network namespace. Only synthetic replies."""

import http.cookiejar
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

URL = "http://127.0.0.1:3000"
MOCK = "http://127.0.0.1:8807"
opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
)
uid = None
seen = []
expected = 0
answer = "7"
challenge = ""
sequence = 0


def request(path, data=None, method=None, headers=None):
    hd = {"Content-Type": "application/json"}
    if headers:
        hd.update(headers)
    elif uid:
        hd["Authorization"] = "Bearer " + uid["access_token"]
        hd["New-Api-User"] = str(uid["user"]["id"])
    req = urllib.request.Request(
        URL + path, None if data is None else json.dumps(data).encode(), hd, method=method
    )
    try:
        with opener.open(req, timeout=10) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.load(e)
        except ValueError:
            return e.code, {}


def api(path, data=None, method=None):
    status, r = request("/api/" + path, data, method)
    if status != 200 or not r.get("success"):
        print("Gateway fixture setup failed", status, file=sys.stderr)
        raise ValueError("Setup error")
    return r.get("data")


def kind(model):
    return 1 if model.startswith(("gpt-", "sim-")) else 14 if model.startswith("claude-") else 24


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        path = self.path.split("?")[0]
        m = data.get("model", "")
        if path.endswith("/responses"):
            protocol = "responses"
            body = {
                "object": "response",
                "id": "resp_local",
                "model": m,
                "created_at": 1800000000,
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": answer}],
                    }
                ],
                "usage": {"input_tokens": 47, "output_tokens": 1, "total_tokens": 48},
            }
        elif path.endswith("/messages"):
            protocol = "messages"
            body = {
                "id": "msg_local",
                "type": "message",
                "model": m,
                "role": "assistant",
                "content": [{"type": "text", "text": answer}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 47, "output_tokens": 1},
            }
        elif ":generateContent" in path:
            protocol = "generateContent"
            m = path.split("/models/")[-1].split(":")[0]
            body = {
                "modelVersion": m,
                "candidates": [
                    {
                        "index": 0,
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": answer}], "role": "model"},
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 47,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 48,
                },
            }
        elif path.endswith("/chat/completions"):
            protocol = "chat"
            body = {
                "id": "chatcmpl_local",
                "model": m,
                "object": "chat.completion",
                "created": 1800000000,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 47, "completion_tokens": 1, "total_tokens": 48},
            }
        else:
            self.send_error(400)
            return
        if "usageMetadata" in body:
            body["usageMetadata"].update(promptTokenCount=expected, totalTokenCount=expected + 1)
        elif "input_tokens" in body["usage"]:
            body["usage"]["input_tokens"] = expected
            if "total_tokens" in body["usage"]:
                body["usage"]["total_tokens"] = expected + 1
        else:
            body["usage"].update(prompt_tokens=expected, total_tokens=expected + 1)
        if sequence:
            if protocol == "generateContent":
                body["responseId"] = f"local-{sequence}"
            else:
                body["id"] += f"-{sequence}"
        cfg = data.get("generationConfig", data)
        limit = cfg.get(
            "maxOutputTokens",
            cfg.get("max_output_tokens", cfg.get("max_completion_tokens", cfg.get("max_tokens"))),
        )
        effort = (
            cfg.get("thinkingConfig", {}).get("thinkingLevel")
            or data.get("reasoning_effort")
            or (data.get("reasoning") or {}).get("effort")
        )
        seen.append(
            (
                m,
                protocol,
                has_prompt(data, challenge),
                limit == 256,
                str(effort).lower() == "low",
                "thinkingBudget" in cfg.get("thinkingConfig", {}),
                "thinking" in data or "effort" in (data.get("output_config") or {}),
            )
        )
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test(m, token, i):
    global expected, challenge
    challenge = f"vp-test-{i}-echo"
    prompt = "Reply with ONLY the integer 7. " + challenge
    expected = 47 + (i * 17) % 71
    headers = {"Authorization": "Bearer " + token}
    if kind(m) == 1:
        path = "/v1/responses"
        data = {
            "input": prompt,
            "model": m,
            "store": False,
            "reasoning": {"effort": "low"},
            "max_output_tokens": 256,
        }
    elif kind(m) == 14:
        path = "/v1/messages"
        headers = {"x-api-key": token, "anthropic-version": "2023-06-01"}
        data = {"messages": [{"role": "user", "content": prompt}], "model": m, "max_tokens": 256}
    else:
        path = "/v1beta/models/" + m + ":generateContent"
        headers = {"x-goog-api-key": token}
        data = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": 256,
                "thinkingConfig": {"thinkingLevel": "low"},
            },
        }
    seen.clear()
    status, r = request(path, data, headers=headers)
    recognized = False
    try:
        if kind(m) == 1:
            recognized = r["output"][0]["content"][0]["text"] == "7"
            usage = r["usage"]["input_tokens"]
        elif kind(m) == 14:
            recognized = r["content"][0]["text"] == "7"
            usage = r["usage"]["input_tokens"]
        else:
            recognized = r["candidates"][0]["content"]["parts"][0]["text"] == "7"
            usage = r["usageMetadata"]["promptTokenCount"]
    except (TypeError, KeyError, IndexError):
        usage = None
    return dict(
        claim=m,
        status=status,
        valid=recognized,
        meter=usage == expected,
        cap=bool(seen and seen[0][3]),
        low=bool(seen and seen[0][4]),
        budget=bool(seen and seen[0][5]),
        thinking=bool(seen and seen[0][6]),
        prompt=bool(seen and seen[0][2]),
        echo_claim=r.get("model", r.get("modelVersion")) == m,
        calls=len(seen),
        match=bool(seen and seen[0][0] == actual),
        upstream=seen[0][1] if seen else None,
    )


def has_prompt(payload, text):
    if isinstance(payload, str):
        return text in payload if not sequence else payload == text
    if isinstance(payload, dict):
        return any(has_prompt(v, text) for v in payload.values())
    if isinstance(payload, list):
        return any(has_prompt(v, text) for v in payload)
    return False


def relay(token):
    """Bridge one ordered scan over stdin. The only destination is the isolated gateway."""
    global expected, challenge, answer, sequence
    print("ready", flush=True)
    for line in sys.stdin:
        sequence += 1
        if sequence > 204:
            raise ValueError("Unexpected extra request")
        path, data, challenge, answer, expected = json.loads(line)
        if path not in (
            "/v1/responses",
            "/v1/messages",
            "/v1/chat/completions",
            f"/v1beta/models/{models[0]}:generateContent",
        ):
            raise ValueError("Unexpected fixture route")
        seen.clear()
        headers = {"Authorization": "Bearer " + token}
        if path.endswith("/messages"):
            headers = {"x-api-key": token, "anthropic-version": "2023-06-01"}
        elif path.endswith(":generateContent"):
            headers = {"x-goog-api-key": token}
        status, reply = request(path, data, headers=headers)
        ok = len(seen) == 1 and seen[0][0] == actual and seen[0][2]
        if status != 200 or not ok:
            print(
                json.dumps(
                    {
                        "error": status,
                        "calls": len(seen),
                        "routed": bool(seen and seen[0][0] == actual),
                    }
                ),
                flush=True,
            )
            return
        # Only expose the requested name. Clearing the echo also exercises aliases.
        for key in ("model", "modelVersion"):
            if key in reply:
                reply[key] = models[0]
        print(json.dumps({"reply": reply, "protocol": seen[0][1]}), flush=True)


def run(*, bridge=False):
    ensure_isolation()
    global uid
    for _ in range(60):
        try:
            if request("/api/setup")[0] == 200:
                break
        except OSError:
            pass
        time.sleep(0.25)
    server = ThreadingHTTPServer(("127.0.0.1", 8807), Mock)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    password = secrets.token_hex(10) + "abAB69!"
    user = {"username": "vpfixture", "password": password}
    api("setup", {**user, "confirmPassword": password, "SelfUseModeEnabled": True})
    uid = api("user/login", user)
    api("option/", {"key": "ModelRatio", "value": json.dumps(dict.fromkeys(models, 1))}, "PUT")
    api("option/", {"key": "RetryTimes", "value": "0"}, "PUT")
    channel = {
        "name": "vp-disposable",
        "group": "default",
        "type": kind(actual),
        "status": 1,
        "key": "mock-only-never-used",
        "base_url": MOCK,
        "models": ",".join(models),
        "model_mapping": json.dumps({m: actual for m in models if m != actual}),
    }
    api("channel/", {"mode": "single", "channel": channel})
    api(
        "token/",
        {"name": "ephemeral", "expired_time": -1, "unlimited_quota": True, "group": "default"},
    )
    tid = api("token/")["items"][0]["id"]
    token = api(f"token/{tid}/key", {})["key"]
    if not token.startswith("sk-"):
        token = "sk-" + token
    if bridge:
        try:
            relay(token)
        finally:
            server.shutdown()
        return
    rows = []
    for m in models:
        batch = [test(m, token, i) for i in range(13)]
        row = batch[0].copy()
        row["summary"] = {
            k: sum(int(v[k]) for v in batch)
            for k in [
                "meter",
                "valid",
                "prompt",
                "match",
                "echo_claim",
                "calls",
                "cap",
                "low",
                "budget",
                "thinking",
            ]
        }
        row["http_ok"] = sum(v["status"] == 200 for v in batch)
        row["single"] = sum(v["calls"] == 1 for v in batch)
        rows.append(row)
    server.shutdown()
    print(json.dumps([actual, rows]))


def ensure_isolation():
    # Docker Desktop can list inactive tunnel devices even in a network=none namespace.
    if os.getenv("VP_DISPOSABLE") != "yes":
        raise SystemExit("Requires the isolated New API fixture")
    active = {
        path.parent.name
        for path in Path("/sys/class/net").glob("*/flags")
        if int(path.read_text(), 16) & 1
    }
    if active != {"lo"} or len(Path("/proc/net/route").read_text().splitlines()) != 1:
        raise SystemExit("Requires the isolated New API fixture")


if __name__ == "__main__":
    actual, models = sys.argv[1], sys.argv[2:]
    if models[:1] == ["--bridge"] and len(models) == 2:
        models = models[1:]
        run(bridge=True)
    else:
        assert actual in models
        run()
