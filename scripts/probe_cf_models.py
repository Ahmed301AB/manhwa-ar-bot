"""Which Cloudflare account serves which model, proved with one tiny call each.

For every key it asks the OpenAI-compatible endpoint for one short line, then
lists the model ids the account reports. Keys are never printed.
"""
import json
import os
import urllib.error
import urllib.request

MODEL = os.environ.get("CF_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
ACCOUNTS = [
    ("pool 1 / CLOUDFLARE_API_KEY", os.environ.get("CF1_ID", ""), os.environ.get("TRANSLATE_API_KEY", "")),
    ("pool 2 / CLOUDFLARE2_API_KEY", os.environ.get("CF2_ID", ""), os.environ.get("CLOUDFLARE2_API_KEY", "")),
]


def call(url: str, key: str, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except Exception:  # noqa: BLE001
            return e.code, {"raw": body[:400]}
    except Exception as exc:  # noqa: BLE001
        return 0, {"error": str(exc)}


for label, acc, key in ACCOUNTS:
    print("=" * 64)
    print(label, "| account", acc or "(missing)")
    if not (acc and key):
        print("  missing account id or key")
        continue
    base = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/v1"
    status, data = call(base + "/chat/completions", key, {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 16,
    })
    print(f"  POST chat/completions {MODEL} -> {status}")
    if status == 200:
        try:
            print("   reply:", data["choices"][0]["message"]["content"][:80])
            print("   usage:", data.get("usage"))
        except Exception:  # noqa: BLE001
            print("   body:", json.dumps(data)[:300])
    else:
        print("   body:", json.dumps(data)[:400])
    status, data = call(
        f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/models/search?per_page=100", key)
    print("  GET ai/models/search ->", status)
    ids = []
    for m in (data.get("result") or []):
        if isinstance(m, dict) and m.get("name"):
            ids.append(m["name"])
    print("   models:", len(ids))
    for i in sorted(ids):
        print("    ", i)
