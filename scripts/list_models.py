"""Print the models this key can call, so the bot stops guessing names."""
import json
import os
import urllib.request

key = os.environ.get("GEMINI_API_KEY", "")
if not key:
    print("no GEMINI_API_KEY in the environment")
    raise SystemExit(0)
url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200"
req = urllib.request.Request(url, headers={"x-goog-api-key": key})
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
except Exception as exc:  # noqa: BLE001
    print("model list failed:", exc)
    raise SystemExit(0)
for m in data.get("models", []):
    methods = ",".join(m.get("supportedGenerationMethods") or [])
    print(m.get("name"), "|", methods)
