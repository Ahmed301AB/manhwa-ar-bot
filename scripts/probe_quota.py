"""One tiny call per model, full answer printed, so the quota is named in plain text."""
import json, os, urllib.request, urllib.error
key = os.environ.get("GEMINI_API_KEY", "")
for model in ("gemini-flash-latest", "gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-3-flash-preview", "gemma-4-31b-it"):
    body = json.dumps({"contents": [{"parts": [{"text": "Say OK."}]}]}).encode()
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=body, headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            print(model, "HTTP", r.status, r.read()[:120])
    except urllib.error.HTTPError as e:
        print(model, "HTTP", e.code)
        print(e.read().decode()[:1800])
    except Exception as exc:
        print(model, "error", exc)
