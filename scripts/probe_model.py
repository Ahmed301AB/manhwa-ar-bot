"""One model, two calls in the same minute, the answers printed in plain text.

Answers the two questions that decide whether a model is worth adding: does this
key get an answer from it at all, and does a second call straight afterwards
still answer, or is the first call all the minute allows.

    MODEL=gemini-4-hydrogen python scripts/probe_model.py
"""
import json
import os
import time
import urllib.error
import urllib.request

key = os.environ.get("GEMINI_API_KEY", "")
model = (os.environ.get("MODEL") or "gemini-4-hydrogen").strip()
line = (os.environ.get("LINE") or "She is hurt, so she could not have gone far!").strip()
prompt = (
    "Translate this manhwa line into Modern Standard Arabic. Keep the meaning and "
    "the shout; answer with the Arabic only, no quotes, no explanation.\n" + line
)


def call(n: int) -> None:
    body = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        # a reasoning model spends output tokens on thinking first, so a small
        # cap comes back as a 200 with no text at all
        "generationConfig": {"temperature": 0.35,
                             "maxOutputTokens": int(os.environ.get("MAXTOK", "1024"))},
    }).encode()
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=body,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    )
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.loads(r.read())
            try:
                text = data["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError):
                text = json.dumps(data)[:300]
            print("call %d: HTTP %s in %.1fs -> %s" % (n, r.status, time.time() - started, text.strip()[:300]))
    except urllib.error.HTTPError as e:
        print("call %d: HTTP %s in %.1fs -> %s" % (n, e.code, time.time() - started, e.read().decode()[:400]))
    except Exception as exc:  # noqa: BLE001
        print("call %d: error %s" % (n, exc))


print("model:", model)
print("line:", line)
call(1)
call(2)
