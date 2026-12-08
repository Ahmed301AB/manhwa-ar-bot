"""Probe one model a few times, spaced out, printing the raw evidence.

Built for the question "does this free model answer at all, and what does it do
on a second call in the same minute". It prints the status, the whole response
body (or the whole error), and the token counts, so an empty answer can be told
apart from a refusal: a 200 with no text and a finishReason of MAX_TOKENS means
the output budget went on thinking, which is a parameter problem, not a refusal.

    MODEL=gemini-4-hydrogen ATTEMPTS=5 GAP=25 python scripts/probe_model.py
"""
import json
import os
import time
import urllib.error
import urllib.request

KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL = (os.environ.get("MODEL") or "gemini-4-hydrogen").strip()
ATTEMPTS = int(os.environ.get("ATTEMPTS", "5"))
GAP = int(os.environ.get("GAP", "25"))
LINE = (os.environ.get("LINE") or "She is hurt, so she could not have gone far!").strip()
PROMPT = (
    "Translate this manhwa line into Modern Standard Arabic. Keep the meaning and "
    "the shout; answer with the Arabic only, no quotes, no explanation.\n" + LINE
)
URL = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent" % MODEL


def body(thinking: str | None, max_tokens: int) -> bytes:
    cfg = {"temperature": 0.35, "maxOutputTokens": max_tokens}
    if thinking:
        cfg["thinkingConfig"] = {"thinkingLevel": thinking}
    return json.dumps({
        "contents": [{"role": "user", "parts": [{"text": PROMPT}]}],
        "generationConfig": cfg,
    }).encode()


def show(n: int, label: str, payload: bytes) -> str:
    req = urllib.request.Request(
        URL, data=payload,
        headers={"x-goog-api-key": KEY, "Content-Type": "application/json"},
    )
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode()
            status = r.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        status = e.code
    except Exception as exc:  # noqa: BLE001
        print("attempt %d [%s]: transport error %s" % (n, label, exc))
        return ""
    took = time.time() - started
    text = ""
    finish = ""
    usage = {}
    try:
        data = json.loads(raw)
        cand = (data.get("candidates") or [{}])[0]
        finish = cand.get("finishReason") or ""
        usage = data.get("usageMetadata") or {}
        for part in (cand.get("content") or {}).get("parts") or []:
            if part.get("text"):
                text += part["text"]
    except (ValueError, IndexError, AttributeError):
        pass
    print("attempt %d [%s]: HTTP %s in %.1fs finish=%r thoughts=%s out=%s total=%s"
          % (n, label, status, took, finish,
             usage.get("thoughtsTokenCount"), usage.get("candidatesTokenCount"),
             usage.get("totalTokenCount")))
    print("  text: %r" % (text.strip()[:300],))
    print("  body: %s" % (" ".join(raw.split())[:900],))
    return text.strip()


def main() -> int:
    print("model:", MODEL)
    print("line:", LINE)
    answers = 0
    for n in range(1, ATTEMPTS + 1):
        if n == 3:
            # the same request with no thinking setting and a large budget, to
            # separate "the parameters are wrong" from "the budget was eaten"
            text = show(n, "no thinkingConfig, 8192 tokens", body(None, 8192))
        else:
            text = show(n, "thinkingLevel=low, 2048 tokens", body("low", 2048))
        if text:
            answers += 1
        if n < ATTEMPTS:
            time.sleep(GAP)
    print("answered with text: %d of %d" % (answers, ATTEMPTS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
