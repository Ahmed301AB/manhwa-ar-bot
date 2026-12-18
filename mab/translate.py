"""Translation providers. English lettering in, Arabic out (MSA by default)."""
from __future__ import annotations

import os

import hashlib
import json
import threading
import logging
import traceback
import os
import random
import re
import time
from pathlib import Path

import requests

from .providers import Provider, resolve, resolve_chain

_ARABIC = re.compile(r"[\u0600-\u06FF]")
_LATIN_WORD = re.compile(r"[A-Za-z]{3,}")

log = logging.getLogger(__name__)


def _fast_page() -> bool:
    """PAGE_FAST=1: one attempt per batch, no per-line retries."""
    return (os.environ.get("PAGE_FAST", "0") or "0").strip().lower() in ("1", "true", "yes")


STRICT_NOTE = """The last answer for a line came back as English written in Arabic letters. That is never acceptable.
Translate the meaning of the line into Arabic. A name inside it keeps its Arabic spelling, and every other word becomes Arabic prose.
If the line cannot be translated as Arabic prose, return an empty string."""


class TranslationUnavailable(RuntimeError):
    """No engine could translate: the chapter must fail instead of shipping."""


_STATUS_HOOK = None


def set_status_hook(fn) -> None:
    """Let the runner show a pool switch in the chat the user is watching.

    The user asked to see it while the chapter runs, not in a log and not in a
    note at the end: the runner hands in a function that edits the status message
    it already has, and a switch calls it once.
    """
    global _STATUS_HOOK
    _STATUS_HOOK = fn


def _status(text: str) -> None:
    if _STATUS_HOOK is None:
        return
    try:
        _STATUS_HOOK(text)
    except Exception as exc:  # noqa: BLE001 - a status line never stops a chapter
        log.warning("status message failed: %s", exc)


class PoolFailed(RuntimeError):
    """One pool gave up on this batch and the chain should carry the lines on.

    A daily allocation running out was the only failure the chain knew how to
    step past, so a pool that timed out or answered nonsense killed the whole
    batch instead: the four ready pools in the preflight became one pool in
    practice, and 106 lines of chapter 36 fell through to the plain machine pass
    while cloudflare2, gemini and groq were never called. The reason travels with
    the exception, because the old message ended in an empty string.
    """

    def __init__(self, pool: str, reason: str = ""):
        reason = (reason or "").strip() or "no reason recorded"
        super().__init__(f"{pool} kept failing: {reason}")
        self.pool = pool
        self.reason = reason


class PoolSpent(RuntimeError):
    """One pool's day is gone, so the batch belongs to the next pool.

    Cloudflare says it plainly: HTTP 429, "you have used up your daily free
    allocation of 10,000 neurons". Waiting twenty seconds and asking the same
    spent pool again is what turned a spent allowance into a dead chapter; a
    second account answers the same batch straight away.
    """

    def __init__(self, pool: str, detail: str = ""):
        super().__init__(f"{pool} is out of its daily allocation")
        self.pool = pool
        self.detail = " ".join((detail or "").split())

PROMPT_MSA = """You translate English comic and manhwa dialogue into clear Modern Standard Arabic (العربية الفصحى).

Rules:
- Write contemporary فصحى: correct, natural, and easy to read. No colloquial or dialect words (no عامية, no Egyptian or Levantine forms).
- Keep each line short and punchy. It has to fit in a speech bubble, so aim for the same length as the English or shorter.
- Keep character names in Arabic letters, unchanged.
- Keep exclamation and question marks. Shouts and sound effects become short Arabic exclamations.
- Never translate or transliterate URLs, domain names, file names, or Latin brand names: copy them exactly, in Latin letters.
- A name inside a sentence stays a name and the rest of the sentence is still translated into Arabic prose. Never write an English sentence in Arabic letters: "شيم أونغيو داي، أند أس تشارلوتس" is English spelled out, not Arabic, and it is never an acceptable answer.
- Never add explanations, notes, romanisation or quotation marks around the result.
- The line comes from OCR of stylised lettering and may contain misread letters ("i$ death" for "is death", "vewara" for "reward", "DIONT" for "DIDN'T"). Work out the English sentence it was meant to be and translate its meaning. Never transliterate garbled letters and never answer with nonsense words.
- If the letters are too garbled to work out the sentence with confidence, return an empty string for that line. A bubble left in English is better than nonsense Arabic.
- Never write a number that is not in the source line.
- Never repeat a phrase: say each thing once.
- If a token is not a word, translate the meaning of the line; never transliterate the token.
- If a line is already Arabic, return it unchanged.

You will receive a JSON array of strings. Reply with a JSON array of strings of exactly the same length, same order, nothing else."""

PROMPT_EGYPTIAN = """You translate English comic and manhwa dialogue into Egyptian colloquial Arabic (العامية المصرية) as it is spoken in Cairo.

Rules:
- Write natural spoken Egyptian Arabic. Never Modern Standard. Use words like: إيه، ليه، إزاي، مش، خلاص، بقى، كده، دلوقتي، عايز، حاجة، بجد، يا، بص، مفيش، لسه، كمان، أوي.
- Keep each line short and punchy. It has to fit in a speech bubble, so aim for the same length as the English or shorter.
- Keep character names in Arabic letters, unchanged.
- Keep exclamation and question marks. Shouts and sound effects become short Arabic exclamations.
- Never translate or transliterate URLs, domain names, file names, or Latin brand names: copy them exactly, in Latin letters.
- A name inside a sentence stays a name and the rest of the sentence is still translated into Arabic prose. Never write an English sentence in Arabic letters: "شيم أونغيو داي، أند أس تشارلوتس" is English spelled out, not Arabic, and it is never an acceptable answer.
- Never add explanations, notes, romanisation or quotation marks around the result.
- The line comes from OCR of stylised lettering and may contain misread letters ("i$ death" for "is death", "vewara" for "reward", "DIONT" for "DIDN'T"). Work out the English sentence it was meant to be and translate its meaning. Never transliterate garbled letters and never answer with nonsense words.
- If the letters are too garbled to work out the sentence with confidence, return an empty string for that line. A bubble left in English is better than nonsense Arabic.
- Never write a number that is not in the source line.
- Never repeat a phrase: say each thing once.
- If a token is not a word, translate the meaning of the line; never transliterate the token.
- If a line is already Arabic, return it unchanged.

You will receive a JSON array of strings. Reply with a JSON array of strings of exactly the same length, same order, nothing else."""

STYLES = {"msa": PROMPT_MSA, "fusha": PROMPT_MSA, "egyptian": PROMPT_EGYPTIAN, "masri": PROMPT_EGYPTIAN}

# Each bubble is still one translation unit, so the mapping back to the page stays
# one block in, one block out. The neighbours travel with it as context only: a
# sentence split across two bubbles ("الأستاذ علي آر، و" then "لكن لتقييد حركته.")
# read as two fragments until the model could see what came before and after.
CONTEXT_NOTE = """You will receive a JSON array of objects. Each object has three fields:
- "before": the text of the previous bubble on the page
- "line": the line you must translate
- "after": the text of the next bubble on the page

Translate only "line". Use "before" and "after" to keep the dialogue flowing: when "line" continues a sentence from "before", translate it as that continuation (do not repeat what "before" said), and when "after" continues the sentence, end "line" so that the next bubble can carry on naturally. Never copy any part of "before" or "after" into your output.

These objects are one page of a comic, in reading order, and they are one scene. Read them as a scene before you translate any of them: a word that looks wrong on its own is usually right in the sentence next to it ("one of the best swordsmen in Japan" must not become "one of the best jurors"). Keep the same term for the same thing across the whole page, and keep every name spelled the same way from the first bubble to the last.

Reply with a JSON array of strings of exactly the same length, same order, nothing else."""

MAX_CHARS = 6000


def _clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    return text


def _first_array(raw: str) -> str:
    """The first complete JSON array in a reply, whatever is wrapped around it.

    A model that writes a sentence before its array, or closes it with a fence,
    is answering, not failing: the old parser took everything from the first
    bracket to the last one, so a reply with a second array or a trailing note
    parsed as nothing and ten translated lines were thrown away.
    """
    start = raw.find("[")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return raw[start : i + 1]
        start = raw.find("[", start + 1)
    return ""


def _unfence(raw: str) -> str:
    """The text inside a ``` fenced block, or the text itself."""
    m = re.search(r"```[a-zA-Z]*\s*\n(.*?)\n?```", raw, re.S)
    return m.group(1) if m else raw


def _parse_array(raw: str, expected: int) -> list[str] | None:
    raw = _clean(_unfence(raw or ""))
    for candidate in (raw, _first_array(raw)):
        if not candidate:
            continue
        try:
            val = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(val, str):
            # the model answered with the line itself, no wrapper
            if expected == 1 and val.strip():
                return [val.strip()]
            continue
        if isinstance(val, dict):
            # The prompt asks for {"lines": ["...", "..."]} and the models answer
            # exactly that. Nothing read it: the values here were expected to be
            # strings, so a list of strings fell through and the whole batch was
            # thrown away as unparsable, which is why a page came back in English
            # while the model had answered it correctly.
            for k in ("lines", "translations", "translations_ar", "result", "data", "output"):
                inner = val.get(k)
                if isinstance(inner, list):
                    out = [v.strip() if isinstance(v, str) else "" for v in inner]
                    if any(out):
                        while len(out) < expected:
                            out.append("")
                        return out[:expected]
            # one object for one line, or a map of source line -> translation
            for k in ("line", "text", "translation", "arabic", "ar"):
                if isinstance(val.get(k), str) and val[k].strip():
                    if expected == 1:
                        return [val[k].strip()]
                    break
            vals = [v.strip() for v in val.values() if isinstance(v, str) and v.strip()]
            if len(vals) == expected:
                return vals
            if expected == 1 and len(vals) == 1:
                return vals
            continue
        if isinstance(val, list) and val and len(val) <= expected:
            out: list[str] = []
            for v in val:
                if isinstance(v, str):
                    out.append(v.strip())
                elif isinstance(v, dict):
                    # the model was given objects and may answer in kind
                    for k in ("line", "text", "translation", "arabic", "ar"):
                        if isinstance(v.get(k), str):
                            out.append(v[k].strip())
                            break
                    else:
                        out.append("")
                else:
                    out.append("")
            # a short array is a truncated reply, not a failed one: the lines it
            # did answer are kept and the rest are left for the split retry
            while len(out) < expected:
                out.append("")
            return out
    # A model may answer a batch as a stream of objects, one per line, with no
    # array around them (Llama 3.3 does exactly this). Each object is read on its
    # own and the texts are kept in the order they arrived.
    stream: list[str] = []
    dec = json.JSONDecoder()
    i = 0
    n = len(raw)
    while i < n:
        while i < n and raw[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        try:
            val, end = dec.raw_decode(raw, i)
        except json.JSONDecodeError:
            stream = []
            break
        i = end
        if isinstance(val, dict):
            for k in ("line", "text", "translation", "arabic", "ar"):
                if isinstance(val.get(k), str):
                    stream.append(val[k].strip())
                    break
        elif isinstance(val, str):
            stream.append(val.strip())
    if stream and len(stream) <= expected:
        while len(stream) < expected:
            stream.append("")
        return stream
    # last resort: one line per item
    lines = [ln.strip(' -"') for ln in raw.splitlines() if ln.strip()]
    if len(lines) == expected:
        return lines
    # A single line asked for and a single line of prose back: take it. The gate
    # still refuses it if it carries no Arabic, so nothing is lettered on trust.
    if expected == 1 and len(lines) == 1:
        return lines
    return None


class _Job:
    __slots__ = ("payload", "event", "out", "err")

    def __init__(self, payload):
        self.payload = payload
        self.event = threading.Event()
        self.out = None
        self.err = None


class _Coalescer:
    """One model call for the pages that ask at the same moment.

    A page asks for about ten lines, and a free key that answers a call every
    few seconds cannot serve thirty pages that way inside the forty-five minute
    job: the chapter spent its whole allowance on one call per page, one pass at
    a time. Waiting a couple of seconds to merge the pages that are in flight
    turns four calls into one without changing any page's own work.
    """

    def __init__(self, send, window: float = 2.0, max_items: int = 40,
                 parallel: int = 1):
        self.send = send
        self.window = window
        self.max_items = max_items
        # One sender thread made every call in the chapter wait behind the one
        # before it: on chapter 25 the calls averaged 74 seconds and thirty of
        # them ran back to back, which is the whole forty-five minute budget
        # spent queueing. A few senders in parallel is the same number of calls
        # with the waits overlapping instead of stacking.
        self.parallel = max(1, int(parallel))
        self.lock = threading.Lock()
        self.queue: list[_Job] = []
        self.workers = 0

    def ask(self, payload, timeout: float = 300.0):
        job = _Job(payload)
        with self.lock:
            self.queue.append(job)
            if self.workers < self.parallel:
                self.workers += 1
                threading.Thread(target=self._loop, name="coalesce", daemon=True).start()
        if not job.event.wait(timeout):
            raise RuntimeError("the model never answered")
        if job.err is not None:
            raise job.err
        return job.out

    def _loop(self):
        while True:
            with self.lock:
                if not self.queue:
                    self.workers -= 1
                    return
            time.sleep(self.window)  # let the pages in flight arrive
            with self.lock:
                jobs: list[_Job] = []
                total = 0
                while self.queue:
                    nxt = self.queue[0]
                    if jobs and total + len(nxt.payload) > self.max_items:
                        break
                    jobs.append(self.queue.pop(0))
                    total += len(nxt.payload)
            combined = []
            for job in jobs:
                combined.extend(job.payload)
            if not combined:
                # a page that asked for nothing gets nothing, without a call:
                # the request would come back {"lines": []} and cost a stumble
                for job in jobs:
                    job.out = []
                    job.event.set()
                continue
            try:
                got = self.send(combined)
                if not got or len(got) != len(combined):
                    raise RuntimeError("the model did not answer every line it was given")
                pos = 0
                for job in jobs:
                    job.out = got[pos:pos + len(job.payload)]
                    pos += len(job.payload)
            except Exception as exc:  # noqa: BLE001
                for job in jobs:
                    job.err = exc
            for job in jobs:
                job.event.set()


_ARABIC_CH = re.compile(r"[\u0621-\u064A]")
_AR_DIGITS = re.compile(r"[\u0660-\u0669\u06F0-\u06F9]")
_AR2ASCII = {ord(a): str(i) for i, a in enumerate("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669")}
_AR2ASCII.update({ord(a): str(i) for i, a in enumerate("\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9")})


def _to_ascii_digits(t: str) -> str:
    return (t or "").translate(_AR2ASCII)
_LATIN_IN = re.compile(r"[A-Za-z]")
_LONE_AR = re.compile(r"(?:^|\s)([\u0621-\u064A]{1,2})(?=\s|$)")
# words that are meant to stand alone: "يا ساموراي تشان" is not a broken line
_LONE_OK = {"يا", "و", "لا", "ما", "هل", "من", "في", "أن", "إن", "أو", "لم", "لن",
            "قد", "ثم", "بل", "كل", "هو", "هي", "هم", "أنا", "ال", "إذ", "أي", "كم",
            "مع", "عن", "على", "إلى", "به", "له", "لك", "بي", "لي", "شيء", "أين",
            "كيف", "لماذا", "متى", "هنا", "هناك", "نعم", "لا.", "أنت", "أنتم",
            # interjections a shout legitimately becomes: "ها" alone is a word,
            # and chapter 55 lost 32 answers to it being read as a fragment
            "ها", "آه", "أه", "إيه", "أوه"}


_AR_FUNCTION_WORDS = {
    "من", "في", "على", "الى", "إلى", "عن", "مع", "أن", "ان", "إن", "لا", "ما", "لم", "لن",
    "قد", "هو", "هي", "هم", "هذا", "هذه", "ذلك", "تلك", "الذي", "التي", "كان", "كانت",
    "يكون", "أو", "او", "ثم", "لكن", "كل", "بعد", "قبل", "حتى", "بين", "دون", "عند",
    "عندما", "كيف", "لماذا", "ماذا", "أين", "اين", "هل", "يا", "سوف", "الآن", "الان",
    "هنا", "هناك", "أيضا", "أيضاً", "كما", "بل", "غير", "ضد", "نحو", "خلال", "بسبب",
    "أنا", "انا", "أنت", "انت", "نحن", "أنه", "انه", "إنه", "أيها", "أيتها", "لقد",
    "وأن", "ولا", "وما", "فهو", "وهو", "ولم", "ولن", "فيه", "فيها", "عليه", "عليها",
}


def looks_transliterated(dst: str, min_words: int = 5) -> bool:
    """Arabic letters with no Arabic grammar: an English line spelled out.

    A real Arabic line of five words or more carries at least one of the small
    words that hold Arabic together (من، في، على، لا، ما، هذا، الذي...). A
    transliteration carries none of them: it is English syllables in Arabic
    letters, "شيم أونغيو داي، أند أس تشارلوتس تشيروومان". Short lines are left
    alone, because a two-word shout ("مارو!") has no grammar to test, and a name
    on its own is a name.

    The direction of the mistake matters: a line wrongly refused keeps its
    English, which the reader can still read; a transliteration shipped as Arabic
    is worse than that.
    """
    words = [w.strip("،,.!?؟…\"'؛:()[]") for w in (dst or "").split()]
    words = [w for w in words if w]
    if len(words) < min_words:
        return False
    return not any(w in _AR_FUNCTION_WORDS for w in words)


def reject_reason(src: str, dst: str) -> str:
    """Why a translation is not usable, or "" when it is.

    Two rules were fighting the prompt: a line that keeps a proper noun in Latin
    is what the prompt asks for, so Latin letters alone are not a fault, and a
    one-word Arabic line like "مع" is a line, not a stray token. What is caught
    here is a line with no Arabic in it at all, a line whose Arabic is a
    fragment of a longer source, and a stray short token in a line that came
    back shorter than the source it was given.
    """
    src = src or ""
    dst = (dst or "").strip()
    if not dst:
        return "empty"
    ar = len(_ARABIC_CH.findall(dst))
    if ar == 0:
        return "no arabic at all"
    # The transliteration rule is not applied. It fired on correct Arabic that
    # happens to carry no function word - "مجنون...! رمى طائرة هليكوبتر بيديه"
    # was refused - and every refusal costs a second request and leaves the line
    # in English. The checks that follow still catch a line that is mostly Latin
    # or has no Arabic at all, which is what a transliteration actually looks
    # like when it comes back from these models.
    sw = len(src.split())
    dw = len(dst.split())
    # a line that is mostly Latin is the model handing the English back
    if ar < 0.4 * max(1, len(dst.replace(" ", ""))) and _LATIN_IN.search(dst):
        return "mostly latin, not arabic"
    if sw >= 2 and dw * 4 <= sw:
        return "far too short for the source (%d words for %d)" % (dw, sw)
    if sw <= 2 and dw >= 8:
        return "far too long for the source (%d words for %d)" % (dw, sw)
    # a line that says everything twice is the repeat the prompt forbids: the
    # free models do it on short lines (chapter 40 p1 lettered one sentence
    # twice inside one bubble)
    if sw >= 4 and dw >= 2.2 * sw:
        return "the line repeats itself (%d words for %d)" % (dw, sw)
    # A transliteration ("LETS GO" -> "ليتس جو") cannot be told from a correct
    # short translation ("هيا بنا") by word count alone: both are two short
    # Arabic words for a two-word English line. The rule is left out until there
    # is a signal that does not reject the good line with the bad one.
    # the same three words twice inside one line is the repeat, whatever the
    # word count says: Arabic says the same sentence in fewer words
    w = dst.split()
    if len(w) >= 6:
        seen3: set[tuple[str, ...]] = set()
        for i in range(len(w) - 2):
            tri = tuple(w[i:i + 3])
            if tri in seen3:
                return "a phrase repeated inside the line"
            seen3.add(tri)
    # a number that is not the source's number, in pieces or out of place, is
    # not that number: chapter 40 p11 read "V0 ..." and came back as "0 ... 7!"
    if _AR_DIGITS.search(dst) or re.search(r"\d", dst):
        src_nums = re.findall(r"\d+", _to_ascii_digits(src))
        dst_nums = re.findall(r"\d+", _to_ascii_digits(dst))
        if src_nums != dst_nums:
            return "the numbers do not match the source (%r vs %r)" % (dst_nums, src_nums)
    # a short token standing alone is only suspicious in a line that came back
    # shorter than the source: "مع" alone is a translation of "with"
    if dw < sw:
        for m in _LONE_AR.finditer(dst):
            if m.group(1) not in _LONE_OK:
                return "a one or two letter word standing alone: %r" % m.group(1)
    return ""


_LOOKALIKE_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1",
                                "V": "7", "v": "7"})
_NUMISH = re.compile(r"^[0-9OoIlVv|]+$")


def _numish(tok: str) -> bool:
    return bool(tok) and bool(_NUMISH.match(tok)) and any(ch.isdigit() for ch in tok)


def clean_numbers(text: str):
    """The line with its numbers put back together, or None when one cannot be.

    One choke point, whatever produced the line. The OCR splits a number into
    pieces and reads its digits as letters - "70 JAPANESE COCKROACHES NORMALLY
    ALSO FAT HUMANS" arrived as "V0 ... 7" - so a lookalike token is mapped back
    to digits, and a single digit repeated at the far end of the line is the
    other half of that number, dropped. A number-shaped token that does not map
    to clean digits returns None: the line then keeps its English, because a
    wrong number in dialogue is worse than an English balloon.
    """
    toks = (text or "").split()
    if not toks:
        return text
    fixed = []
    for tok in toks:
        if _numish(tok):
            mapped = tok.translate(_LOOKALIKE_MAP)
            if not mapped.isdigit():
                log.warning("a number-shaped token did not map to digits: %r; the "
                            "line is left as drawn", tok)
                return None
            fixed.append(mapped)
        else:
            fixed.append(tok)
    # "70 ... 7": the trailing single digit is the first digit of the number
    # that was split, not a second number
    _last = re.sub(r"[^0-9A-Za-z]+$", "", fixed[-1]) if fixed else ""
    if (len(fixed) > 1 and fixed[0].isdigit() and len(fixed[0]) > 1
            and _last.isdigit() and len(_last) == 1
            and fixed[0].startswith(_last)):
        log.info("dropped the other half of a split number %r at the end of the line",
                 fixed[-1])
        fixed = fixed[:-1]
    out = " ".join(fixed)
    if out != (text or "").strip():
        log.info("numbers cleaned at the choke point: %r -> %r", (text or "")[:50], out[:50])
    return out


class Translator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.provider = cfg.provider
        self.cache_path = Path(cfg.workdir) / "cache" / "translations.json"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, str] = {}
        # a run that is testing the prompt must not read answers the old prompt
        # produced: TRANSLATE_NO_CACHE=1 starts from nothing and saves nothing
        self.no_cache = (os.environ.get("TRANSLATE_NO_CACHE", "") or "").strip() not in ("", "0", "false", "False")
        if self.cache_path.exists() and not self.no_cache:
            try:
                self.cache = json.loads(self.cache_path.read_text("utf-8"))
            except Exception:  # noqa: BLE001
                self.cache = {}
        # lines that no engine could translate. The chapter fails on these
        # rather than shipping them still in English.
        self.untranslated: list[str] = []
        # why the last line went untranslated, in the engine's own words: a
        # reader of the chapter's note deserves the reason, not only the count
        self.last_reason: str = ""
        # how many times a failed chunk may be halved in one run: a chapter of
        # 200 lines must not turn a dead chain into two thousand single calls
        self._split_calls: int = 0
        self._split_budget: int = int(os.environ.get("TRANSLATE_SPLIT_BUDGET", "120") or 120)
        self.style = (os.environ.get("ARABIC_STYLE") or "msa").strip().lower()
        self.prompt = STYLES.get(self.style, PROMPT_MSA)
        self.prompt_ctx = self.prompt + "\n\n" + CONTEXT_NOTE + "\n\nWrite plain Modern Standard Arabic with NO diacritics (no tashkeel, no vowel marks)."
        self.fallback_used = 0
        # one session per thread: pages are lettered concurrently, and a
        # requests.Session is not meant to be shared across threads
        self._local = threading.local()
        self._cache_lock = threading.Lock()
        # which service answers, and what it needs. None means a built-in
        # engine (pollinations, google_free, none) that has its own code path.
        self._provider = (cfg.provider or "gemini").strip().lower()
        # the chain is an ordered list of independent pools: the first answers
        # until its day is gone, then the same batch goes to the next. One name
        # means one pool, exactly as before.
        self._chain = [n for n in (getattr(cfg, "chain", None) or [self._provider]) if n]
        if not self._chain:
            self._chain = [self._provider]
        self._pools = resolve_chain(self._chain)
        self._pool = 0
        # the pool that answered most recently: a rescue starts there instead of
        # at the top of the chain, so it does not pay the early pools' timeouts
        self._last_ok = 0
        # a pool leaves the chapter only on its own quota answer; a stumble (a
        # timeout, a malformed reply) benches it at the back of the queue
        self._spent = set()
        self._dropped = set()
        # A dry day must cost a couple of minutes, not the chapter's whole
        # budget: once this passes, no pool is asked again and the lines that
        # are still English ship with the count in the note.
        # No wall clock by default. A live pool that is merely slow must never
        # cost a balloon; the run stops when every pool is spent, which is what
        # protects a dry day, and the workflow's own 45 minutes is the outer
        # limit. An explicit TRANSLATE_TIME_BUDGET_S still works when someone
        # wants a hard cap for an experiment.
        _cap = (os.environ.get("TRANSLATE_TIME_BUDGET_S", "") or "").strip()
        self._translate_deadline = (time.time() + float(_cap)) if _cap else None
        self.dead_pools: list[str] = []
        self._strikes: dict[str, int] = {}
        self._benched_until: dict[str, float] = {}
        # set once every page has been drawn: a call that fails after that has
        # nothing left to letter, and an alarm about it reaches a reader whose
        # chapter is already in his hands
        self.closing = False
        self._pool_lock = threading.Lock()
        self._spec = self._pools[0]
        # model calls are paced and a refused model cools down instead of dying:
        # four pages asking in the same second is a burst, not a spent day. Both
        # are keyed by provider, because one service's refusal is not another's.
        self._pace_times: dict[str, list[float]] = {}
        self._cool_until: dict[str, float] = {}
        self._down_until: dict[str, float] = {}
        self.session = requests.Session()
        if cfg.proxy:
            self.session.proxies.update({"http": cfg.proxy, "https": cfg.proxy})

    # ------------------------------------------------------------- pool chain
    @property
    def pool(self) -> str:
        """The pool answering right now."""
        return self._chain[self._pool]

    @property
    def pool_spec(self):
        """The provider behind the pool answering right now."""
        return self._pools[self._pool]

    def close(self) -> None:
        """The chapter is drawn: a late failure is a straggler, not an outage."""
        self.closing = True

    def _out(self, name: str) -> bool:
        """A pool this run has finished with: its day is gone, or it was dropped."""
        return name in self._spent or name in self._dropped

    def _chain_dry(self) -> bool:
        """True when every pool in this chapter's chain is finished with.

        A spent day is final for the run: no wait brings it back. A chain that is
        empty (a built-in engine) is never dry.
        """
        return bool(self._chain) and all(self._out(name) for name in self._chain)

    def _another_pool(self) -> bool:
        """True while a pool other than this one can still be asked.

        A single pool is not another pool: with one name the chain keeps exactly
        the behaviour it had before chains existed, so a spent account alone
        still fails the way the pipeline has always failed it.
        """
        here = self.pool
        return any(not self._out(name) for name in self._chain if name != here)

    def _spend(self, pool: str, reason: str = ""):
        """Retire a pool for the chapter on its own quota answer: no way back.

        The name a pool reports is not always the name the chain is keyed by: a
        provider names the model that ran out, the chain names the provider. Both
        are retired here. Chapter 42 of 11 Dec spent forty-five minutes asking a
        spent model 1,232 times because only the model name was retired and the
        provider came round again, and the run uploaded nothing.
        """
        with self._pool_lock:
            self._spent.add(pool)
            here = self._chain[self._pool] if self._chain else None
            if here:
                self._spent.add(here)
        self.last_reason = f"{pool}: {reason}".strip(": ") or f"{pool}: out of quota"
        return self._advance()

    def _note_all_dead(self) -> None:
        """Say once that every pool is spent, so the note can carry the reason."""
        if getattr(self, "_dead_logged", False):
            return
        self._dead_logged = True
        gone = sorted(self._spent | self._dropped)
        self.dead_pools = gone
        log.warning("every translate pool is spent (%d of %d: %s); shipping the "
                    "chapter with its English lines and the count in the note",
                    len(gone), len(self._chain), ", ".join(gone))

    def _bench(self, pool: str, reason: str = ""):
        """A stumble, not a death: the pool goes to the back of the queue.

        A timeout or a malformed reply used to retire the pool for the chapter,
        and chapter 37 showed what that costs: cloudflare had answered six
        batches when three read timeouts in a row took it out, and cloudflare2
        went after one reply that would not parse, so the two pools that were
        still answering were both gone five minutes in and the rest of the
        chapter waited on groq's per-minute limit. A stumble now costs a wait
        and a turn at the back; a pool is dropped only after three of its turns
        end with no success at all.
        """
        with self._pool_lock:
            strikes = self._strikes.get(pool, 0) + 1
            self._strikes[pool] = strikes
            self._benched_until[pool] = time.time() + min(90.0, 20.0 * strikes)
            # A reply the parser cannot use is a shrug, not a dead pool: the
            # single-line fallback keeps asking it, and retiring it is what sent
            # chapter 44's Arabic to the weakest model in the chain.
            content = "usable" in (reason or "").lower()
            dropped = strikes >= 3 and not content
            if dropped:
                self._dropped.add(pool)
        if reason:
            self.last_reason = f"{pool}: {reason}"[:160]
        if dropped:
            log.warning("%s is dropped for the chapter: %d turns and no success (%s)",
                        pool, strikes, reason[:120])
        return self._advance()

    def _landed(self, pool: str) -> None:
        """A pool answered: it keeps the next batch and its strikes are forgiven."""
        with self._pool_lock:
            if pool not in self._chain:
                return
            self._strikes[pool] = 0
            self._benched_until.pop(pool, None)
            self._pool = self._chain.index(pool)

    def _advance(self):
        """Name the pool that takes the next batch, or None when none is left.

        The pool answering now keeps the work until it stumbles, which is what
        makes the chain cheap: every cold start is a wasted round trip. After a
        stumble the next pool that is not waiting comes round, and when they are
        all waiting the shortest wait is paid here, once, instead of failing the
        batch.
        """
        if self._translate_deadline is not None and time.time() > self._translate_deadline:
            if not getattr(self, "_budget_logged", False):
                self._budget_logged = True
                log.warning("translate budget spent: no pool is asked again, the lines "
                            "still in English ship with the count in the note")
            return None
        while True:
            with self._pool_lock:
                now = time.time()
                soonest = None
                for k in range(1, len(self._chain) + 1):
                    i = (self._pool + k) % len(self._chain)
                    name = self._chain[i]
                    if self._out(name):
                        continue
                    ready = self._benched_until.get(name, 0.0)
                    if ready <= now:
                        self._pool = i
                        return name
                    if soonest is None or ready < soonest[0]:
                        soonest = (ready, i)
                if soonest is None:
                    self._note_all_dead()
                    return None
                # never sleep past the budget: a benched pool that comes back in
                # two minutes is no use when the chapter has one minute left
                if (self._translate_deadline is not None
                        and soonest[0] > self._translate_deadline):
                    self._note_all_dead()
                    return None
                wait = max(0.5, min(soonest[0] - now, 90.0))
                self._pool = soonest[1]
            log.info("every pool is waiting out a stumble, sleeping %.0fs", wait)
            time.sleep(wait)

    # ------------------------------------------------------------------ cache
    def _key(self, text: str) -> str:
        model = self.cfg.gemini_model if self.provider == "gemini" else self.cfg.openai_model
        raw = f"{self.provider}|{model}|{self.style}|{text}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _save_cache(self):
        with self._cache_lock:
            try:
                if not getattr(self, "no_cache", False):
                    self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False), "utf-8")
            except Exception as exc:  # noqa: BLE001
                log.warning("could not write translation cache: %s", exc)

    # -------------------------------------------------------------- providers
    # Gemini answers 404 for a model it cannot serve this key right now (busy or
    # restricted), which used to kill a whole page of dialogue. Walk the model
    # list instead of giving up, so one bad answer never leaves English behind.
    GEMINI_FALLBACKS = ("gemini-3.5-flash-lite", "gemini-2.0-flash", "gemini-flash-latest")

    # Free-tier keys allow 20 requests per day per model. A model that answers
    # 429 with a per-day quota is dead until tomorrow, so it is never asked again
    # and the calls go to the models that still answer.
    # gemini-flash-lite-latest first: it is the one the preflight confirms, and
    # the 45-minute run of chapter 25 spent its budget on 503s from the two
    # models ahead of it until only the slow 31B gemma was left answering at
    # about 47 s a call, with 36 blocks drawn of about 190.
    TEXT_MODELS = ("gemini-flash-lite-latest", "gemini-3-flash-preview",
                   "gemini-3.5-flash-lite", "gemini-flash-latest",
                   "gemini-4-hydrogen", "gemma-4-31b-it")

    def _count_call(self, model: str, kind: str, status, pool: str | None = None) -> None:
        calls = getattr(self, "calls", None)
        if calls is None:
            calls = self.calls = {"total": 0, "ok": 0, "by_model": {}}
        calls["total"] += 1
        if status == 200:
            calls["ok"] += 1
        key = f"{model}:{kind}:{status}"
        calls["by_model"][key] = calls["by_model"].get(key, 0) + 1
        # the pool that was actually asked, not whatever the rotation has moved
        # on to by the time the reply is logged: the two diverged and made the
        # log read like a pool asking another provider's model
        log.info("%s call #%d %s %s -> HTTP %s", pool or self.pool, calls["total"],
                 kind, model, status)

    @staticmethod
    def _retry_delay(r) -> int:
        """Seconds the provider asked us to wait, 0 when it did not say."""
        body = r.text or ""
        m = re.search(r'"retryDelay"\s*:\s*"(\d+)(?:\.\d+)?s"', body)
        if m:
            return int(m.group(1))
        m = re.search(r"retry in (\d+)(?:\.\d+)?s", body)
        if m:
            return int(m.group(1))
        return 0

    def _daily_quota_gone(self, r) -> bool:
        """True only when the day's allowance is spent, not when we asked too fast.

        A per-minute 429 looks exactly like a per-day one at the status line, and
        marking a healthy model dead for the day on it is what emptied the whole
        model list three seconds into a run. The provider names the metric in the
        body and asks us to wait seconds, not hours, for a burst.
        """
        body = (r.text or "")
        low = body.lower()
        if "per day limit exceeded" in low:
            return True
        if "PerDay" in body:
            delay = self._retry_delay(r)
            return delay > 1800 or delay == 0
        return False

    def _pool_spent(self, r) -> bool:
        """True when this pool's day is gone, not when we asked too fast.

        Cloudflare names it in the body ("you have used up your daily free
        allocation of 10,000 neurons"); Gemini names a per-day quota; a
        per-minute 429 names neither. Only a spent day is worth leaving a pool
        for, and a burst is worth a short wait.
        """
        body = r.text or ""
        low = body.lower()
        if "daily free allocation" in low or "used up your daily" in low:
            return True
        if "neuron" in low and "3040" in body:
            return True
        return self._daily_quota_gone(r)

    def _mark_dead(self, model: str, r) -> bool:
        """Retire a model name this key cannot call at all. True when retired.

        A 429 never retires a model: it cools it down. Marking a model dead for
        the day on one burst answer is what emptied the whole model list two
        seconds after flash-lite had answered 200 three times.
        """
        dead = getattr(self, "_dead_models", None)
        if dead is None:
            dead = self._dead_models = set()
        if r.status_code == 404:
            if self._ckey(model) not in dead:
                log.warning("%s %s does not exist for this key (HTTP 404), not asked again",
                            self.pool, model)
            dead.add(self._ckey(model))
            return True
        return False

    @property
    def _sess(self):
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            if self.cfg.proxy:
                s.proxies.update({"http": self.cfg.proxy, "https": self.cfg.proxy})
            self._local.session = s
        return s

    def _live_models(self, extra=()) -> list:
        """Only Gemini-family ids: a Gemini pool must never be handed qwen.

        Chapter 44 spent 25 turns on cross-provider asks - "gemini call
        translate qwen/qwen3.8-27b" answered 400 every time - because the model
        list was global. A name with a slash in it belongs to another provider.
        """
        dead = getattr(self, "_dead_models", set())
        out: list = []
        for name in tuple(self.TEXT_MODELS) + tuple(extra) + (self.cfg.gemini_model,):
            if not name or "/" in name:
                continue
            if name and name not in out and self._ckey(name) not in dead and not self._cooling(name):
                out.append(name)
        return out

    # ------------------------------------------------------------------ pacing
    _PACE_LOCK = threading.Lock()

    def _gemini_key(self) -> str:
        """The key of the Gemini pool being asked, not the first account's.

        Two Google accounts are two pools with two daily quotas, and the key has
        to follow the pool: reading cfg.gemini_api_key here would send the second
        account's turns to the first one's spent quota, which is the mistake the
        chain was built to prevent.
        """
        spec = self.pool_spec
        if spec is not None and getattr(spec, "kind", "") == "gemini" and spec.key:
            return spec.key
        return self.cfg.gemini_api_key

    def _pace(self, rpm: int | None = None) -> None:
        """Hold every page thread to one shared requests-per-minute budget.

        The budget belongs to the provider: a free service's limit is its own,
        and a second provider must not inherit it. Four pages asking at the same
        instant is a burst no single page would make, and the burst is what came
        back 429 three seconds into a run that had just been answered three times.
        """
        if rpm is None:
            # the pool's own limit first: it is what the service will enforce,
            # and the environment is only a cap on top of it. Reading the
            # environment first let a global 30 override groq's 12.
            own = int(getattr(self.pool_spec, "rpm", 0) or 0)
            # every pool carries its own limit now, table row or environment
            # only, so 12 is the last resort for an engine with no spec at all
            rpm = own or 12
        if rpm <= 0:
            return
        window = 60.0
        times = self._pace_times.setdefault(self.pool, [])
        with Translator._PACE_LOCK:
            for _ in range(2):
                now = time.time()
                while times and now - times[0] > window:
                    times.pop(0)
                if len(times) < rpm:
                    break
                wait = window - (now - times[0]) + 0.2
                log.info("%s pacing: %d calls inside the last minute, waiting %.1fs",
                         self.pool, len(times), max(wait, 0.2))
                time.sleep(max(wait, 0.2))
            times.append(time.time())

    def _ckey(self, model: str) -> str:
        """A model name that carries the provider it belongs to."""
        return f"{self.pool}:{model}"

    def _cool(self, model: str, seconds: float) -> None:
        key = self._ckey(model)
        until = time.time() + max(5.0, float(seconds))
        self._cool_until[key] = max(self._cool_until.get(key, 0.0), until)

    def _cooling(self, model: str) -> bool:
        return self._cool_until.get(self._ckey(model), 0.0) > time.time()

    def _soonest_cooldown(self) -> float:
        now = time.time()
        prefix = self.pool + ":"
        left = [v - now for k, v in self._cool_until.items() if k.startswith(prefix) and v > now]
        return min(left) if left else 0.0

    def _is_down(self) -> bool:
        """True while this provider is in its short give-up window."""
        return time.time() < self._down_until.get(self.pool, 0.0)

    def _mark_down(self, seconds: float = 120.0) -> None:
        self._down_until[self.pool] = time.time() + seconds

    JSON_HINT = ('\n\nAnswer as a JSON object: {"lines": ["...", "..."]} with exactly '
                 'the same number of items as the input, in the same order, nothing else.')

    def _gemini_body(self, model: str, texts: list[str]) -> dict:
        """The request for one model, with the parameters that model needs.

        The Gemini 4 models think at "high" by default and spend the output
        budget reasoning before they write anything: a small cap comes back as a
        200 with no text at all, which reads like a refusal and is not one.
        """
        cfg = {"temperature": 0.35, "maxOutputTokens": 8192}
        if model.startswith("gemini-4"):
            cfg["thinkingConfig"] = {"thinkingLevel": "low"}
        if getattr(self.pool_spec, "json_mode", False):
            # held to JSON: a model that answers in prose or inside a fence was
            # the "did not return a usable JSON array" that retired gemini on
            # chapter 38, and the mime type is what stops it writing prose at all
            cfg["response_mime_type"] = "application/json"
        return {
            "contents": [{"role": "user", "parts": [{"text": (self.prompt_ctx + (self.JSON_HINT if getattr(self.pool_spec, "json_mode", False) else "")) + "\n\n" + json.dumps(texts, ensure_ascii=False)}]}],
            "generationConfig": cfg,
        }

    def _gemini(self, texts: list[str]) -> list[str]:
        last = ""
        # the pool this path belongs to, fixed at entry: the rotation can move
        # while the model walk runs, and taking the name at log time made a
        # Gemini model look like a groq call
        here = self.pool
        # a refused model is waited out, not written off: the whole chapter used
        # to lose its engine because one burst answer was read as a spent day
        budget = float(os.environ.get("TRANSLATE_429_BUDGET", "180") or 180)
        deadline = time.time() + budget
        rounds = int(os.environ.get("TRANSLATE_ROUNDS", "24") or 24)
        for _round in range(rounds):
            for model in self._live_models():
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model}:generateContent"
                )
                # 500 and 503 mean the provider is busy, not that the model is
                # gone. Retry the same model a bounded number of times, then move
                # on as before.
                max_tries = 1 + int(os.environ.get("TRANSLATE_503_RETRIES", "2"))
                tries = 0
                while True:
                    self._pace()
                    r = self._sess.post(
                        url,
                        # the documented REST way to send a Gemini key; works for both
                        # standard keys and the newer auth keys that AI Studio issues
                        headers={"x-goog-api-key": self._gemini_key()},
                        json=self._gemini_body(model, texts),
                        timeout=120,
                    )
                    self._count_call(model, "translate", r.status_code, pool=here)
                    if r.status_code == 429:
                        raw = (r.text or "")
                        delay = self._retry_delay(r)
                        daily = self._daily_quota_gone(r)
                        # a model that says the day's allowance is gone stays gone
                        # for a long while, and walking back to it on every batch
                        # burned the whole pace budget on refusals: cool it for a
                        # quarter of an hour and spend the budget on the models
                        # that still answer. A burst refusal is a short wait.
                        if daily:
                            # The day's allowance belongs to the model, not to the
                            # pool: a free key carries a separate daily allowance
                            # per model. Retiring the whole pool on the first spent
                            # model is what shipped chapter 51 with English
                            # balloons while gemini-3.5-flash-lite still answered.
                            # Bench this model and walk to the next one; the pool
                            # is only spent when no model is left live.
                            dead = getattr(self, "_dead_models", None)
                            if dead is None:
                                dead = self._dead_models = set()
                            dead.add(self._ckey(model))
                            last = f"{model} is out of its daily allocation"
                            log.warning("gemini %s: daily allowance spent, next model", model)
                            break
                        cool = min(max(delay, 20), 75)
                        log.warning(
                            "gemini %s 429 (%s, asks for %ss, cooling %ss): %s",
                            model, "day" if daily else "burst", delay, int(cool),
                            " ".join(raw.split())[:220],
                        )
                        self._cool(model, cool)
                        break
                    other_live = [m for m in self._live_models() if m != model]
                    if r.status_code in (500, 503) and not other_live and tries + 1 < max_tries:
                        tries += 1
                        wait = 2 * (2 ** (tries - 1))
                        log.info(
                            "gemini %s busy (HTTP %s), retry %d/%d in %ss",
                            model, r.status_code, tries, max_tries - 1, wait,
                        )
                        time.sleep(wait)
                        continue
                    break
                if r.status_code != 200:
                    self._mark_dead(model, r)
                if r.status_code == 200:
                    data = r.json()
                    try:
                        raw = data["candidates"][0]["content"]["parts"][0]["text"]
                    except (KeyError, IndexError):
                        last = f"unexpected reply from {model}"
                        log.warning("gemini %s: unexpected reply shape", model)
                        continue
                    parsed = _parse_array(raw, len(texts))
                    if parsed:
                        self._gemini_ok = model
                        return parsed
                    last = f"{model} did not return a usable JSON array"
                    log.warning("gemini %s: no usable JSON array", model)
                    continue
                if r.status_code in (401, 403):
                    raise RuntimeError(
                        "Gemini rejected the API key (HTTP %s). Check GEMINI_API_KEY at aistudio.google.com/apikey."
                        % r.status_code
                    )
                if r.status_code in (404, 429, 500, 503):
                    last = f"HTTP {r.status_code} on {model}"
                    log.warning("gemini %s busy/unavailable (%s), next model", model, r.status_code)
                    continue
                raise RuntimeError(f"Gemini error HTTP {r.status_code}: {r.text[:200]}")
            left = deadline - time.time()
            soon = self._soonest_cooldown()
            # every model this key can call is spent or retired: the next pool
            # answers now instead of the chapter waiting out a day
            if not self._live_models() and self._another_pool():
                raise PoolSpent("gemini", last)
            if not self._live_models() and soon and left > 1:
                nap = min(soon + 1.0, left, 90.0)
                log.info("every gemini model is cooling down, waiting %.0fs", nap)
                time.sleep(max(nap, 1.0))
                continue
            if left <= 1:
                break
            time.sleep(4)
        # out of budget: stop paying the model walk on every batch of the chapter
        # for two minutes, then let a later page try the engine again
        raise PoolFailed("gemini", last)

    READ_PROMPT = (
        "This is a crop from a manhwa page. Transcribe the English lettering "
        "that is visible in it, on one line, keeping the punctuation and the "
        "capital letters exactly as drawn. If the crop holds no English "
        "lettering, answer with nothing at all. Answer with the transcription "
        "only, no quotes, no explanation."
    )

    def _read_models(self) -> list:
        """Ask the API which models this key can actually call.

        Hard-coding model names meant three 404s and then a rate limit on the
        one model that answers, so the leftover-line reader did nothing at all
        in every build. The list endpoint says what exists for this key; flash
        models go first because they take images and are the cheapest that do.
        """
        cached = getattr(self, "_read_model_list", None)
        if cached is not None:
            return cached
        out: list = []
        try:
            r = self._sess.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"x-goog-api-key": self._gemini_key()},
                params={"pageSize": 200},
                timeout=30,
            )
            if r.status_code == 200:
                for m in r.json().get("models", []):
                    name = (m.get("name") or "").split("/")[-1]
                    methods = m.get("supportedGenerationMethods") or []
                    if name and "generateContent" in methods:
                        out.append(name)
                log.info("gemini model list: %s", ", ".join(out[:12]))
            else:
                log.warning("gemini model list: HTTP %s %s", r.status_code, r.text[:200])
        except Exception as exc:  # noqa: BLE001
            log.warning("gemini model list failed: %s", exc)
        out.sort(key=lambda n: (0 if "flash" in n else 1, len(n)))
        self._read_model_list = out
        return out

    def read_crop(self, image) -> str:
        """Read the lettering in a crop with the model, for lines OCR loses.

        Tesseract reads this hand lettering unevenly: the same "THEN...!" comes
        back as "y" from a tight crop and as nothing from a loose one, and a
        chapter keeps a handful of lines it cannot read at any zoom. The
        translation model is multimodal, so the key that translates the chapter
        can also read the line, and a wrong read is worse than a slow one: a
        line left in English is the one thing the reader must never see.
        """
        if not (self._gemini_key() and (self.provider or "").startswith("gemini")):
            return ""
        try:
            import base64
            import io

            buf = io.BytesIO()
            image.convert("RGB").save(buf, format="JPEG", quality=92)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return ""
        body = {
            "contents": [{"role": "user", "parts": [
                {"text": self.READ_PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            ]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 200},
        }
        preferred = getattr(self, "_gemini_ok", None)
        models: list = []
        for name in self._live_models():
            if name not in models:
                models.append(name)
        for model in models:
            if model in getattr(self, "_dead_models", set()):
                continue
            for attempt in range(2):
                try:
                    r = self._sess.post(
                        "https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{model}:generateContent",
                        headers={"x-goog-api-key": self._gemini_key()},
                        json=body,
                        timeout=60,
                    )
                except Exception as exc:  # network: try the next model
                    log.warning("gemini read %s: %s", model, exc)
                    break
                self._count_call(model, "read", r.status_code)
                if r.status_code != 200 and self._mark_dead(model, r):
                    break
                if r.status_code == 200:
                    try:
                        raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                    except (KeyError, IndexError):
                        break
                    text = " ".join((raw or "").strip().split())
                    text = text.strip(" \"'\u201c\u201d")
                    self._gemini_ok = model
                    return text
                # say what google answered: a silent 404 here means the model
                # read never happens and a line OCR lost stays in English
                log.warning("gemini read %s: HTTP %s %s", model, r.status_code, r.text[:200])
                if r.status_code == 429 and attempt == 0:
                    # quota, not naming: wait out the per-minute window once
                    time.sleep(4)
                    continue
                if r.status_code in (401, 403):
                    return ""
                break
        return ""

    def _openai_like(self, texts: list[str], base: str, key: str, model: str) -> list[str]:
        r = self.session.post(
            base.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}"} if key else {},
            json={
                "model": model,
                "temperature": 0.35,
                "messages": [
                    {"role": "system", "content": self.prompt_ctx + (self.JSON_HINT if getattr(prov, "json_mode", False) else "")},
                    {"role": "user", "content": json.dumps(texts, ensure_ascii=False)},
                ],
            },
            timeout=120,
        )
        if r.status_code != 200:
            raise RuntimeError(f"{base} error HTTP {r.status_code}: {r.text[:200]}")
        raw = r.json()["choices"][0]["message"]["content"]
        parsed = _parse_array(raw, len(texts))
        if not parsed:
            raise RuntimeError("the model did not return a usable JSON array")
        return parsed

    def _pollinations(self, texts: list[str]) -> list[str]:
        last = None
        for attempt in range(2):
            try:
                return self._openai_like(texts, "https://text.pollinations.ai/openai", "", "openai")
            except Exception as exc:  # noqa: BLE001
                last = exc
                msg = str(exc)
                wait = 50
                m = re.search(r"after (\d+)s", msg)
                if m:
                    wait = int(m.group(1)) + 8
                if "402" in msg or "429" in msg:
                    wait = min(wait, 15)
                    log.warning("pollinations rate limit, waiting %ss", wait)
                    time.sleep(wait)
                    continue
                raise
        raise PoolFailed("pollinations", last)

    # NLLB-200 on this machine: no network, no quota, no key. Loaded once and
    # kept for the life of the process - the model is 600M int8 and loads in
    # under a second, but there is no reason to pay that per page.
    NLLB_MODEL = os.environ.get("NLLB_MODEL", "/data/home/models/nllb-600m-int8")

    def _nllb_load(self):
        import ctranslate2
        import sentencepiece as spm
        from pathlib import Path
        tr = ctranslate2.Translator(self.NLLB_MODEL, device="cpu",
                                    compute_type="int8", intra_threads=4)
        sp = spm.SentencePieceProcessor()
        sp.load(str(Path(self.NLLB_MODEL) / "sentencepiece.bpe.model"))
        return tr, sp

    def _nllb(self, texts: list[str]) -> list[str]:
        """Translate a page's lines offline, in one batch.

        NLLB wants its language tokens in the stream: the source token in front
        of the encoded line, a target prefix on the decoder, and the
        end-of-sentence token at the end of the source. Leaving that last one
        off is what made the first attempt decode a page of dashes.
        """
        if getattr(self, "_nllb_state", None) is None:
            self._nllb_state = self._nllb_load()
        tr, sp = self._nllb_state
        src_tok, tgt = "eng_Latn", "arb_Arab"

        def pick(item):
            # The pipeline hands an engine one item per line, and an item may be
            # the line itself or the {"before", "line", "after"} object it uses
            # for context. Encoding that object as text translated the Python
            # repr - "{"قبل": "لا... لا...!"} ..." - which the gate then threw
            # away, so a page came back in English while the model was fine.
            if isinstance(item, dict):
                for k in ("line", "text", "src"):
                    if item.get(k):
                        return str(item[k])
                return ""
            return str(item)

        lines = [pick(t) for t in texts]
        batch = [[src_tok] + sp.encode(t, out_type=str) + ["</s>"] for t in lines]
        out = tr.translate_batch(batch, target_prefix=[[tgt]] * len(batch),
                                 beam_size=4, max_decoding_length=256)
        results = []
        for o in out:
            ids = o.hypotheses[0]
            if ids and ids[0] == tgt:
                ids = ids[1:]
            results.append(sp.decode(ids).strip())
        return results

    def _google_free_one(self, text: str) -> str:
        r = self.session.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "ar", "dt": "t", "q": text},
            timeout=40,
        )
        if r.status_code != 200:
            raise RuntimeError(f"google translate HTTP {r.status_code}")
        data = r.json()
        return "".join(part[0] for part in data[0] if part and part[0]).strip()

    def _google_free(self, texts: list[str]) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=6) as pool:
            return list(pool.map(self._google_free_one, texts))

    def _ask_shared(self, payload):
        """Send this page's lines with whatever other pages are asking now."""
        window = float(os.environ.get("TRANSLATE_COALESCE", "2") or 0)
        if window <= 0:
            return self._translate_chunk(payload)
        co = getattr(self, "_co", None)
        if co is None:
            co = self._co = _Coalescer(
                self._translate_chunk,
                window=window,
                max_items=int(os.environ.get("TRANSLATE_BATCH", "0")
                              or getattr(self.pool_spec, "batch", 40) or 40),
                parallel=int(os.environ.get("TRANSLATE_PARALLEL", "4") or 4),
            )
        return co.ask(payload)

    def _chat(self, texts: list[str], prov: Provider) -> list[str]:
        """One OpenAI-compatible request, with the same waits the Gemini path gets.

        Every free service worth adding speaks this shape, so the seam is here:
        the base URL, the key's environment variable, the model and the rate
        limit all come from the provider entry, and nothing about the pipeline
        changes when one is added.
        """
        url = prov.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if prov.key:
            headers["Authorization"] = f"Bearer {prov.key}"
        headers.update(prov.headers or {})
        body = {
            "model": prov.model,
            "temperature": float(getattr(prov, "temperature", 0.35) or 0.35),
            "messages": [
                # an object-mode pool has to be asked for an object in words as
                # well: the base prompt asks for a JSON array, and groq answers
                # that array into json_object mode with HTTP 400
                # json_validate_failed. Chapter 51 spent 35 calls on it.
                {"role": "system", "content": self.prompt_ctx
                 + (self.JSON_HINT if getattr(prov, "json_mode", False) else "")},
                {"role": "user", "content": json.dumps(texts, ensure_ascii=False)},
            ],
        }
        # without this the service's own default cap applies, and a reasoning
        # model spends it thinking and answers with an incomplete array
        if prov.max_tokens:
            body["max_tokens"] = prov.max_tokens
        if getattr(prov, "json_mode", False):
            # the shape these services guarantee is an object, not a bare array:
            # ask for {"lines": [...]} and the bracket scanner takes the array out
            body["response_format"] = {"type": "json_object"}
        budget = float(os.environ.get("TRANSLATE_429_BUDGET", "180") or 180)
        deadline = time.time() + budget
        max_tries = 1 + int(os.environ.get("TRANSLATE_503_RETRIES", "3"))
        tries = 0
        last = ""
        while True:
            if self._cooling(prov.model):
                left = deadline - time.time()
                if left <= 1:
                    break
                nap = max(1.0, min(self._soonest_cooldown() + 1.0, left, 60.0))
                log.info("%s is cooling down, waiting %.0fs", prov.name, nap)
                time.sleep(nap)
                continue
            self._pace(prov.rpm)
            try:
                # a 4-line batch answers in 5 to 30 s; 120 s of silence is a hung
                # call, and four of them cost the slice of chapter 25 ten lines
                r = self._sess.post(url, headers=headers, json=body,
                                    timeout=float(getattr(prov, "timeout", 60.0) or 60.0))
            except requests.exceptions.Timeout:
                tmo = locals().get("tmo", 0) + 1
                log.warning("%s read timed out (%d), asking again", prov.name, tmo)
                if tmo >= int(getattr(prov, "timeouts_before_retire", 3) or 3) or time.time() >= deadline:
                    # the reason has to survive: a timeout used to leave `last`
                    # empty, which is why the log said "kept failing: " and
                    # nothing else
                    last = f"{tmo} read timeout(s) in a row"
                    break
                continue
            self._count_call(prov.model, "translate", r.status_code, pool=prov.name)
            if r.status_code == 200:
                try:
                    data = r.json()
                    raw = data["choices"][0]["message"]["content"]
                except (KeyError, IndexError, ValueError):
                    last = f"unexpected reply from {prov.name}"
                    log.warning("%s: unexpected reply shape", prov.name)
                    break
                usage = data.get("usage") or {}
                if usage:
                    # what the spend is measured in: tokens now, neurons later
                    log.info("%s usage: prompt %s completion %s total %s",
                             prov.name, usage.get("prompt_tokens"),
                             usage.get("completion_tokens"), usage.get("total_tokens"))
                parsed = _parse_array(raw, len(texts))
                if parsed:
                    return parsed
                last = f"{prov.name} did not return a usable JSON array"
                log.warning("%s: no usable JSON array for %d line(s); reply was: %r",
                            prov.name, len(texts), (raw or "")[:400])
                break
            if r.status_code in (401, 403):
                raise RuntimeError(
                    f"{prov.name} rejected the API key (HTTP {r.status_code}). "
                    f"Check {prov.key_env or 'the key'}."
                )
            if r.status_code == 429:
                # a spent day is not a burst: the pool leaves the run on the spot,
                # with no cool-down and no retry, whether or not another pool is
                # left (chapter 40's five-page test spent half an hour cycling)
                if self._pool_spent(r):
                    raise PoolSpent(prov.name, r.text or "")
                delay = self._retry_delay(r)
                cool = max(delay, 20)
                log.warning(
                    "%s 429 (asks for %ss, cooling %ss): %s",
                    prov.name, delay, int(cool), " ".join((r.text or "").split())[:200],
                )
                self._cool(prov.model, cool)
                if time.time() >= deadline:
                    break
                continue
            if r.status_code in (500, 502, 503, 504):
                # a busy model is a wait, not a dead engine: 2s, 5s, 12s with
                # jitter, three attempts, and then this pool is left for the next
                # batch instead of the run looping on it
                if tries < max_tries:
                    wait = (2, 5, 12)[min(tries, 2)] + random.uniform(0, 1.5)
                    tries += 1
                    log.info("%s busy (HTTP %s), retry %d/%d in %.1fs",
                             prov.name, r.status_code, tries, max_tries, wait)
                    time.sleep(wait)
                    continue
                last = f"HTTP {r.status_code} on {prov.name}"
                self._bench(prov.name, last)
                break
            if 400 <= r.status_code < 500:
                # a request this pool refuses outright is refused again on the
                # next batch, and every refusal costs a batch its turn in the
                # chain: groq answered chapter 51 with HTTP 400
                # json_validate_failed on 35 calls and chapter 52 on 13 more.
                # Bench the pool and let the same lines go to the next one.
                detail = " ".join((r.text or "").split())[:200]
                last = f"{prov.name} refused the request (HTTP {r.status_code}): {detail}"
                log.warning("%s refused the request (HTTP %s): %s; benching it for "
                            "this chapter", prov.name, r.status_code, detail[:160])
                self._bench(prov.name, last)
                break
            raise RuntimeError(f"{prov.name} error HTTP {r.status_code}: {(r.text or '')[:200]}")
        raise PoolFailed(prov.name, last)

    def _translate_chunk(self, texts: list[str]) -> list[str]:
        """Ask the pool that is answering, and step back when it stumbles.

        A pool leaves the chapter only on its own quota answer ("you have used up
        your daily free allocation"); a timeout or a malformed reply benches it
        at the back of the queue and it comes round again. The pool that just
        answered keeps the next batch, so the chain does not pay a cold start per
        batch and does not spray four accounts at once.
        """
        if not texts:
            # A request with no lines cannot be answered, and the service still
            # counts it: chapter 55 spent 206 of its 422 answered calls on empty
            # requests that came back {"lines": []}, and every one of them was
            # followed by a stumble, a cool-down and a retry. Nothing is sent for
            # nothing, and the first stack names whoever asked.
            if not getattr(self, "_empty_ask_seen", False):
                self._empty_ask_seen = True
                log.warning("asked to translate no lines at all; nothing sent. %s",
                            " | ".join(l.strip() for l in
                                       traceback.format_stack()[-6:-1]))
            return []
        while True:
            here = self.pool
            if self._out(here) or self._benched_until.get(here, 0.0) > time.time():
                if self._advance() is None:
                    raise RuntimeError(f"no pool left for a batch of {len(texts)} line(s)")
                here = self.pool
            spec = self.pool_spec
            # a pool that is named but has no credentials yet (a chain switched
            # on before the second account exists) is skipped here, once, rather
            # than failing a request per batch
            problem = spec.problem() if spec is not None else ""
            if problem:
                nxt = self._spend(here, problem)
                if nxt is None:
                    raise RuntimeError(f"{here} cannot be used ({problem})") from None
                log.warning("%s cannot be used (%s); the next %d line(s) go to %s",
                            here, problem, len(texts), nxt)
                continue
            try:
                out = self._dispatch(texts, spec)
                self._landed(self.pool)
                self._last_ok = self._pool
                return out
            except PoolSpent as exc:
                nxt = self._spend(exc.pool, exc.detail)
                if nxt is None:
                    raise RuntimeError(str(exc)) from None
                log.warning(
                    "%s is out of its daily allocation (%s); the next %d line(s) go to %s",
                    exc.pool, exc.detail[:160], len(texts), nxt,
                )
                _status(f"⚠️ {exc.pool} خلص رصيده، بحوّل على {nxt}")
            except PoolFailed as exc:
                # a timeout or a malformed reply is one bad turn, not a spent
                # account: the pool goes to the back of the queue with a wait
                # and the same lines go to whichever pool comes round next
                nxt = self._bench(exc.pool, exc.reason)
                if nxt is None:
                    self._mark_down(120)
                    if self.closing:
                        # every page is already drawn, so this call is a
                        # straggler: saying "every provider is down" now lands
                        # on a chapter the reader already has
                        log.warning("no pool left for %d line(s) and the chapter is "
                                    "already drawn (%s); no alarm sent",
                                    len(texts), exc.reason[:120])
                        raise RuntimeError(str(exc)) from None
                    log.warning("no pool left: %s was the last one and it failed (%s)",
                                exc.pool, exc.reason[:160])
                    _status("❌ كل المزوّدين وقفوا، مش هقدر أكمّل بالعربي. "
                            "جرّب تاني بعد شوية أو ابعتلي مفتاح تاني.")
                    raise RuntimeError(str(exc)) from None
                log.warning("%s stumbled (%s); back of the queue, the next %d line(s) go to %s",
                            exc.pool, exc.reason[:160], len(texts), nxt)

    def _dispatch(self, texts: list[str], spec) -> list[str]:
        name = self.pool
        if spec is not None:
            if spec.kind == "gemini":
                return self._gemini(texts)
            return self._chat(texts, spec)
        if name == "gemini":
            return self._gemini(texts)
        if name == "pollinations":
            return self._pollinations(texts)
        if name == "openai":
            return self._openai_like(
                texts, self.cfg.openai_base_url, self.cfg.openai_api_key, self.cfg.openai_model
            )
        if name == "google_free":
            return self._google_free(texts)
        if name == "nllb":
            return self._nllb(texts)
        if name == "stub":
            # A fixed Arabic line, no network. The whole pipeline (OCR, the
            # dialogue filter, the lanes, the paint, the PDF) runs exactly as it
            # does for a real model, which is how a night with no allowance left
            # can still measure the parts that were failing.
            words = ["هذا", "نص", "تجريبي", "للاختبار", "على", "الصفحة", "بلا", "نموذج", "ولا", "تكلفة"]
            # a stand-in for the model's own latency, so a dry run can show
            # whether the lanes overlap instead of queueing
            delay = float(os.environ.get("TRANSLATE_STUB_DELAY", "0") or 0)
            if delay > 0:
                time.sleep(delay)
            return [" ".join(words[: 3 + (len(t) % 5)]) for t in texts]
        if name == "none":
            return [p["line"] if isinstance(p, dict) else p for p in texts]
        raise RuntimeError(f"unknown provider {self.provider!r}")

    # ------------------------------------------------------------------- api
    def _context_payload(self, chunk, texts) -> list[dict]:
        """One item per line: the line to translate, plus its neighbours as context."""
        out = []
        for i, t in chunk:
            before = texts[i - 1] if i > 0 else ""
            after = texts[i + 1] if i + 1 < len(texts) else ""
            out.append({
                "before": (before or "").strip()[:200],
                "line": t,
                "after": (after or "").strip()[:200],
            })
        return out

    def _gate(self, src: str, out: str) -> str:
        """The same refusal the batch path applies, for the other entries.

        Every way a line can reach a model has to end here: the batch, the solo
        call, the rescue and the recovery. A line whose numbers do not match its
        source is not a translation of that line.
        """
        if not (out or "").strip():
            return ""
        why = reject_reason(src, out)
        if why:
            log.warning("line refused by the gate (%s), left as drawn: %r -> %r",
                        why, (src or "")[:40], out[:40])
            return ""
        return out

    def translate_alone(self, text: str, strict: bool = False) -> str:
        """Translate one line with nothing else in the request.

        This is the second way a line reaches a model, so the same gate runs
        here: a line whose numbers do not match its source, or that repeats a
        phrase, is refused rather than drawn.

        The normal request shows the model the neighbouring lines, and it
        sometimes answers with a neighbour's meaning instead of this line's
        ("Is THAT FUCKER THE BOSS OF THE PEOPLE HERE?" came back as the next
        bubble's "إذن، مع مجلس الإدارة..."). The cache is bypassed too, since
        the cached answer for that line is the wrong one.
        """
        if self._chain_dry():
            # every pool has spent its day: one line at a time cannot answer
            # either, and the caller asks once per line, which is how a spent day
            # became hundreds of failure lines
            return ""
        if not (text or "").strip():
            return ""
        if self._is_down():
            # the engine is in its cooldown: a single line is not worth another
            # two-minute wait, the page batch will try again after it
            return ""
        payload = self._context_payload([(0, text)], [text])
        _saved = self.prompt_ctx
        if strict:
            # the fault is this pool's habit, so the retry says the rule again in
            # its own words instead of repeating the same request
            self.prompt_ctx = _saved + "\n\n" + STRICT_NOTE
        try:
            out = self._translate_chunk(payload)
        except Exception as exc:  # noqa: BLE001
            log.warning("solo translation failed: %s", exc)
            return ""
        finally:
            self.prompt_ctx = _saved
        if not out:
            return ""
        first = out[0] if isinstance(out, list) else out
        first = first if isinstance(first, str) else ""
        if first:
            why = reject_reason(text, first)
            if why:
                log.warning("solo translation rejected (%s), left as drawn: %r -> %r",
                            why, (text or "")[:40], first[:40])
                return ""
        return first

    def retry_untranslated(self, rounds: int = 2, budget_s: float = 240.0) -> int:
        """Re-queue the lines that came out of the page loop with no Arabic.

        A line fails once because the pool answering at that moment was busy or
        out of quota, not because the line is untranslatable: on chapter 38, 165
        of 211 bubbles stayed English and every one of them was a pool failure.
        So the lost lines get another pass at the end of the run, when the pools
        that were cooling down have had minutes to come back. Two rounds, a wall
        clock budget, and no repeats: a line that fails again is left alone and
        named in the note. Returns how many lines came back.
        """
        if not self.untranslated:
            return 0
        started = time.time()
        got_back = 0
        for _ in range(max(1, int(rounds))):
            pending = [t for t in self.untranslated if _LATIN_WORD.search(t or "")]
            if not pending:
                break
            log.info("re-queueing %d line(s) no pool answered the first time", len(pending))
            for t in pending:
                if time.time() - started > budget_s:
                    log.warning("re-queue stopped after %.0fs with %d line(s) still English",
                                budget_s, len(self.untranslated))
                    return got_back
                if self._is_down():
                    return got_back
                try:
                    got = self.rescue_line(t)
                except Exception as exc:  # noqa: BLE001 - one line must not end the run
                    log.warning("re-queue of %r failed: %s", t[:40], exc)
                    continue
                if got and _ARABIC.search(got):
                    self.cache[self._key(t)] = got
                    self.fallback_used += 1
                    got_back += 1
                    if t in self.untranslated:
                        self.untranslated.remove(t)
            self._save_cache()
        if got_back:
            log.info("re-queue brought back %d line(s)", got_back)
        return got_back

    def rescue_line(self, text: str) -> str:
        """Ask each pool in the chain once for this one line, then give up.

        A batch that fails fails on the pool answering at that moment, and
        re-asking that same pool with the same shape fails the same way. This
        walks the chain once for the single bubble that is still in Latin: one
        call per pool, no repeats, no loop. A line that no pool answers is left
        exactly as it is and named in the report.
        """
        text = (text or "").strip()
        if not text or self._is_down():
            return ""
        here = self._pool
        start = self._last_ok if 0 <= self._last_ok < len(self._chain) else 0
        order = [(start + k) % len(self._chain) for k in range(len(self._chain))]
        try:
            for i in order:
                name = self._chain[i]
                if self._out(name) or self._benched_until.get(name, 0.0) > time.time():
                    continue
                with self._pool_lock:
                    self._pool = i
                try:
                    got = self._translate_chunk([text])
                except Exception as exc:  # noqa: BLE001 - next pool gets its turn
                    log.warning("rescue on %s failed for %r: %s", name, text[:40], exc)
                    continue
                ar = self._gate(text, (got[0] if got else "") or "")
                if _ARABIC.search(ar):
                    self.cache[self._key(text)] = ar
                    self.fallback_used += 1
                    self._last_ok = i
                    log.info("rescue on %s answered %r", name, text[:40])
                    return ar
        finally:
            with self._pool_lock:
                self._pool = here
        return ""

    def _recover_alone(self, chunk, result, texts=None) -> None:
        if _fast_page():
            # One line at a time, one attempt each, and only for the lines the
            # batch actually lost. The batch shape that just failed is not asked
            # again: the same request to the same pool fails the same way, which
            # is how chapter 24 page 3 kept its English. Whatever still has no
            # Arabic after its own single attempt is left alone and recorded.
            for i, t in chunk:
                got = self.rescue_line(t) if _LATIN_WORD.search(t or "") else ""
                if got and _ARABIC.search(got):
                    result[i] = got
                    continue
                result[i] = ""
                if t not in self.untranslated:
                    self.untranslated.append(t)
            return
        """Re-ask a dead batch whole once, then line by line, before giving up.

        A batch the model answered with something unparseable is one bad reply,
        not a dead engine. Asking the same batch again costs one call and covers
        every line in it; asking each line on its own costs one call per line,
        and a chapter that does that a few times per page spends a whole day's
        free allowance on retries. So the batch is re-asked once first, and only
        the lines still missing after that are asked alone.
        """
        texts = texts if texts is not None else [t for _, t in chunk]
        pending = [(i, t) for i, t in chunk]
        if len(pending) > 1:
            try:
                got = self._translate_chunk(self._context_payload(pending, texts))
            except Exception as exc:  # noqa: BLE001
                got = None
                log.warning("batch retry failed: %s", exc)
            if got and len(got) == len(pending):
                for (i, t), g in zip(pending, got):
                    g = self._gate(t, g) if isinstance(g, str) else g
                    if isinstance(g, str) and _ARABIC.search(g):
                        result[i] = g
                        self.cache[self._key(t)] = g
                        self.fallback_used += 1
                pending = [(i, t) for (i, t) in pending if not result[i]]
        for i, t in pending:
            got = ""
            for attempt in range(2):
                got = self.translate_alone(t)
                if got and _ARABIC.search(got):
                    break
                time.sleep(1 + 2 * attempt)
            if got and _ARABIC.search(got):
                result[i] = got
                self.cache[self._key(t)] = got
                self.fallback_used += 1
            else:
                result[i] = ""
                if t not in self.untranslated:
                    self.untranslated.append(t)

        # the ship gate reads this list, and it has to be honest whatever engine
        # answered: a line that came back still in English, or with no Arabic at
        # all, is a line the chapter cannot ship
        for i, t in enumerate(texts):
            if t.strip() and not _ARABIC.search(result[i] or ""):
                if t not in self.untranslated:
                    self.untranslated.append(t)

    STUB_LINE = "هذا نص تجريبي لفحص الرسم فقط"

    # words that are capitalised because they start a sentence, not because
    # they are a name
    NAME_STOP = {
        "the", "this", "that", "these", "those", "what", "when", "where", "who",
        "why", "how", "you", "your", "yours", "his", "her", "hers", "they",
        "them", "their", "she", "he", "but", "and", "not", "now", "then",
        "there", "here", "just", "come", "get", "look", "wait", "yes", "oh",
        "ah", "my", "our", "all", "one", "two", "three", "kill", "stop", "go",
        "do", "did", "does", "is", "are", "was", "were", "have", "has", "had",
        "will", "would", "can", "could", "should", "if", "so", "because",
        "for", "with", "from", "into", "about", "after", "before", "again",
        "still", "even", "only", "very", "too", "also", "well", "okay", "sir",
        "mister", "mr", "mrs", "miss", "please", "thank", "thanks", "sorry",
        "damn", "hell", "god", "what", "who", "huh", "hey", "yeah", "no",
        "man", "boy", "girl", "kid", "guys", "everyone", "someone", "nobody",
    }

    def _harvest_names(self, texts: list[str]) -> list[str]:
        """The proper nouns this page carries, so one spelling can be pinned."""
        seen: list[str] = []
        for t in texts:
            for w in re.findall(r"\b[A-Z][a-z]{2,}\b", t or ""):
                if w.lower() in self.NAME_STOP:
                    continue
                if w not in seen:
                    seen.append(w)
        return seen

    def _names_note(self, texts: list[str]) -> str:
        """Pin one Arabic spelling per name, once per chapter.

        A name is translated once, in a tiny call of its own, and then travels
        with every later request so page 17 spells it the way page 1 did.
        """
        if getattr(self, "_pinning", False):
            return ""
        names = getattr(self, "names", None)
        if names is None:
            names = self.names = {}
        new = [n for n in self._harvest_names(texts) if n not in names]
        if new:
            self._pinning = True
            saved = self.prompt_ctx
            try:
                self.prompt_ctx = (
                    "You are given character and place names from a comic. Write each one "
                    "in Arabic letters the way an Arabic translator of this comic would "
                    "spell it, transliterating the sound. Keep the order. Reply with a "
                    "JSON array of strings of exactly the same length, nothing else.")
                got = self.translate(new)
            except Exception as exc:  # noqa: BLE001 - names are a nicety, not a gate
                log.warning("name pin failed: %s", exc)
                got = []
            finally:
                self.prompt_ctx = saved
                self._pinning = False
            for n, a in zip(new, got or []):
                if a and a.strip():
                    names[n] = a.strip()
        if not names:
            return ""
        return ("\n\nSpell every one of these names exactly like this, every time it "
                "appears: " + ", ".join(f"{k} = {v}" for k, v in sorted(names.items())[:40]))

    def translate(self, texts: list[str]) -> list[str]:
        """Translate a list of lines, preserving order. Failures fall back to the English."""
        if (self._provider or "").strip().lower() == "stub":
            # Offline check of the drawing path: no model, no network, a fixed
            # Arabic line in every balloon so the pages can be looked at.
            return [self.STUB_LINE if (t or "").strip() else "" for t in texts]
        # every line, whatever path produced it, passes here first
        cleaned: list[str] = []
        for t in texts:
            c = clean_numbers(t)
            cleaned.append(t if c is None else c)
        texts = cleaned
        _names_note = ""
        try:
            _names_note = self._names_note(texts)
        except Exception as _exc:  # noqa: BLE001
            log.warning("name list unavailable: %s", _exc)
        _saved_prompt = self.prompt_ctx
        if _names_note:
            self.prompt_ctx = _saved_prompt + _names_note
        try:
            return self._translate_inner(texts)
        finally:
            self.prompt_ctx = _saved_prompt

    def _translate_inner(self, texts: list[str]) -> list[str]:
        result = [""] * len(texts)
        todo: list[tuple[int, str]] = []
        for i, t in enumerate(texts):
            key = self._key(t)
            if key in self.cache:
                # a cached line that today's rules would reject is a miss: the
                # cache kept the shredded number from before the guard existed
                if reject_reason(t, self.cache[key]):
                    log.info("cached line rejected by the guard, asking again: %r", t[:40])
                    del self.cache[key]
                else:
                    log.info("cached line: %r -> %r", (t or "")[:50], (self.cache[key] or "")[:50])
                    result[i] = self.cache[key]
            elif not t.strip():
                result[i] = ""
            else:
                todo.append((i, t))
        todo = [(i, t) for i, t in todo if not result[i]]

        # one request never carries more lines than the provider is known to
        # answer inside its output cap: cloudflare truncated every reply that ran
        # long, and a truncated reply is a page with no Arabic on it
        # The scene travels in the prompt, and the batch is doubled with it:
        # measured on chapter 42 with the cache off, 40 lines per request cost
        # 1090 s for two pages against 2184 s at 20. A reply that runs long is
        # halved and asked again below, so the bigger batch cannot lose a line.
        step = max(1, min(40, max(20, int(getattr(self.pool_spec, "batch", 20) or 20) * 2)))
        for start in range(0, len(todo), step):
            if self._chain_dry():
                # every pool has spent its day, so no batch can be answered.
                # Walking the rest of the chapter one failed batch at a time
                # floods the log and the clock (chapter 55: 618 such failures,
                # chapter 56: 842) without ever translating a line. Say it once,
                # mark the lines, and let the pages be written.
                _left = todo[start:]
                log.warning("every pool is out for this chapter: %d line(s) stay in "
                            "English without being asked", len(_left))
                for i, t in _left:
                    result[i] = t
                    if t not in self.untranslated:
                        self.untranslated.append(t)
                break
            first = todo[start : start + step]
            lines = [t for _, t in first]
            # keep each request small
            while sum(len(x) for x in lines) > MAX_CHARS and len(lines) > 1:
                lines = lines[: len(lines) // 2]
            # A chunk that comes back unusable is halved and asked again, down to
            # a single line. A reply that runs into the output cap is truncated
            # mid-array, and the smaller the request the likelier a whole array
            # comes back: groq answered chapter 38 with two to twenty-eight
            # completion tokens on every ten-line batch and with a complete array
            # on a one-line one. One line at a time is slow, and slow is what a
            # translated line costs against an English one.
            # Short lines are the weak spot: four words or fewer go to the
            # strongest pool first, not to whatever the rotation left in place.
            if all(len((t or "").split()) <= 4 for _, t in first):
                with self._pool_lock:
                    for _i, _name in enumerate(self._chain):
                        if not self._out(_name):
                            self._pool = _i
                            break
            queue: list[list[tuple[int, str]]] = [first[: len(lines)]]
            _empties = 0
            while queue:
                chunk = queue.pop(0)
                payload = self._context_payload(chunk, texts)
                translated = None
                try:
                    translated = self._ask_shared(payload)
                except Exception as exc:  # noqa: BLE001
                    log.warning("translation failed for %d line(s): %s", len(chunk), exc)
                    if self._chain_dry():
                        # the last pool spent its day on this batch: halving it and
                        # asking each line alone cannot succeed, and that churn is
                        # what turned one spent day into hundreds of failures
                        for i, t in chunk:
                            result[i] = t
                            if t not in self.untranslated:
                                self.untranslated.append(t)
                        queue.clear()
                        continue
                if translated is None:
                    _empties += 1
                    if _empties > 2 and not self._is_down():
                        # Two shrugs from the pools on this batch is enough: no
                        # more halving. Each remaining line is asked on its own,
                        # rotating the chain between asks, because a single line
                        # is the one shape this model answers reliably.
                        log.info("two empty answers on this batch; asking the "
                                 "remaining %d line(s) one at a time", len(chunk))
                        for i, src in chunk:
                            got = ""
                            try:
                                self._advance()
                                got = (self.translate_alone(src) or "").strip()
                            except Exception as exc:  # noqa: BLE001
                                log.warning("solo ask failed for %r: %s", src[:40], exc)
                            if got and not reject_reason(src, got):
                                result[i] = got
                                self.cache[self._key(src)] = got
                            else:
                                result[i] = src
                                if src not in self.untranslated:
                                    self.untranslated.append(src)
                        continue
                    # Splitting is for a reply that came back unusable, not for a
                    # chain that is down: with every pool retired, ten lines
                    # halved to one would spend the chapter's minutes on calls
                    # that cannot answer. The retry budget is capped per run for
                    # the same reason.
                    if (len(chunk) > 1 and not self._is_down()
                            and self._split_calls < self._split_budget):
                        self._split_calls += 1
                        mid = len(chunk) // 2
                        queue[:0] = [chunk[:mid], chunk[mid:]]
                        continue
                    # a plain machine translation beats leaving English in the
                    # bubble. Pollinations is out of the chain on purpose: one
                    # reply per 45 seconds per IP cost chapter 25 most of its
                    # 45 minutes for twelve lines.
                    try:
                        translated = self._google_free([t for _, t in chunk])
                        self.fallback_used += len(chunk)
                    except Exception as exc2:  # noqa: BLE001
                        log.warning("fallback translation also failed: %s", exc2)
                        i, t = chunk[0]
                        result[i] = t
                        if t not in self.untranslated:
                            self.untranslated.append(t)
                        continue
                # A batch can come back short, or in Latin transliteration
                # instead of Arabic: the model answered some of the lines and
                # skipped the rest. Asking again for only the missing lines is
                # cheaper than the gate refusing them, and splitting them in half
                # down to single lines is what gets an answer at all.
                _pairs = list(zip(chunk, translated))
                _missing = [(i, src) for (i, src), dst in _pairs
                            if not (dst or "").strip() or not _ARABIC.search(dst or "")]
                if (0 < len(_missing) < len(chunk) and not self._is_down()
                        and self._split_calls < self._split_budget):
                    self._split_calls += 1
                    log.info("%d of %d line(s) came back empty or not in Arabic; "
                             "asking again for just those", len(_missing), len(chunk))
                    queue[:0] = [_missing]
                    _pairs = [pr for pr in _pairs if pr[0] not in _missing]
                for (i, src), dst in _pairs:
                    dst = (dst or "").strip() or src
                    why = reject_reason(src, dst)
                    if why:
                        # one retry, on a different pool: the pool that answered
                        # is the one whose habit produced this line
                        log.info("translation rejected (%s), retrying on another pool: %r -> %r",
                                 why, src[:50], dst[:50])
                        try:
                            self._advance()
                            again = (self.translate_alone(
                                src, strict=why.startswith("transliteration")) or "").strip()
                        except Exception as exc:  # noqa: BLE001 - keep the English
                            again = ""
                            log.warning("the retry for %r failed: %s", src[:40], exc)
                        if again and not reject_reason(src, again):
                            dst = again
                        else:
                            log.warning("translation rejected twice, left as drawn: %r", src[:50])
                            result[i] = src
                            if src not in self.untranslated:
                                self.untranslated.append(src)
                            continue
                    if not _ARABIC.search(dst) and _LATIN_WORD.search(src):
                        # the model handed the English back: one plain machine
                        # pass beats leaving an English bubble in an Arabic chapter
                        try:
                            alt = self._google_free([src])[0].strip()
                            if _ARABIC.search(alt):
                                dst = alt
                                self.fallback_used += 1
                        except Exception as exc:  # noqa: BLE001 - keep the echo
                            log.warning("second try for %r failed: %s", src[:40], exc)
                    result[i] = dst
                    self.cache[self._key(src)] = dst
                self._save_cache()
                if self.pool in ("gemini", "pollinations", "openai"):
                    time.sleep(float(os.environ.get("TRANSLATE_PAUSE", "0.4")))
        # Last gate, over every pair whatever produced it: a cached line, a
        # fallback, a retry. Nothing leaves this function that today's rules
        # would refuse, and a line that cannot be fixed keeps its English.
        for i, t in enumerate(texts):
            out = (result[i] or "").strip()
            if not (t or "").strip() or not out:
                continue
            why = reject_reason(t, out)
            if not why:
                continue
            log.warning("final gate rejected a line (%s), retrying once: %r -> %r",
                        why, (t or "")[:50], out[:50])
            again = ""
            try:
                again = (self.translate_alone(
                    t, strict=why.startswith("transliteration")) or "").strip()
            except Exception as exc:  # noqa: BLE001
                log.warning("the final gate's retry failed: %s", exc)
            if again and not reject_reason(t, again):
                result[i] = again
                self.cache[self._key(t)] = again
            else:
                log.warning("final gate: left as drawn: %r", (t or "")[:50])
                result[i] = t
                if t not in self.untranslated:
                    self.untranslated.append(t)
        return result
