"""Where the Arabic comes from, as configuration rather than code.

A provider is a name, the shape of its API, a base URL, the environment variable
that holds its key, a model, and its own limits. Adding one is a dict entry here
or four environment variables in the workflow; the pipeline does not change.

Two shapes are understood:

* ``gemini`` - Google's own generateContent endpoint, the default and the path
  the pipeline was built on.
* ``openai`` - any OpenAI-compatible ``/chat/completions`` endpoint. Most of the
  free services (Groq, Cerebras, Together, OpenRouter, Mistral, GitHub Models,
  Cloudflare's gateway) speak this, which is why the seam is shaped around it.

A provider carries its own ``rpm`` so that one service's rate limit never becomes
another service's budget.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


@dataclass(frozen=True)
class Provider:
    name: str
    kind: str = "openai"          # "gemini" or "openai"
    base_url: str = ""            # openai only: everything before /chat/completions
    model: str = ""
    key_env: str = ""             # the environment variable holding the key
    rpm: int = 12                 # calls a minute, this provider alone
    batch: int = 40               # most lines one request may carry
    max_tokens: int = 4096        # output cap sent with each request, 0 to omit
    timeout: float = 60.0         # read timeout for one request, in seconds
    json_mode: bool = False       # the service can be held to a JSON object
    # translation wants the likeliest wording, not a varied one: temperature 0
    # is what the Manga Translator app sends, and it is what keeps a line that
    # comes back twice (a retry, a re-asked page) worded the same way
    temperature: float = 0.0
    timeouts_before_retire: int = 3   # consecutive read timeouts that retire a pool
    headers: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return _env(self.key_env) if self.key_env else ""

    def problem(self) -> str:
        """What is missing for this provider to be usable, or '' when it is."""
        if self.kind == "gemini" and not self.key:
            return f"{self.name}: {self.key_env or 'GEMINI_API_KEY'} is empty"
        if self.kind == "openai":
            if not self.base_url:
                return f"{self.name}: no base URL"
            if not self.model:
                return f"{self.name}: no model"
            if self.key_env and not self.key:
                return f"{self.name}: {self.key_env} is empty"
        return ""


# Providers that are known to work with this pipeline. Everything else is a
# name plus environment variables, so a new service needs no code at all.
PROVIDERS: dict[str, Provider] = {
    "gemini": Provider(
        name="gemini",
        kind="gemini",
        model=_env("GEMINI_MODEL", "gemini-flash-lite-latest"),
        key_env="GEMINI_API_KEY",
        # the pool's own limit, written down here rather than read from the
        # environment: TRANSLATE_RPM used to be baked into every entry at import,
        # so "the provider's own limit" was the same number everywhere and a
        # global 30 quietly became groq's limit too, at two and a half times what
        # groq allows. A global cap is applied in resolve() instead.
        rpm=12,
        # ten to twenty lines per request once the reply is held to JSON; the
        # 503s are a busy model, not a big request, and the backoff handles them
        batch=15,
        json_mode=True,
        # a 503 from a busy model came back inside a couple of seconds; 30 is a
        # hung call, and 120 was three of them spent on one batch
        timeout=30.0,
    ),
    "cloudflare": Provider(
        name="cloudflare",
        kind="openai",
        base_url=_env("TRANSLATE_BASE_URL") or (
            "https://api.cloudflare.com/client/v4/accounts/%s/ai/v1"
            % _env("CLOUDFLARE_ACCOUNT_ID") if _env("CLOUDFLARE_ACCOUNT_ID") else ""
        ),
        # Llama 3.3 70B, measured on chapter 42 against gemma-4-26b on the same
        # two pages: the shout that came out "مما هذا؟!" as Gemma became
        # "ما هذا بحق الجحيم؟!" here, and the run took 415 s against 2184 s.
        model=_env("TRANSLATE_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"),
        key_env="TRANSLATE_API_KEY",
        json_mode=True,
        temperature=0.0,
        timeouts_before_retire=2,
        # Cloudflare allows 300 text-generation requests a minute for this model,
        # so the 12 we used to send was our own brake, not theirs. 60 still sits
        # five times inside their ceiling and no longer costs a chapter anything.
        rpm=60,
        # gemma on Workers AI spends most of its output budget reasoning before it
        # writes. 40 lines came back as an incomplete array and 20 came back clean,
        # and on chapter 25 a batch of 20 still hit the 4096 cap on 16 of 46 calls
        # and answered with nothing: the reply was truncated mid-thought every time
        # it ran long. Ten lines per request leaves the JSON room, and the cap
        # itself is now 8192 so a long reasoning pass still finishes its array.
        batch=10,
        max_tokens=8192,
    ),
    # A second Google account: the same service, its own free quota per day. It
    # is a pool of its own for the same reason cloudflare2 is, and it must carry
    # its own key: the Gemini path reads the key of the pool it is asking.
    "gemini2": Provider(
        name="gemini2",
        kind="gemini",
        model=_env("GEMINI2_MODEL", _env("GEMINI_MODEL", "gemini-flash-lite-latest")),
        key_env="GEMINI2_API_KEY",
        rpm=12,
        batch=15,
        json_mode=True,
        timeout=30.0,
    ),
    # A second Cloudflare account: same service, its own 10,000 neurons a day,
    # its own key. It is a pool of its own precisely because the daily allowance
    # is counted per account, so a spent first account leaves this one untouched.
    "cloudflare2": Provider(
        name="cloudflare2",
        kind="openai",
        base_url=_env("CLOUDFLARE2_BASE_URL"),
        model=_env("CLOUDFLARE2_MODEL",
                   _env("TRANSLATE_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")),
        key_env="CLOUDFLARE2_API_KEY",
        rpm=60,
        # this account never answered on chapter 38: five turns, three read
        # timeouts in a row, and the pool was dropped having done nothing. Its
        # endpoint is slower than the first account's, so it gets a longer read
        # and a smaller request instead of being retired for the chapter
        batch=6,
        max_tokens=8192,
        json_mode=True,
        temperature=0.0,
        timeouts_before_retire=2,
        timeout=float(_env("CLOUDFLARE2_TIMEOUT", "150") or 150),
    ),
  "groq": Provider(
    name="groq",
    kind="openai",
    base_url=_env("GROQ_BASE_URL"),
    model=_env("GROQ_MODEL", "qwen/qwen3.8-27b"),
    key_env="GROQ_API_KEY",
    # groq publishes, for this model, 30 requests a minute but only 8,000 tokens
    # a minute, and a request carries a prompt of about 770 tokens before it
    # carries a line: ten requests a minute is what the token limit allows, and
    # pacing by requests alone at 30 is what spent chapter 55 on 150 rate-limit
    # answers. Token-aware pacing is the real fix; this number respects the
    # tighter of the two limits meanwhile.
    rpm=10,
    # groq answered ten-line batches with two to twenty-eight completion tokens
    # and a one-line request with a whole array: the request was too big for what
    # it finishes inside its cap. Six lines at temperature 0, and JSON mode so
    # the reply cannot be prose.
    batch=6,
    max_tokens=8192,
    json_mode=True,
    temperature=0.0,
  ),
    "openai": Provider(
        name="openai",
        kind="openai",
        base_url=_env("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        model=_env("OPENAI_MODEL", "gpt-4o-mini"),
        key_env="OPENAI_API_KEY",
        rpm=12,
    ),
}

# Names that are not OpenAI-shaped providers at all: they keep their own code
# paths and must not be resolved into a Provider.
LOCAL_ENGINES = {"pollinations", "google_free", "none", "stub"}


def _pool_rpm(name: str, default: int) -> int:
    """A pool's pace: its own <NAME>_RPM, else its written-down limit, else 12.

    One rule for every pool, whether it has a row in the table or exists only as
    environment variables. A pool that is nothing but three variables has no
    limit written down anywhere, so it used to take a hardcoded 12 and ignore its
    own name: a pool that declared GROQ_RPM=8 was still paced at 12. The global
    TRANSLATE_RPM stays what it says on the tin, a cap over all of them, never a
    floor under one.
    """
    prefix = name.upper().replace("-", "_")
    own = int(_env(prefix + "_RPM", "0") or 0)
    rpm = own or default
    cap = int(_env("TRANSLATE_RPM", "0") or 0)
    if cap:
        rpm = min(cap, rpm) if rpm and rpm > 0 else cap
    return rpm


def resolve(name: str, primary: bool = True) -> Provider | None:
    """The provider behind a name, or None for a built-in non-provider engine.

    A name that is not in the table becomes a provider described entirely by
    environment variables:

        TRANSLATE_PROVIDER=groq
        TRANSLATE_BASE_URL=https://api.groq.com/openai/v1
        TRANSLATE_MODEL=llama-3.3-70b-versatile
        TRANSLATE_API_KEY=...
        TRANSLATE_RPM=20
    """
    name = (name or "gemini").strip().lower()
    if name in LOCAL_ENGINES:
        return None
    if name in PROVIDERS:
        prov = PROVIDERS[name]
        changes = {}
        # a pool can be given its own limit by name (GROQ_RPM, CLOUDFLARE_RPM),
        # and the global TRANSLATE_RPM is a cap on top of whatever the pool ends
        # up with. Neither can raise a pool past the limit written down in the
        # table unless it names that pool, which is a deliberate choice.
        rpm = _pool_rpm(name, prov.rpm)
        if rpm != prov.rpm:
            changes["rpm"] = rpm
        batch = int(_env("TRANSLATE_BATCH", "0") or 0)
        if batch and batch != prov.batch:
            changes["batch"] = batch
        tokens = int(_env("TRANSLATE_MAX_TOKENS", "0") or 0)
        if tokens and tokens != prov.max_tokens:
            changes["max_tokens"] = tokens
        return Provider(**{**prov.__dict__, **changes}) if changes else prov
    if not primary:
        # a second pool in a chain is a name plus its own three variables
        # (CLOUDFLARE2_BASE_URL, CLOUDFLARE2_MODEL, CLOUDFLARE2_API_KEY).
        # Falling back to the primary's base URL here would quietly ask the same
        # spent account again under a second name, which is the one mistake this
        # whole change exists to prevent.
        prefix = name.upper().replace("-", "_")
        base = _env(prefix + "_BASE_URL")
        model = _env(prefix + "_MODEL")
        if not base or not model:
            return None
        return Provider(
            name=name,
            kind=_env(prefix + "_KIND", "openai") or "openai",
            base_url=base,
            model=model,
            key_env=_env(prefix + "_KEY_ENV", prefix + "_API_KEY") or prefix + "_API_KEY",
            rpm=_pool_rpm(name, 12),
        )
    base = _env("TRANSLATE_BASE_URL")
    model = _env("TRANSLATE_MODEL")
    if not base or not model:
        return None
    return Provider(
        name=name,
        kind=_env("TRANSLATE_KIND", "openai") or "openai",
        base_url=base,
        model=model,
        key_env=_env("TRANSLATE_KEY_ENV", "TRANSLATE_API_KEY") or "TRANSLATE_API_KEY",
        rpm=_pool_rpm(name, 12),
    )


def resolve_chain(names: list[str]) -> list:
    """Resolve an ordered list of pool names, each to its own provider.

    A chain is a list of independent pools, usually two accounts on the same
    service: the first answers until its day is gone, then the next one does.
    The first name keeps the TRANSLATE_* variables it always had; every later
    one must bring its own, so a chain entry can never inherit the primary's
    key and quietly ask the same spent account again.
    """
    return [resolve(n, primary=(i == 0)) for i, n in enumerate(names) if n]
