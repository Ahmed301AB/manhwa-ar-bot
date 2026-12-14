"""All settings come from environment variables, with sane defaults."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import providers

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def _chain_from_env() -> list:
    """The pools to ask, in order, with a second Google account added when it has a key.

    A second Gemini account is only a second pool if its own key exists, so it is
    appended right after the first Gemini pool rather than waiting for someone to
    remember to edit TRANSLATE_CHAIN. A chain that already names it is left alone.
    """
    chain = [n.strip().lower() for n in (_env("TRANSLATE_CHAIN") or "").split(",") if n.strip()]
    if _env("GEMINI2_API_KEY") and "gemini2" not in chain:
        if "gemini" in chain:
            chain.insert(chain.index("gemini") + 1, "gemini2")
        else:
            chain.append("gemini2")
    return chain


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


@dataclass
class Config:
    telegram_token: str = ""
    provider: str = "gemini"
    # independent pools, in the order they are asked: "cloudflare,cloudflare2"
    chain: list = field(default_factory=list)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    default_series_url: str = "https://www.mgeko.cc/manga/rust/"
    max_pages: int = 60
    max_blocks_per_page: int = 40
    min_ocr_conf: float = 40.0
    ocr_scale: float = 1.0
    font_path: str = str(ROOT / "assets/fonts/NotoNaskhArabic-Bold.ttf")
    font_regular: str = str(ROOT / "assets/fonts/NotoNaskhArabic-Regular.ttf")
    page_target_ratio: float = 1.45
    slice_pages: bool = False
    workdir: Path = Path("/tmp/manhwa-bot")
    proxy: str = ""
    # internal
    request_timeout: int = 40
    user_agent: str = (
        "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/121.0.0.0 Mobile Safari/537.36"
    )
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Config":
        c = cls(
            telegram_token=_env("TELEGRAM_BOT_TOKEN"),
            provider=(_env("TRANSLATE_PROVIDER", "gemini") or "gemini").lower(),
            chain=_chain_from_env(),
            gemini_api_key=_env("GEMINI_API_KEY"),
            gemini_model=_env("GEMINI_MODEL", "gemini-2.5-flash"),
            openai_base_url=_env("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            openai_api_key=_env("OPENAI_API_KEY"),
            openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
            default_series_url=_env("DEFAULT_SERIES_URL", "https://www.mgeko.cc/manga/rust/"),
            max_pages=_env_int("MAX_PAGES", 60),
            max_blocks_per_page=_env_int("MAX_BLOCKS_PER_PAGE", 40),
            min_ocr_conf=_env_float("MIN_OCR_CONF", 40.0),
            ocr_scale=_env_float("OCR_SCALE", 1.0),
            page_target_ratio=_env_float("PAGE_TARGET_RATIO", 1.45),
            slice_pages=_env("SLICE_PAGES", "0").lower() in ("1", "true", "yes", "on"),
            workdir=Path(_env("WORKDIR", "/tmp/manhwa-bot")),
            proxy=_env("HTTP_PROXY_URL"),
        )
        fp = _env("FONT_PATH")
        if fp:
            c.font_path = fp if os.path.isabs(fp) else str(ROOT / fp)
        if not os.path.exists(c.font_path):
            c.font_path = str(ROOT / "assets/fonts/NotoNaskhArabic-Bold.ttf")
        if not os.path.exists(c.font_regular):
            c.font_regular = c.font_path
        c.workdir.mkdir(parents=True, exist_ok=True)
        return c

    def check(self) -> list[str]:
        """Return a list of human-readable configuration problems.

        Which service answers is configuration now, so the check asks the
        provider table rather than keeping its own list of names: a provider
        added through the environment is checked the same way as a built-in one.
        """
        problems = []
        names = self.chain or [self.provider]
        pool_problems: list[str] = []
        usable = False
        for i, name in enumerate(names):
            spec = providers.resolve(name, primary=(i == 0))
            if spec is None:
                if name in providers.LOCAL_ENGINES:
                    usable = True
                    continue
                pool_problems.append(f"{name}: no base URL, model or key for this pool")
                continue
            problem = spec.problem()
            if problem:
                pool_problems.append(problem)
            else:
                usable = True
        # one usable pool is enough: a chain that still has an account with
        # neurons left is a working configuration, not a broken one
        if not usable:
            problems.extend(pool_problems or ["no usable translate provider"])
        if not os.path.exists(self.font_path):
            problems.append(f"Arabic font not found at {self.font_path}")
        return problems
