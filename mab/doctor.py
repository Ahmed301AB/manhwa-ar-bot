"""Check the machine is ready: python deps, tesseract + English data, Arabic font, API key."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

from .config import Config


def main() -> int:
    ok = True
    print("python      :", sys.version.split()[0])
    for mod in ("requests", "bs4", "PIL", "lxml", "numpy"):
        try:
            __import__(mod)
            print(f"module {mod:<6}: ok")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"module {mod:<6}: MISSING ({exc})")

    tess = os.environ.get("TESSERACT_CMD", "tesseract")
    if shutil.which(tess):
        try:
            out = subprocess.run([tess, "--list-langs"], capture_output=True, timeout=30)
            raw = out.stdout.decode("utf-8", "replace").splitlines()
            langs = [ln.strip() for ln in raw[1:] if ln.strip() and ":" not in ln and " " not in ln]
            has_eng = "eng" in langs
            print("tesseract   : ok, languages:", ", ".join(langs))
            if not has_eng:
                ok = False
                print("              MISSING English data: install the 'eng' traineddata file")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print("tesseract   : found but not usable:", exc)
    else:
        ok = False
        print("tesseract   : NOT INSTALLED (needed to find the English lettering)")

    cfg = Config.load()
    print("arabic font :", cfg.font_path, "ok" if os.path.exists(cfg.font_path) else "MISSING")
    if not os.path.exists(cfg.font_path):
        ok = False
    print("provider    :", cfg.provider)
    for problem in cfg.check():
        print("problem     :", problem)
        ok = False
    print("tesseract cmd:", tess)
    print("\nREADY" if ok else "\nNOT READY - fix the lines above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
