# Manhwa → Arabic, in a Telegram bot

Send the bot a chapter link (or a chapter number, or the page images themselves).
It fetches the pages, finds the English lettering, paints over it, writes Modern
Standard Arabic (فصحى) in the same place, and sends you back a PDF. It also keeps the translated
page images, so you can ask for those with `/images`.

Everything runs in one Python process. No web server, no domain, no database.

```
Telegram -> mab.bot -> mab.fetch -> mab.pages -> mab.ocr -> mab.translate
                                                    |
                                  mab.bubble + mab.render  (cover + write Arabic)
                                                    |
                                              mab.pdf  (PDF back to Telegram)
```

---

## 1. What you need before you start

| Thing | Where to get it | Costs |
|---|---|---|
| Telegram bot token | Talk to **@BotFather** in Telegram -> `/newbot` -> copy the token | free |
| Translation key | **aistudio.google.com/apikey** -> "Create API key" (a Google account is enough) | free tier |
| This project | the zip you were given (`manhwa-ar-bot.zip`) | - |

The output is **Modern Standard Arabic (فصحى)** by default. If you ever want Egyptian
dialect instead, set `ARABIC_STYLE=egyptian` (see section 5).

You can skip the translation key if you set `TRANSLATE_PROVIDER=pollinations`
(no key at all, slower, and it rate-limits hard: one reply every 45 seconds per IP).

---

## 2. Run it on the phone (Termux) - no computer, no hosting, no card

This is the route to take if you want it to live on the phone itself. Termux is a
free Linux terminal app; it needs no account and no card.

**Step 1 - install Termux.** Open this link in your phone browser and install the
APK: <https://f-droid.org/packages/com.termux/> (use F-Droid, not the Play Store
build, which is out of date).

**Step 2 - install what the bot needs.** Open Termux and paste these lines one at
a time (long-press -> Paste, then Enter after each):

```bash
pkg update -y && pkg upgrade -y
pkg install -y python tesseract nano unzip termux-api python-numpy python-pillow python-lxml
```

`python-numpy`, `python-pillow` and `python-lxml` are prebuilt for the phone;
install them this way so pip does not try to compile anything.

**Step 3 - put the project on the phone.** Copy `manhwa-ar-bot.zip` into your
phone's Download folder, then in Termux:

```bash
termux-setup-storage          # tap "Allow" in the popup
cd ~
unzip ~/storage/downloads/manhwa-ar-bot.zip
cd manhwa-ar-bot
pip install -r requirements.txt
```

**Step 4 - check the machine is ready.**

```bash
python -m mab.doctor
```

It prints one line per requirement and finishes with `READY`. If it says the
English data is missing, run:

```bash
mkdir -p $PREFIX/share/tessdata
curl -L -o $PREFIX/share/tessdata/eng.traineddata \
  https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata
```

**Step 5 - put your two keys in the settings file.**

```bash
cp .env.example .env
nano .env
```

Change these lines (no quotes around the values):

```
TELEGRAM_BOT_TOKEN=123456:ABC-your-token
TRANSLATE_PROVIDER=gemini
GEMINI_API_KEY=AIza...your-key
DEFAULT_SERIES_URL=https://www.mgeko.cc/manga/rust/
```

Save with `Ctrl+O`, `Enter`, then exit with `Ctrl+X`.

**Step 6 - start the bot.**

```bash
python -m mab.bot
```

Open Telegram, find your bot, press Start, send `52`. The bot edits its own status
message while it works, then sends the PDF.

**Step 7 - keep it alive.** Android kills background apps. Do these once:

1. Android Settings -> Apps -> Termux -> Battery -> **Unrestricted**
   (on Xiaomi/Samsung/Oppo also turn off "battery optimization" and allow
   "autostart").
2. Run `termux-wake-lock` inside Termux (needs the Termux:API app from F-Droid).
3. Keep Termux in the background; do not swipe it away.

**Step 8 - start it again after it dies.** One command:

```bash
cd ~/manhwa-ar-bot && ./start-bot.sh
```

If that says "permission denied", run `bash start-bot.sh`. The script takes the
wake lock and starts the bot.

---

## 3. Or run it on a free host (the fallback route)

The bot polls Telegram, so it needs no public URL, webhook or domain. Free hosts
still have two things worth knowing before choosing one.

**Verified against each provider's own documentation on 7 December 2026:**

| Host | Card needed at signup? | Does the free tier stop the bot when idle? |
|---|---|---|
| **Termux on your phone** | No card, no account (F-Droid APK). | No host-side sleep. Android may kill the app; restart with one command. |
| **Render, free web service** | **No card needed.** Their FAQ describes free instances running without a payment method. | **Yes.** "Free web service instances spin down if they receive no incoming traffic for 15 consecutive minutes. These services take about a minute to spin back up." A polling bot makes no incoming traffic, so it stays asleep until something pings it. |
| **Koyeb** | **Card required** - their pricing FAQ has a section "Why does Koyeb require a credit card?", plus a $29 pre-authorisation hold. | - |
| **Fly.io** | **Card required** - "All organizations ... require a credit card on file." | - |
| **Hugging Face Spaces** | No card, but Docker and Gradio Spaces now need a paid plan (PRO); only static Spaces are free. | - |
| **Oracle Cloud Always Free** | **Card or debit card required at signup** (their FAQ: "Why do I need to provide credit or debit card information when I sign up..."). | Always-on, but not card-free. |

So the only card-free hosting that verifiably runs a bot is Render, and it sleeps.
To keep it awake without paying, add a free uptime pinger (cron-job.org, also no
card) that requests your Render URL every 10 minutes.

**Render, from a phone browser:**

1. Create a free GitHub account, make a repository, upload the project files
   (GitHub's site has "Add file -> Upload files").
2. <https://dashboard.render.com> -> **New -> Web Service** -> connect that repo.
   Language **Docker** (the included `Dockerfile` already installs tesseract).
   Plan **Free**.
3. Add the environment variables from `.env.example` under **Environment**
   (at minimum `TELEGRAM_BOT_TOKEN`, `TRANSLATE_PROVIDER`, `GEMINI_API_KEY`).
4. Deploy, copy the service URL, then create a free monitor on cron-job.org that
   requests that URL every 10 minutes so the instance does not fall asleep.
5. Send `52` to your bot.

**Keeping it awake (already set up).** A free Render service sleeps after 15
minutes without incoming traffic, and this bot makes no incoming traffic of its own.
The repo contains `.github/workflows/keep-alive.yml`, which requests the service URL
every 10 minutes from GitHub's own runners (free on a public repository), so the
instance stays awake. It also writes a timestamp into `.keepalive` once a day, because
GitHub switches scheduled workflows off after 60 days without repository activity.
If the ping ever stops, the worst case is a slow reply: the next request wakes the
service and Telegram holds the messages until the bot asks for them.

**Moving to a paid small instance later.** The bot only needs Python, tesseract and
outbound internet, so any always-on box works: Render's smallest paid instance
(check the current price on render.com/pricing - it is the plan that does not spin
down), a small VPS, or a Raspberry Pi at home. Nothing in the code changes: same
`Dockerfile`, same environment variables.

---

## 4. Local test command (no Telegram needed)

```bash
# whole chapter from a link
python -m mab.cli --url "https://www.mgeko.cc/reader/en/rust-chapter-21-eng-li/" --out out.pdf --verify

# only the first 3 pages, keeping every processed page for inspection
python -m mab.cli --url "https://www.mgeko.cc/reader/en/rust-chapter-21-eng-li/" --out out.pdf --pages 1-3 --debug-dir ./debug

# images you already have on the phone or disk
python -m mab.cli --images ~/storage/downloads/chapter --out out.pdf --verify

# a list of image URLs, one per line
python -m mab.cli --image-urls urls.txt --out out.pdf --verify
```

`--verify` OCRs the finished pages again and prints any English it can still read.
`--debug-dir` saves each translated page plus the text blocks found on it.

Docker:

```bash
docker build -t manhwa-ar .
docker run --rm --env-file .env -v "$PWD/data:/data" manhwa-ar
```

---

## 5. Settings you may want to change (`.env`)

| Variable | Meaning |
|---|---|
| `TRANSLATE_PROVIDER` | `gemini` (best quality, free key), `pollinations` (no key), `openai` (any OpenAI-compatible API), `google_free` (no key), `none` (layout test) |
| `ARABIC_STYLE` | `msa` (default) writes Modern Standard Arabic, فصحى. `egyptian` writes Egyptian dialect, عامية مصرية. Only the LLM providers use the prompt; `google_free` always returns MSA. |
| `GEMINI_MODEL` | default `gemini-2.5-flash`; if you get a 404, copy a model name from aistudio.google.com |
| `DEFAULT_SERIES_URL` | used when you send only a number, e.g. `52` |
| `MAX_PAGES` | cap on pages per chapter (default 60) |
| `MIN_OCR_CONF` | how sure tesseract must be before a word counts as lettering (default 40; lower finds more but may paint over artwork) |
| `PAGE_TARGET_RATIO` | height / width of each PDF page (default 1.45, about A4) |
| `FONT_PATH` | Arabic font; `assets/fonts/` has Noto Naskh Arabic (bold, regular) and Noto Sans Arabic |
| `HTTP_PROXY_URL` | outbound proxy for a host the source site blocks |
| `ALLOWED_CHAT_IDS` | optional comma-separated Telegram chat ids; empty means anyone who finds the bot |

---

## 6. What it can and cannot do

**Can:** any site whose reader page puts the chapter pages in plain `<img>` tags -
the common case (Madara/WordPress readers and most scanlation sites) - including
lazy-loaded images (`data-src`, `srcset`) and images inside `<noscript>`. Logos,
icons and wide ad banners are dropped by size and shape, and the same page image
appearing twice is dropped once.

**Cannot:** sites that build the reader with JavaScript after the page loads (their
HTML has no image URLs), sites that put pages behind a login, sites whose Cloudflare
wall blocks the host's IP address, and sites that serve each page as several image
tiles. For all of those, send the images to the bot - that path always works.

Covering paints the inside of each detected bubble, so English inside a bubble is
gone. English it never detected survives: very stylised sound effects, coloured
lettering and text baked into artwork. `--verify` reports exactly what is left.

Credit banners, site headers and anything containing a link are **skipped on
purpose** and left exactly as they are, in English. Translating them produced
garbage (a URL turned into empty boxes), and they are not part of the story. The
rule is: a block carrying a URL or a credit phrase (`read at`, `support us`,
`discord`, `patreon`, `scanlation`, `translator:`, `chapters 3 to 10`) is skipped,
and because OCR often splits one banner into several lines, once a block inside the
top or bottom 8% of a page looks like a credit the whole band is left alone.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `TELEGRAM_BOT_TOKEN is not set` | `.env` is missing or in the wrong folder; run the bot from the project folder |
| `Gemini rejected the API key` | the key is wrong or deleted; make a new one at aistudio.google.com/apikey |
| `model ... not found` | set `GEMINI_MODEL` to a model your key can use |
| `refused the request (HTTP 403)` | the site is blocking the server's IP; send the page images to the bot instead |
| `could not find page images on that link` | send the reader page (where the chapter is displayed), not the series page |
| bot answers nothing | Termux is being killed: battery settings, `termux-wake-lock`, and check `python -m mab.bot` is still running |
| Arabic shows as empty boxes | the font lacks a glyph; the code drops characters the bundled font cannot draw, so replace the font in `assets/fonts/` |

---

## 8. Files

```
mab/config.py      settings from .env
mab/fetch.py       generic chapter fetcher (any site) + input parsing
mab/sites.py       site-specific hints, used only when the generic path finds nothing
mab/pages.py       download page images, drop ads/logos/duplicates
mab/ocr.py         tesseract word boxes -> dialogue blocks
mab/bubble.py      flood the bubble interior and paint it
mab/render.py      wrap and draw Arabic, right to left, sized to fit
mab/translate.py   Gemini / OpenAI-compatible / pollinations / google_free + cache
mab/pdf.py         cut long strips into pages, write the PDF
mab/pipeline.py    the whole run, plus the leftover-English check
mab/cli.py         local test command
mab/bot.py         the Telegram bot
mab/doctor.py      readiness check
Dockerfile         python 3.11 + tesseract
start-bot.sh       restart helper for Termux
```

The fonts in `assets/fonts/` are Noto Naskh Arabic and Noto Sans Arabic, SIL Open
Font License.
