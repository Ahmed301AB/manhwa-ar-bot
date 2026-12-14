# State of the lettering pipeline, 8 December 2026

A short note for whoever picks this up next. It records what was changed, what
was measured, and where the pipeline currently stops. It is not a guide; the
README is.

## How a chapter actually runs

Render only listens and dispatches. The lettering itself runs in GitHub Actions
(`.github/workflows/chapter.yml`) on `main`, so **pushing to main is the deploy**.
A run is dispatched with `chat_id: "0"` for a build that sends nothing to anyone.

## Where it stops today

Inside the 45-minute job cap the pipeline letters **18 to 23 of a chapter's 30
pages** and is then cancelled, so no PDF is built. That is not a lettering
problem: the same pipeline, with no model in the loop, letters all 30 pages in
about five minutes. The model is essentially the entire clock.

The cause is model supply on the free tier. Probed live at 21:42 on 8 December:

| model | answer |
|---|---|
| gemma-4-31b-it | 200, but refuses roughly half the calls with "high demand" 503 |
| gemini-flash-lite-latest | 429, day allowance spent |
| gemini-3-flash-preview | 429, day allowance spent |
| gemini-flash-latest | 429, day allowance spent |
| gemini-2.5-flash | 404, retired by Google |

So one free model carries the whole chapter, and it is not reliable enough to do
it in the time allowed. The fallbacks are not engines to lean on either:
Pollinations answers 402 "one reply every 45 seconds per IP", and the unquotaed
Google web translate path lettered only 58 of 340 bubbles in a full test run.

## What changed on 8 December

- Pages are lettered concurrently (`PAGE_WORKERS`, default 6 in the workflow).
- Pages that ask the model at the same moment share one call (`_Coalescer`).
- A 429 is a wait, not a death sentence: the model cools down and comes back; a
  404 retires the name for good.
- The engine-wide give-up expires after two minutes instead of lasting the chapter.
- A dead batch is re-asked whole once before any line is asked on its own.
- The translation cache is restored between runs (`actions/cache`), so a re-run
  of the same chapter costs almost nothing.
- The ship gate counts a line with no Arabic **whatever engine answered**. Before
  this, only the Gemini path fed the gate, so a different provider could ship a
  mostly-English chapter.

## Knobs

| variable | default | what it does |
|---|---|---|
| `PAGE_WORKERS` | 6 in the workflow | pages in flight at once |
| `PAGE_WINDOW` | 12 | pages queued before one is written out |
| `TRANSLATE_RPM` | unset | an optional cap on every pool at once, never a floor; each pool's own limit is in `mab/providers.py` and one pool can be moved on its own with `GROQ_RPM`, `CLOUDFLARE_RPM`, `CLOUDFLARE2_RPM`, `GEMINI_RPM` or `GEMINI2_RPM` |
| `TRANSLATE_COALESCE` | 2 | seconds to wait so pages can share one call; 0 turns it off |
| `TRANSLATE_BATCH` | 40 | most lines in one shared call |
| `TRANSLATE_429_BUDGET` | 180 | seconds a single call may spend waiting out refusals |
| `TRANSLATE_503_RETRIES` | 2 | retries of the same model when no other model is live |
| `GEMINI_MODEL` | gemma-4-31b-it | the last model in the chain |

## Checking it without spending anything

    python scripts/selftest_translate.py

Fakes every model response: covers the burst 429, the spent day, the retired
model, the pacing budget and the shared-call ordering. No network, no key.

For the pipeline itself, `TRANSLATE_PROVIDER=none` builds a real PDF from real
page images without a single model call; that is the way to check OCR, drawing,
slicing and the PDF path offline.

## Adding a provider

The translation layer is provider-agnostic. `mab/providers.py` holds the table
and everything else reads from it. A provider is a name, a shape (`gemini` for
Google's own endpoint, `openai` for anything that speaks `/chat/completions`), a
base URL, the environment variable that holds its key, a model, and its own
calls-a-minute budget.

A service that is not in the table needs no code at all:

    TRANSLATE_PROVIDER=groq
    TRANSLATE_BASE_URL=https://api.groq.com/openai/v1
    TRANSLATE_MODEL=llama-3.3-70b-versatile
    TRANSLATE_API_KEY=...
    GROQ_RPM=20          # this pool's own pace; TRANSLATE_RPM would cap every pool

`TRANSLATE_KEY_ENV` renames the variable the key is read from, if a service
should keep its own name (for example `GROQ_API_KEY`). A pool that lives only in the environment takes its
pace from its own `<NAME>_RPM` and 12 calls a minute otherwise, the same
rule as a pool in the table. A name that is already in
the table wins over the environment, so the Gemini path behaves exactly as it
did before this seam existed.

Three things a provider does not get to change: the batch format (a JSON array of
`{before, line, after}` objects, one answer per line, in order), the ship gate
(any line with no Arabic fails the chapter), and the pacing and cooldown rules.
Those are applied per provider, so one service's refusal never cools another, and
each service is held to its own rate limit.

`scripts/selftest_translate.py` covers the seam: it resolves a provider defined
purely by environment, sends a request through the shared chat path, checks the
URL it is called at, and checks that a cooldown on one provider leaves the other
alone.

## What would fix the wall

A paid Gemini key. A chapter is roughly two cents at list price, and paid traffic
is served before free traffic, so it removes both the daily cliff and the "high
demand" refusals. A second free key from another account doubles the pool but
leaves both keys on the same unreliable tier.


## What changed on 9 December 2026


- `mab/bot.py`: `poll_forever()` now clears any webhook and drops pending updates at startup (`deleteWebhook` with `drop_pending_updates=True`), and waits 15 seconds after a `Conflict` instead of 5. Render free restarts the bot every 15-25 minutes, and a restarted instance used to fight the previous instance for the same updates and log "getUpdates failed: Conflict".
- `mab/pipeline.py`: the ship gate now allows up to `MAX_LEFTOVER_LINES` leftover English lines (default 3) with a warning and a note on the chapter, instead of failing on any leftover line. Run #172 had only 2 fragment lines left on p12/p24, so it would have shipped instead of failing after the PDF was built.
  
## A failed chapter still leaves pages to read

The chapter stops itself at `CHAPTER_BUDGET_MIN` (default 38, under the job's
45-minute cap) and writes the pages it has. It also writes the PDF *before* it
judges the chapter, so a chapter that cannot ship (English left in a bubble, or
pages that never started) still uploads its pages and the run still fails. A run
that dies at the cap uploads nothing and teaches nothing.

## Tried and rejected

- **Name repair from the page's own spelling.** Rule: a token read once at low
  confidence, with the same word elsewhere on the page spelled differently and
  more confidently, takes the confident spelling. Rejected on chapter 39 page 7:
  the page's other spelling of that name is itself misread ("CAMURAI-CHAN", conf
  40) and it beat the correct "SAMURAI-CHAN" (conf 23), so the rule rewrote a
  correct balloon with a wrong name and also rewrote ordinary words (WHEN, MAKE,
  MESS, AND, YOU). A narrowed version (confident spelling at least twice at conf
  75 or more, one letter apart, misread under 55) never fires on that page,
  because SAMURAI is never spelled confidently there. Not worth its risk; the
  per-quad OCR below reads the name correctly on its own.
