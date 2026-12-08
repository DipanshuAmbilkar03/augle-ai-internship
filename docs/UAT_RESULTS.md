# UAT results — Augle Vision

- **Plan:** [`docs/UAT_PLAN.md`](UAT_PLAN.md)
- **Round 0 (this document):** internal heuristic walkthrough + automated browser verification
- **Date:** 2026-12-09
- **Build:** local `main` + usability changes (tour, result verdict, presets, feedback, help, mobile)
- **Environment:** Chromium via Playwright, 1440×1000 desktop and 390×844 mobile, CPU-only, offline planner

> Round 0 is a self-run acceptance pass, not moderated user research. It verifies that the flows and quality gates in the UAT plan are mechanically sound before real participants are invited. The participant tables are intentionally left as the template for the first moderated round.

---

## 1. What was verified

### Scripted flows

| Flow | Steps | Observed | Status |
|---|---|---|---|
| First load | Open `/`, wait for health | Status `ready · cpu`, tour visible, `0 of 4 complete` | Pass |
| Tour — sample | Click tour card 01 | Sample loads, boxes render, verdict `Possible match`, `Top score 0.142 · 6 boxes at 0.10`, progress `1 of 4` | Pass |
| Tour — compare | Click tour card 02 | Second sample loads, progress `2 of 4`, session `2 images · 0 questions` | Pass |
| Box toggle | Press `B`, then `B` again | Button reads `Show boxes`/`Hide boxes`, `aria-pressed` flips, badge shows `24 boxes · hidden` then `24 boxes` | Pass |
| Confidence preset | Click `Strict 0.20` | Slider becomes `0.20`, preset `aria-pressed="true"`, detection re-runs | Pass |
| Result verdict | Read summary after detection | Plain-language verdict plus hint; colour-coded teal/amber/coral legend | Pass |
| Pipeline strip | Load page, read detector header | 4 steps: image in → resize → scan 32×32 (1,024 boxes) → filter; help opens to the full flow | Pass |
| Result trace | Run a sample at 0.10 | `1,024 cell scores → 208 above 0.10 → 6 boxes after duplicate removal` | Pass |
| Slider explainer | Change preset, open `What do these filters do?` | Filter readout updates (`≥ 0.20`, `> 50%`); help opens to the confidence/NMS section | Pass |
| Auditor scope | Load page, read auditor header | Note states the chat audits the dataset/run and the uploaded image goes only to the detector | Pass |
| Auditor | Click a suggested question | Answer arrives, 3 follow-up chips, `Copy answer` action, session `2 images · 1 question` | Pass |
| Evidence | Expand retrieved evidence / tool calls | Tables and lists render without layout breakage | Pass |
| Clear chat | Click `Clear chat` | Chat returns to intro, 4 suggestions restored, button hides again | Pass |
| Help | Press `?` | Dialog opens with 8 shortcuts, focus moves into dialog, `Esc` closes and restores focus | Pass |
| Feedback | Open from tour card, select 5 stars, submit | `201`, confirmation `1 response saved. Average: 5.0 / 5.`, progress `4 of 4` | Pass |
| Feedback summary | Open System tab | `5.0 / 5`, `1 response`, 5 filled stars | Pass |
| Mobile | 390×844, repeat load and tour | `scrollWidth − clientWidth = 0`, 4 tour cards stack, top bar stays usable | Pass |
| Console | Whole scripted run | No page errors, no console errors | Pass |

### Automated checks

| Check | Command | Result |
|---|---|---|
| Python tests | `.venv/bin/python -m pytest` | **36 passed** (includes feedback POST/summary/validation and new index markers) |
| Lint | `.venv/bin/ruff check app.py augle tests` | Clean |
| Format | `.venv/bin/ruff format --check app.py augle tests` | Clean |
| JS syntax | `node --check web/app.js` | Clean |

### Feedback API

```text
POST /api/feedback            → 201 {ok, count, average}
GET  /api/feedback/summary    → {count, ratings_count, average, ratings{1..5}}
Validation                    → 422 for rating 0/6 and comments over 1000 chars
Storage                       → append-only JSONL at artifacts/feedback.jsonl
```

Test data was written to a temporary path during verification, so the repository feedback file stays clean.

---

## 2. Acceptance criteria status

| Criterion | Target | Round 0 |
|---|---|---|
| Start a detection without help | ≤ 60 s | Mechanically verified; sample → result is one click |
| Interpret a score correctly | ≥ 80% of participants | Not yet measured; verdict card and help section added for this |
| Detection → auditor → evidence | ≤ 90 s | One click + one question; flow verified |
| Task success | ≥ 80% per task | Not yet measured |
| Mean SEQ | ≥ 5.5 | Not yet measured |
| SUS | ≥ 75 | Not yet measured |
| In-app rating | Median ≥ 4 | Instrumented; 1 response at 5.0 in test |
| No console errors | 0 | 0 |
| Mobile overflow | 0 px | 0 px |
| Keyboard path | All core actions | Upload, camera, auditor, boxes, next sample, help, Esc verified |
| Feedback persists | 201 + summary | Verified |

**Verdict for Round 0:** all mechanical quality gates pass. Task-success, SEQ and SUS require the moderated round below.

---

## 3. Fixes made during this round

| Finding | Severity | Fix |
|---|---|---|
| First-run users could not explain what happens to an uploaded image or why the confidence/NMS sliders exist | P1 | Added the always-visible 4-step pipeline, a per-result trace (`1,024 cell scores → … → boxes after duplicate removal`), plain-language slider labels, and help sections for the image flow and slider purpose |
| Users could think the auditor analyses the uploaded photo | P1 | Added a scope note in the auditor: the chat audits the dataset and training run; the image goes only to the detector |
| First-run users had no obvious path from landing page to a result | P1 | Added the 4-step tour with saved progress and clickable cards |
| A raw score did not tell a non-ML user whether to trust the result | P1 | Added verdict card (`Confident` / `Possible` / `Low-confidence` / `No arm`), top score, threshold and a plain-language hint |
| Markdown tables from the auditor rendered as plain pipes | P2 | Added a safe table renderer with horizontal scroll on narrow screens |
| Chat grew without a way to reset | P2 | Added `Clear chat`, `Copy answer`, follow-up chips and retry-on-error |
| Feedback was not captured anywhere | P1 | Added the local feedback dialog, JSONL API and System-tab summary |
| Mobile top bar was translucent over scrolling content | P2 | Increased mobile top-bar opacity |
| No documented usability script | P2 | Added `docs/UAT_PLAN.md` (this plan) |

No P0 issues were found. No open P1 issues remain in the verified flows.

---

## 4. Moderated round template

### Participants

| ID | Role | CV experience | Device | Date |
|---|---|---|---|---|
| P1 |  |  |  |  |
| P2 |  |  |  |  |
| P3 |  |  |  |  |
| P4 |  |  |  |  |
| P5 |  |  |  |  |

### Task results

| Task | Success | Mean time | Mean SEQ | Assists | Notes |
|---|---:|---:|---:|---:|---|
| T1 Start |  |  |  |  |  |
| T2 Interpret |  |  |  |  |  |
| T3 Thresholds |  |  |  |  |  |
| T4 Auditor |  |  |  |  |  |
| T5 Recover |  |  |  |  |  |
| T6 Feedback |  |  |  |  |  |

### Session scores

| ID | SUS | Rating | Reuse? | Trust? |
|---|---:|---:|---|---|
| P1 |  |  |  |  |
| P2 |  |  |  |  |
| P3 |  |  |  |  |
| P4 |  |  |  |  |
| P5 |  |  |  |  |
| **Mean** |  |  |  |  |

### Findings

| ID | Severity | Task | Finding | Evidence | Fix / decision |
|---|---|---|---|---|---|
| F1 |  |  |  |  |  |
| F2 |  |  |  |  |  |
| F3 |  |  |  |  |  |

### Verdict

- Acceptance criteria met: _pending moderated round_
- P0/P1 open: _pending_
- Top three changes for the next round:
  1. _pending_
  2. _pending_
  3. _pending_

---

## 5. How to reproduce Round 0

```bash
cd "augle ai/augle-ai-internship"
.venv/bin/python app.py                      # http://127.0.0.1:8010
.venv/bin/python -m pytest -q                # 36 tests
node --check web/app.js
```

Then walk the scripted flows in section 1, or re-run the Playwright script used during verification (kept outside the repo in `/tmp/verify_usability.py`). Reset first-run state with:

```js
localStorage.removeItem("augle.tour.v1");
```

For a clean feedback summary, point `AUGLE_FEEDBACK_PATH` at a temporary file before starting the app.
