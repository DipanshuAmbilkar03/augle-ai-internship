# UAT plan — Augle Vision

A task-based usability test plan for the detector + auditor web app. It is written so a moderator can run the sessions without knowing the codebase, and so the results can be compared against explicit pass/fail thresholds.

- **Product:** Augle Vision — robotic-arm detector + RAG data auditor
- **Build under test:** FastAPI app at `http://127.0.0.1:8010` (`python app.py`)
- **Audience:** hiring managers, ML engineers, designers, students
- **Method:** moderated, task-based, think-aloud; remote or in person
- **Session length:** 30–40 minutes
- **Sample size:** 5–8 participants per round (enough to surface most usability defects)

---

## 1. Research questions

1. Can a first-time visitor start a detection in under a minute without instructions?
2. Do people understand that a detection score is confidence, not correctness — and that this baseline scores conservatively?
3. Can users complete the detection → auditor → evidence loop and explain what they saw?
4. Is the guided tour helpful without being intrusive?
5. Do the help dialog, keyboard shortcuts and mobile layout make the app feel finished?
6. Would participants recommend or reuse the app (in-app rating + SUS)?

## 2. Personas

| Persona | Context | Primary goal | Success looks like |
|---|---|---|---|
| **Hiring manager** | 10 minutes between meetings, evaluating the assignment | See what the model does and whether the claims are backed | Loads a sample, reads a verdict, asks one question, trusts the numbers |
| **ML engineer** | Skeptical, wants failure modes | Check thresholds, metrics, and whether the auditor computes or guesses | Opens System tab, changes presets, opens retrieved evidence |
| **Designer / non-ML visitor** | Curious, low patience for jargon | Try the demo and understand the result | Completes the tour, explains "possible match" in their own words |
| **Student** | Comparing portfolio projects | Learn the pipeline end to end | Uses help, finds the API docs and repo link |

## 3. Test environment

- Laptop with a current Chromium or Firefox build, 1440×900 or larger.
- Second run on a 390×844 mobile viewport (device emulation is fine).
- App started locally with `python app.py`; no API key configured (offline planner).
- Camera scenario is optional: use a webcam if available, otherwise skip and note it.
- Screen + audio recording with participant consent. Feedback file: `artifacts/feedback.jsonl` (or `AUGLE_FEEDBACK_PATH`).
- Moderator uses a stopwatch and the task sheet below. No coaching during tasks; neutral prompts only ("What are you thinking?", "Go on.").

## 4. Session outline

| Phase | Time | What happens |
|---|---:|---|
| Welcome + consent | 3 min | Explain purpose, recording, no wrong answers |
| Background | 3 min | Role, familiarity with computer vision |
| First impression | 2 min | Show the landing page for 10 seconds, then ask what the app does and where they would start |
| Tasks 1–6 | 18 min | Think-aloud task sheet, SEQ after each task |
| SUS | 4 min | 10-item System Usability Scale |
| Debrief | 5 min | Likes, frustrations, one change, would they reuse it |

## 5. Task sheet

Each task is read aloud verbatim. Record success, time, assists and the SEQ score (1 = very difficult, 7 = very easy).

### T1 — Start without help
> "Show me how you would detect a robotic arm in an image."

- Success: loads any sample or uploads an image and reaches a visible result.
- Watch for: does the hero CTA, dropzone or tour get used? Any dead ends?
- Target: ≤ 60 s, no assistance.

### T2 — Read the result and the pipeline
> "In your own words, what is this result telling you? Is the detector sure? And what did the app do with your image before it drew these boxes?"

- Success: mentions boxes/scores and that the top score is modest; does not claim the boxes are ground truth; names at least one preprocessing or filtering step (resize, 32×32 grid, confidence cutoff, duplicate removal).
- Watch for: whether the pipeline strip or result trace is noticed; whether the slider purpose is understood.
- Target: correct interpretation without opening Help.

### T3 — Compare thresholds
> "Make the detector show fewer, stricter boxes, then tell me what changed."

- Success: uses a preset or slider, notices the box count/verdict change.
- Target: ≤ 45 s.

### T4 — Ask the auditor
> "Ask the auditor one question about the dataset, then show me where the answer comes from."

- Success: sends a question, receives an answer, opens retrieved evidence or tool calls.
- Target: ≤ 90 s, no assistance.

### T5 — Recover from a weak result
> "This image only has low-confidence boxes. What would you do next?"

- Success: tries another sample, lowers/raises confidence deliberately, or opens "How to read this".
- Target: names at least one sensible recovery action.

### T6 — Leave feedback
> "Rate the experience and submit it."

- Success: opens feedback (tour card, System tab or footer), selects a star rating, submits, sees confirmation.
- Target: ≤ 30 s.

### Optional tasks

- **T7 — Mobile:** repeat T1 and T4 at 390 px width; check nothing overflows and buttons are tappable.
- **T8 — Camera:** open the camera, start live detect, capture a frame. Note permission friction.
- **T9 — Keyboard only:** press `U`, `B`, `N`, `A`, `?`, `Esc`; confirm focus is visible and dialogs trap focus.
- **T10 — Export:** download the annotated PNG and the JSON; confirm both open.

## 6. Metrics and acceptance criteria

### Per-task

| Metric | Definition | Pass threshold |
|---|---|---|
| Task success | Completed without moderator help | ≥ 80% per task; ≥ 90% for T1 and T6 |
| Time on task | Seconds from prompt to success | T1 ≤ 60 s, T3 ≤ 45 s, T4 ≤ 90 s |
| Assists | Hints or corrections | ≤ 1 per task on average |
| SEQ | Single Ease Question, 1–7 | Mean ≥ 5.5; no task mean < 4.5 |

### Per-session

| Metric | Definition | Pass threshold |
|---|---|---|
| SUS | Standard 10-item System Usability Scale, 0–100 | Mean ≥ 75 (≥ 80 is excellent) |
| In-app rating | 1–5 stars from the feedback dialog | Median ≥ 4; ≥ 70% at 4–5 |
| Recommendation | "Would you reuse or recommend this?" | ≥ 70% yes |
| Trust | "Do the auditor's numbers feel computed rather than guessed?" | ≥ 70% yes |

### Quality gates (checked by the moderator, not the participant)

- [ ] No horizontal scroll at 390 px.
- [ ] No console errors during T1–T6.
- [ ] Keyboard-only path works for upload, boxes toggle, next sample, auditor and dialogs.
- [ ] All dialogs close with `Esc` and return focus to the trigger.
- [ ] Feedback POST returns 201 and appears in `GET /api/feedback/summary`.
- [ ] Detection and auditor still work with the network blocked after page load (offline planner).

## 7. Severity scale for findings

| Severity | Definition | Action |
|---|---|---|
| **P0 — Blocker** | Task cannot be completed; data loss or crash | Fix before shipping |
| **P1 — Major** | Task completed only with help; misleading result | Fix in the current round |
| **P2 — Minor** | Friction, confusion, cosmetic issue | Fix if cheap, otherwise backlog |
| **P3 — Polish** | Suggestion or nice-to-have | Backlog |

A round passes when every P0/P1 is fixed or explicitly accepted, task success and SUS meet the thresholds, and no new P0/P1 is introduced.

## 8. Moderation notes

- Read tasks exactly as written. Do not demonstrate first.
- If a participant is stuck for 60 seconds, ask: "What would you expect to happen if you clicked that?" After another 60 seconds, mark the task as assisted and move on.
- Capture verbatim quotes for the report; anonymise participants as P1…Pn.
- Ask participants to think aloud, but do not defend the design.
- After the session, reset localStorage (`augle.tour.v1`) and clear the test feedback file if you need a clean first-run state.

## 9. Results template

Copy this table into `docs/UAT_RESULTS.md` for each round.

### Participants

| ID | Role | CV experience | Device | Date |
|---|---|---|---|---|
| P1 |  |  |  |  |
| P2 |  |  |  |  |
| P3 |  |  |  |  |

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
| **Mean** |  |  |  |  |

### Findings

| ID | Severity | Task | Finding | Evidence | Fix / decision |
|---|---|---|---|---|---|
| F1 |  |  |  |  |  |

### Verdict

- Acceptance criteria met: yes / no
- P0/P1 open: 0
- Top three changes for the next round:
  1.
  2.
  3.

## 10. SUS scoring reference

For odd items (1, 3, 5, 7, 9): score = response − 1.
For even items (2, 4, 6, 8, 10): score = 5 − response.
Sum the ten scores and multiply by 2.5. Scores above 80 are excellent, 68 is average, below 50 is a usability problem.

## 11. Limitations

- Five to eight participants is enough for directional usability findings, not statistical significance.
- The offline planner is the default; results may differ with a hosted LLM, so record the provider in each session.
- The detector is a small baseline. Low confidence scores are expected and are part of what the test measures (interpretation, not raw accuracy).
