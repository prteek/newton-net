---
title: Newton net
updated: 2026-12-01
---

# Newton net

## Why

Tool-calling LLMs answer physics questions by handing numbers to an external calculator: the model never learns from whether the maths came out right, and the trace of what it read is opaque. Newton net (inspired by Qwenputer, which put a computer inside Qwen3.5) puts the physics *inside* the network. It answers short driving questions (≤160 characters) about braking, accelerating and constant-speed motion: a fixed extractor reads each value and unit; a tiny language model (~0.25–0.5M parameters) decides what is asked and how the values fit together (which speed is the start, braking or accelerating, what is implied); a fixed, differentiable planner chains the equations of motion to the answer. It returns the answer and a trace of each step, or refuses with a reason, and is trained only on questions and their answers, with gradients flowing through the physics. It is a proof of concept that the architecture works and can extend to harder scenarios, for decision support only, not control.

## Objectives

1. **Reader learns from answers alone.** The TinyLLM, trained only on (question, answer, unit), reads questions well enough that the planner gives the right answer. Done when route accuracy and answer error on the test set meet the targets set in the evaluation plan (TBD).
2. **Refuses what it can't answer.** Off-topic, ambiguous and under-specified questions are refused rather than answered. Done when unsupported recall and false-positive rate meet their targets (TBD).
3. **Runs cheaply on CPU.** Serves from the Space or a CPU-only HF endpoint (`intel-spr x2`, scale-to-zero). Done when the trained model answers in the demo with acceptable latency.

## Measurements

Not fixed yet: defining the evaluation plan is the top modelling item in `todolist.txt`. Planned, on an 800-example test set (`data/test.jsonl` from `dataset/build.sh`):

- **Route accuracy:** share of questions whose target (speed, time, distance, acceleration, force, refuse) is right.
- **Answer error:** MAE / RMSE, or relative error on log|answer| to match the training loss; share within 5%.
- **Unsupported recall and false-positive rate:** refusals among questions that should be refused, and among those that shouldn't.
- **Learning curves:** the above at 500, 1k, 2k, 5k, 10k and 20k training examples.
- **Protocol:** TBD, including hand-labelled readings and held-out templates or paraphrases. No baseline comparison in this version (see telemetry 2026-10-30 "proof of concept").

## Baseline

None measured. The 2026-11-02 prototype runs end to end with a keyword reader in place of the TinyLLM (telemetry 2026-11-02 "minimal, demo-first prototype"); it has not been scored.

The only measured result is for the learned-composition extension, not the main pipeline: a 55k-param equation composer matched the planner on every test question it scored (845 test questions, 103 of them dropped earlier by the keyword reader; all 69 expected refusals refused) (telemetry 2026-11-05; code not in the repo).

## Current bottleneck

**No trained reader and no evaluation plan.** Every stage exists only as a demo stand-in, and without a fixed test set and metrics no improvement can be measured. Evidence: `todolist.txt` Modelling items (evaluation plan, tokeniser, TinyLLM, training loop) all pending.

## Out of scope

- Reaction time: braking starts immediately.
- Uncertainty: one value per quantity, no intervals.
- Negation, sarcasm, hypotheticals: read as if absent (see Known limitations).
- Benchmarking against tool-calling LLMs or classifier + engine, until the scenarios are complex enough for it to mean something.
- Plausibility checks on answers; partial or conditional answers.
- Acting on the answer: a verified deterministic controller must decide and act.

## Design

Only the reader + router is learned; everything else is fixed code. Any stage can refuse, with a reason that travels to the output. Why each choice was made is in `telemetry.md`.

```
Question (≤160 chars, limited by the text box)
  │
  ▼
1. Extractor: model/extract.py (fixed)
  │   each number + unit → dimension and SI value; text with values replaced by markers:
  │   "A <mass> car goes from <speed1> to <speed2> in <time>"
  ├── number without a unit, unit of another dimension ─────────────────► Refusal
  ▼
2. Reader + router: TinyLLM (learned), reads the marked text
  ├─ target head:  speed | time | distance | acceleration | force | refuse ─► Refusal
  ├─ order head:   which speed is the start (u) and which the final (v)
  ├─ sign head:    braking (−) | accelerating (+); soft (2p − 1) in training
  └─ implied:      from rest → u = 0, stop → v = 0,
                   no a stated → none | 0 (cruising) | road surface → |a| (learned)
  ▼
3. Assembler: model/assembler.py (fixed)
  │   one value per dimension (up to two speeds); a and F → sign × |value|;
  │   implied values fill gaps (never the target); mass 2,000 kg unless stated
  ├── two values of one dimension, three speeds, invalid reading ─────────► Refusal
  ▼
4. Planner: model/planner.py (fixed, differentiable)
  ├─ conflict check: inputs contradict each other ─────────────────────────► Refusal
  └─ shortest chain of guarded rules: missing input, guard fails ─────────► Refusal
  ▼
5. Output (space/app.py): answer in display units, trace, assumptions
```

### Prototype now vs target

| Stage | Now (2026-11-02) | Target |
|---|---|---|
| 1. Extractor | regex over a unit table (mph, km/h, kph, m/s, m/s², g, s, min, hours, m, km, miles, kg, tonnes, N, kN); longest unit wins; a number without a known unit is ignored | number words, ranges ("0 to 60 mph", bare 0 takes the next unit), more units, refuse unusable values ("150 hp", "5 degree slope") |
| 2. Reader + router | keyword rules returning target, order, sign, u0, v0, a_source; road-surface \|a\| dry 7.5, wet 5.0, icy 2.0 m/s²; no probabilities | the TinyLLM below, with probabilities and a learned \|a\| |
| 3. Assembler | reader's choices → one value per quantity | every reading listed for training, soft sign |
| 4. Planner | 10 equations, applies whichever can run next (target-giving first) until the target is known; skips divide-by-zero and negative roots | full design below |
| 5. Output | answer or one general refusal; trace of each stage as far as it got | stage-specific refusals, assumptions, confidence |
| Data (`dataset/generate.py`) | 13 answerable templates plus missing-input and off-topic refusals; answers from the planner | more templates and refusal kinds (ambiguous, conflict, impossible motion), checks against the pipeline |

Interface: `model.reader.read(marked)` returns the target, speed order, sign, u0, v0 and a_source, or None to refuse. The trained TinyLLM replaces only this function's body.

### Reader + router (target)

- **Encoder:** transformer over the marked text: d_model 48, 2 layers, 4 heads, learned positions, ≤64 tokens, dropout 0.1, [CLS] pooling. Word-level tokeniser (~2k words plus markers, [CLS], [PAD], [UNK]); revisit BPE for real questions.
- **Heads:** target (incl. refuse on meaning: off topic, very ambiguous, more than one question, none asked); speed order; sign (cue words "brakes", "stop within" vs "accelerates", "pulls away"; when a or F is the target the physics gives the sign); implied values:

  | Not stated | Choice |
  |---|---|
  | Start speed, with "from rest", "stationary" | u = 0 |
  | Final speed, when stopping | v = 0 |
  | Acceleration, at constant speed | a = 0 |
  | Acceleration, braking on a road surface (or none given) | sign × learned \|a\| |
  | Anything else | nothing: the planner refuses with what's missing |

### Training (target)

- Data is only (question, answer, unit); unit → target (no unit → refuse). 5k–10k generated questions for first runs.
- **Target head:** cross-entropy. **Order and implied heads:** a *reading* is one full set of choices (≤24 per question, 5.7 on average); loss −log Σ P(reading) · match(reading), match = exp(−(log|ŷ| − log|y|)² / 2σ²), σ = 0.05, 0 on wrong sign or refusal (1 if refusal is the label).
- **Sign:** enumerated ±1 until ≥0.9 confident on 90% of questions, then soft 2p − 1 through the physics. **Road-surface |a|:** trained through the planner's arithmetic.
- Loss = target CE + matching loss, weight 1 each; planner looped in Python (~6 readings × 64 questions a batch, CPU).
- Refusals: reader refusals train only the target head; later refusals train the target on their unit and push readings towards ones the planner refuses.

### Inference (target)

- Most likely choice per head gives one reading, hard sign. Refuse as low confidence if the reading's probability is below a threshold set on held-out questions. No fallback to a less likely reading.

### Planner (target)

- **Rules:** v = u + a·t, √(u² + 2as), 2s/t − u; a = F/m, (v − u)/t, (v² − u²)/2s, 2(s − u·t)/t²; s = u·t + a·t²/2, (v² − u²)/2a, (u + v)/2 · t; t = (v − u)/a, 2s/(u + v), 2s/(u + √(u² + 2as)); F = m·a. Any three of u, v, a, t, s give the other two.
- **Search:** breadth-first shortest chain, fixed rule order. Values may be torch tensors, so gradients flow through a plan.
- **Conflict check:** everything the inputs determine is derived and recomputed; a gap >5% (or 0.05 SI near zero) is refused naming the value and rule.
- **Guards:** t, s, m > 0; no divide by zero; u² + 2as ≥ 0; a braking car doesn't run past its stop; results t > 0, s ≥ 0, v ≥ 0. |x| < 0.001 is zero; stopping within 5% of a stated distance or time counts as reaching it.
- **Missing inputs** named as inputs the user could add, e.g. "{a} or {s, u} or {t, u}".

### Output

- **Units:** time s (hours above 3,600 s); distance m (km above 2,000 m); speed km/h; acceleration m/s²; force N. Thousands separators from 100 up, else 3 significant figures; negative a or F labelled "(braking)".
- **Trace:** marked text, values read (as written, quantity, SI), reader choices and probabilities, assembled values, assumptions the plan used, each step with numbers, answer in SI; on refusal, the stage and reason.
- **Refusal:** extractor, reader and assembler give the fixed message ("I can only answer questions about physics of motion, please check: the query is on topic; units are given, e.g. mph, km/h; as much known information as possible is included") plus the stage and reason. Planner refusals give a plain reason: "Not enough information. Add the starting speed, or the acceleration and time."; "a is given as 2.5, but a = F/m gives 5.068"; "it stops after 4 s, before 6 s".
- **App:** demo banner while the reader is a placeholder, title and description, architecture diagram (`currentColor` for both themes), fixed assumptions, question box (`max_length` 160, browser only), examples for each motion type and target plus a missing input and an off-topic question, answer, open trace, code link. Run locally: `uv run --with gradio==6.30.0 python space/app.py`; `model/` is copied next to `app.py` when publishing. Slow cold start while torch imports.

### Known limitations

- **Negation and unseen wording are read as if absent.** "not doing 70mph do not want to stop how much acceleration I need in 10s ?" is answered a = −3.13 m/s² instead of refused. The generator has no negated cues and the confidence threshold won't catch it. Accepted for this proof of concept; the trace shows the wrong assumption. The planner is exact only for what the reader reads; fixing this needs training questions of that kind, which need no new labels.

## Ideas

- **Learned composition:** the network picks a short chain of equations itself: over 2–3 steps it soft-selects one equation and its inputs from what is known so far (e.g. a = (v − u)/t, then F = m·a). The generator knows the correct chain, so it can be fully supervised. See Neural Programmer (Neelakantan et al., 2016) and Neural Module Networks (Andreas et al., 2016).

## Files

- `README.md` — this file: objective, measurements, baseline, bottleneck and design.
- `telemetry.md` — dated log of decisions, experiments and changes, newest first.
- `todolist.txt` — Todo+ work queue and archive.
- `history.md` — long-form summary of the 2026-10-29 design chat (local only, git-ignored).
- `model/` — the pipeline: `extract.py`, `reader.py`, `assembler.py`, `planner.py`; its `README.md` is the HF model card.
- `dataset/` — `generate.py` (synthetic questions), `build.sh` (train/test split), `README.md` (HF dataset card).
- `space/` — Gradio demo: `app.py`, `architecture.svg`, `README.md`, `requirements.txt`.
- `blog/` — write-up (`index.qmd`); `blog/linkedin/` git-ignored.
- `data/` — generated and raw data (not committed).
- `publish.toml` — targets for `hf publish` (dataset, model, Space, blog figures).
