---
title: Newton net telemetry
updated: 2026-12-01
---

## 2026-12-01

### Change: project docs moved to README / telemetry / todolist
- `summary.md` folded into README `Baseline` and `Current bottleneck`; `overview.md` into README `Why`, `Objectives`, `Measurements` and `Ideas`; the design spec in `decisions.md` into README `Design`. All three removed.
- The history of `decisions.md` and `summary.md` rebuilt below from git, one entry per change, dated by commit; then filled in from the rest of the commit history (overview, generator, dataset card, blog, Space, publishing).
- No code or results changed.

### Change: local data rebuilt
- `STAGE=data bash dataset/build.sh` at 6909e51. Resolves 2026-11-02 "local data is older than the published dataset". `train` 5,000: 80% answer, 10% missing input, 10% off topic. `test` 890 (110 of 1,000 dropped as duplicates of train text): 776 answer (87%), 69 missing input (8%), 45 off topic (5%); 0 texts shared with train.

### Finding: off-topic questions are thin in test
- Over half the off-topic test questions duplicate a train question word for word, so only 45 remain. Unsupported recall and false-positive rate would rest on 45 questions. The evaluation plan needs more off-topic templates or a separately built refusal set.

### Finding: the 2026-11-05 composer was scored on this same test set
- Its 845 questions are exactly the rebuilt test's 776 answer + 69 missing input (off topic excluded), so it used the current generator and dedup. Its result stands for the current data.

## 2026-11-05

### Finding: a learned equation composer reproduces the planner on the test set
- Reconstructed from untracked files only: `data/compose.pt` (word-level encoder, d_model 48, 2 layers, 78-word vocabulary, 55k params, with an `equation_head`) and `data/compose_eval.json`, both dated 2026-11-05. The code that trained and scored it is not in the repo, on any branch, or in the stash.
- This is the README `Ideas` "learned composition" extension (backlog item), tried ahead of the TinyLLM reader.
- **Result on test (845 questions: 776 answered, 69 missing input):** 103 dropped by the reader before the composer; step accuracy 963/963 (1.0, ~2.4 runnable equations per step); chain accuracy 1.0; answer accuracy 1.0, equal to the planner on every question; 69/69 expected refusals refused, 0 answered against the planner.
- **Caveat:** the test split shares templates with train (dataset card), so this tests new numbers, not new phrasing; with ~2.4 candidates per step the task is small. Decision and next step not recorded.

## 2026-11-02

### Decision: cut back to a minimal, demo-first prototype
- Every stage exists, does just enough for the demo and fits the others: regex extractor, keyword reader (`model/reader.py`, stand-in for the TinyLLM), assembler (reader's choices → known values), planner with 10 equations applied until the target is known, generator with 13 templates plus missing-input and off-topic refusals, Space with one general refusal and a per-stage trace.
- Deferred to later (target design in README `Design`): planner guards, conflict check, tolerances, shortest plans; listing readings and soft sign; stage-specific refusals; PyTorch dataset (`dataset/torch_data.py` removed).
- Not measured. (migrated from decisions.md @ 6909e51)

### Decision: regex extractor over a unit table
- Supersedes 2026-10-30 "fixed quantulum3 + pint extractor". A number without a known unit is now ignored (refused later for a missing input) instead of refused by the extractor; number words, ranges and refusing unusable values ("150 hp") move to later.
- Why: quantulum3 + pint needed several fixes for driving questions; a regex is simpler while the units are few. Also cuts the Space's cold start (quantulum3 and pint took about a minute to import). (migrated from decisions.md @ 6909e51)

### Decision: drop the checker stage
- Supersedes 2026-11-01 "checker rules". No English check; the 160-character limit is set on the Gradio text box (`max_length`), not checked by the pipeline, so it doesn't apply to API calls. Empty input is refused by the reader. Pipeline is now five stages.
- Reason not recorded beyond the commit message. (migrated from decisions.md @ bf38664)

### Change: generator and dataset cut back with the prototype
- `dataset/generate.py` now fills 13 answerable templates from a random, consistent scenario, in units the regex extractor reads; answers are the planner on the values as written plus what the question implies. Mix about 80% answered, 10% missing input, 10% off topic (was ~60% answered with 10 refusal kinds).
- quantulum3 and pint removed from the dependencies; `dataset/torch_data.py` deleted. (6909e51)

### Finding: local data is older than the published dataset
- `data/train.jsonl` (5,000) and `data/test.jsonl` (1,000) were written 2026-11-01, before the 2026-11-02 generator and before `build.sh` dropped test questions whose text is also in train. Regenerate with `dataset/build.sh` before using them for evaluation.

### Change: published dataset, model card and Space
- `prteek/newton-net-questions`: columns `text`, `answer` (SI, signed), `unit` (names the target), and `case` (why answered or refused, for evaluation only). `train` 5,000 (seed 0), `test` 1,000 (seed 1) less any text also in train, built by `dataset/build.sh`. (44bf92a, 64db976, 6909e51)
- Limitation stated on the card: test shares templates with train, so it tests new numbers and units, not new phrasing. Relevant to the evaluation plan.
- Model card `model/README.md` (code only, no weights) and Space `prteek/newton-net`, linked to each other and the dataset (bf38664). Space intro gained "how it differs from a typical LLM": exact maths in the forward pass, a trace or a refusal with a reason, tiny because it only learns to read (6880ab8).

### Change: publishing and naming
- `publish.sh` first published the dataset, model and Space (1ddf105), then a blog target for the post's figures (8ec51d2), hosted in the public `prteek/assets/newton-net` bucket instead of the dataset repo (2388227). Replaced by the hf-publish extension: `publish.toml` with targets `dataset`, `model`, `space`, `blog` (64db976).
- `model/reading.py` renamed `model/assembler.py`, after the pipeline stage it implements (7d971fc).

## 2026-11-01

### Change: Gradio Space app
- `space/app.py`: demo banner, architecture diagram, question box (160 chars), examples covering every outcome, answer and an open trace. Reader is keyword rules until the TinyLLM is trained; road-surface |a| uses the generator's values (dry 7.5, wet 5.0, icy 2.0 m/s²). (b2f8ad0; migrated from decisions.md @ d3a7966)

### Decision: checker rules, number format, trace and refusals
- Checker refuses empty input, any non-ASCII letter, and more than one "?".
- Numbers: thousands separators from 100 up, else 3 significant figures; negative a or F labelled "(braking)".
- Trace in pipeline order: marked text, values read, reader choices with probabilities, assembled values, assumptions the plan used, planned steps, refusing stage and reason.
- Planner refusals get a plain-language reason (missing input, conflict, impossible motion) instead of the fixed message. (migrated from decisions.md @ d3a7966)

### Finding: negation is read as if absent
- "not doing 70mph do not want to stop how much acceleration I need in 10s ?" is answered a = −3.13 m/s² instead of refused. The generator has no negated cues, so the trained reader will fail the same way, and the confidence threshold won't catch it.
- Accepted for this proof of concept; the trace shows the wrong assumption. General point: the planner is exact only for what the reader reads. (migrated from decisions.md @ d3a7966)

## 2026-10-30

### Decision: three motion types
- Questions cover braking, accelerating and constant speed, not just braking; acceleration is signed (negative when braking). Scenarios add acceleration 1–5 m/s² and journeys up to 2 h. (b55e6ac, 1d557ab; migrated from decisions.md @ c3fbf96)

### Decision: continuous acceleration magnitude
- Supersedes 2026-10-29 "deceleration as discrete buckets". Refined the same day to one learned road-surface |a| (bbdfdb8). (migrated from decisions.md @ c3fbf96)

### Decision: answer loss on log|answer|
- Answers span 1 m/s² to 86 km once constant-speed journeys are in; a raw-SI loss would be dominated by long journeys. The log makes errors relative (0.1 ≈ 10%). Sign is compared separately. (migrated from decisions.md @ c3fbf96, b9710c4)

### Decision: proof of concept, no baseline comparison
- The equations are simple enough that any LLM or large network could learn them, so beating one here proves little. Benchmarking waits for complex scenarios and should weigh simplicity and robustness, not just accuracy. (migrated from decisions.md @ f0bee1f)

### Decision: user requirements and output units
- One question ≤160 chars; answer in display units (s/hours above 3,600 s, m/km above 2,000 m, km/h, m/s², N); a generic refusal listing common failure modes; a trace with SI answer, route, assumptions and confidence; architecture diagram at the top of the app.
- Mass: first per vehicle type (car 2,000 kg, van 5,000 kg), then a fixed 2,000 kg unless stated (6e8c958). (migrated from decisions.md @ 95c0340, c4dec56, 568ee07, 748f2ef, 6e8c958)

### Decision: deployment TBD
- Supersedes 2026-10-29 "HF endpoint intel-spr x2". Either inside the app or an endpoint, depending on model size. (migrated from decisions.md @ 748f2ef)

### Decision: reaction time out of scope
- No reaction phase: braking starts immediately and time is one variable t; questions mentioning reaction time are not generated. Supersedes 2026-10-29 scenario range "reaction time 0.5–2.5 s"; removed from overview, README and blog the same day. The mass range 900–2,200 kg was dropped from the scenarios too, for the fixed 2,000 kg default. (26dcaa8, aebaaf0, 5fa698e; migrated from decisions.md @ b7fb1af)

### Change: equation-of-motion planner
- `model/planner.py`: every equation solved for each unknown (three extra so any three of u, v, a, t, s give the other two), breadth-first shortest plan in a fixed rule order, guards, |x| < 0.001 as zero, 5% stopping tolerance, conflict check on extra inputs (>5% gap refused). (migrated from decisions.md @ b7fb1af)

### Decision: routes name the quantity, not a formula
- Supersedes 2026-10-29 "five routes". Targets are speed, time, distance, acceleration, force or refuse; the planner chooses the formulas. System split into a pipeline (checker → reader + router → assembler → unit converter → planner → output) where only the reader + router is learned and any stage can refuse with a reason. (migrated from decisions.md @ a529e7b)

### Decision: fixed extractor and answer-only training
- Supersedes 2026-10-29 "model extracts value + unit" and "start with full supervision". A fixed extractor (quantulum3 + pint) reads values and units; the unit's dimension fixes each value's quantity except the speed order.
- Training data is only (question, answer, unit). Target from the answer's unit by cross-entropy; order, sign and implied values by matching the answer through the planner over every *reading* (≤48 per question, 8.7 on average).
- Why: labels are the expensive, error-prone part of data and don't survive paraphrasing; the extractor keeps the search small; wrong readings usually fail outright, so the planner is a strong teacher. (migrated from decisions.md @ b9710c4, 0fe4d5c)

### Finding: the answer often can't tell readings apart
- With the sign enumerated, more than one reading matches in 39% of generated questions, mostly time symmetry (braking 124 km/h → 0 covers the same distance and time as 0 → 124 km/h). Signed answers (acceleration, force) do separate them. (migrated from decisions.md @ b9710c4)

### Decision: soft sign with enumerated warm-up
- The sign head's expected sign 2p − 1 multiplies a, F and |a| in training, so it gets gradient through the physics; hard ±1 at inference. Halves readings to ≤24 per question (5.7 on average).
- A wrong sign can't be fixed by gradient (1/a blows up through 0, guards refuse), so train with the sign enumerated first and switch to soft once the sign head is ≥0.9 confident on 90% of questions. (migrated from decisions.md @ 0fe4d5c, bbdfdb8)

### Decision: mask values with dimension markers
- The encoder sees "A <mass> car goes from <speed1> to <speed2> in <time>", never numbers or units: no double reading, language not numerals, a small closed vocabulary, fixed positions for the order head, values stay exact. Cost: a value's size can't be a clue. (migrated from decisions.md @ 41370b3)

### Decision: TinyLLM, training and inference spec
- Encoder: d_model 48, 2 layers, 4 heads, learned positions, ≤64 tokens, dropout 0.1, [CLS] pooling (~0.25–0.5M params). Word-level tokeniser (~2k words); revisit BPE for real questions.
- Match = exp(−(Δlog)²/2σ²), σ = 0.05; loss = target CE + matching loss, weight 1 each; 5k–10k generated questions; planner looped in Python (~6 readings × 64 a batch).
- Inference: most likely reading, refuse below a confidence threshold set on held-out data, no fallback to a less likely reading.
- No uncertainty in v1: one value per quantity. Every question answered or refused. (migrated from decisions.md @ bbdfdb8)

### Decision: generator labels every case and takes answers from the planner
- The first generator (71ea1b7) had its own physics engine and labelled character spans for a slot tagger. Rewritten (3c864cf) to label each question with a `case`: answer, or the refusal it should get and from which stage (reader: off topic, ambiguous, multiple questions, no question; assembler: duplicate value; converter: unknown unit; planner: missing input, conflict, impossible motion). Answers now come from `model/planner.py`, so data and model can't disagree on the physics.
- After the move to answer-only training (b9710c4), spans and slot labels were dropped; `case` stays, for evaluation only.

### Idea: learned equation composition
- The network itself picks a 2–3 step chain of equations and their inputs, fully supervised from the generator's plans. Logged as an extension in the backlog, not the main line. (4a0a079)

### Change: blog post outlined
- Renamed to "Can a Small Language Model Do Physics Without a Tool Call?" with a section outline (de3c9c5); the baseline section replaced by "A proof of concept, not a benchmark" (ac2ea2d). Sections still TODO.

### Change: extractor, readings and data generator built
- `model/extract.py` (quantulum3 + pint with driving fixes, value markers), `model/reading.py` (readings + assembler, soft sign), `dataset/generate.py` and `dataset/torch_data.py`; every generated question checked against the real extractor, readings and planner. (71ea1b7, 3c864cf, 01b95f8, 41370b3; migrated from summary.md @ bbdfdb8)

## 2026-10-29

### Decision: initial scope and architecture
- Five routes (`resulting_distance`, `required_[acceleration|deceleration]`, `resulting_time`, `resulting_speed`, `unsupported`); without an abstain route the soft mixture makes up answers for off-topic questions.
- ≤160-character questions; decision support only, not a controller.
- Physics inside `TinyLLM.forward()` with gradients through it: what makes it not tool calling. TinyLLM d_model 48, 1–2 layers (~0.25–0.5M params).
- The model extracts value + unit; a deterministic normaliser converts to SI.
- Deceleration as discrete buckets (19 from 1–10 m/s²), for interpretability.
- No uncertainty propagation in v1; always answer or refuse. (migrated from decisions.md @ 0a8bebc)

### Decision: train jointly
- Not a classifier and a physics model glued together: joint training improves both and lets the parser learn friction from words like "wet road". Start with full supervision (route, slots, units, action, target). (migrated from decisions.md @ 0a8bebc, 838cb77)

### Decision: layered gates dropped
- Added then removed the same day: unsupported prob > 0.5, confidence and entropy thresholds, input validation, output sanity and consistency checks. Reason not recorded. (migrated from decisions.md @ 838cb77)

### Decision: deploy on an HF endpoint
- `intel-spr x2` (2 vCPU / 4 GB, $0.067/hr), 0–1 replicas, scale-to-zero, custom handler, no GPU. (migrated from decisions.md @ 0a8bebc)

### Decision: objective is exact answers with a trace, not calibrated uncertainty
- First overview (878f8d5): a TinyLLM router plus a fixed physics engine in one graph, an alternative to LLM tool calling inspired by Qwenputer, answering driving questions "with exact maths, calibrated uncertainty and a trace". Revised the same day (50624fd) to "3 equations of motion", "outputting both result and a trace": calibrated uncertainty dropped. Reason not recorded.
- Starting scenarios: speed 5–35 m/s, mass 900–2,200 kg, deceleration 1–9 m/s², reaction time 0.5–2.5 s, dry/wet/icy; 20–50 templates plus paraphrases.
- Success metrics set: route accuracy, answer MAE/RMSE, unsupported recall and false-positive rate on 800 test examples; learning curves 500–20k; CPU-only endpoint.

### Change: repo scaffolded
- uv + torch (769c1c8); jupyter, numpy, pandas, pyyaml added (08c6e29). Blog scaffold "Can neural nets compute?" in Quarto, rendered to Hugging Face markdown with a Lua filter for inline maths (0537c16, e913235). No data generator, model or training code yet. (migrated from summary.md @ be944cf)
