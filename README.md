# E000072 — Length of the initial plan in a simulated tool loop: accuracy and input tokens of a local 7B model with plans of 0, 2, 5 and 15 lines

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000072 |
| Techniques | simulated shop-catalogue tool loop (price and stock tools), four task types with checkable answers, plan length cap as the only difference between arms (0, 2, 5, 15 lines), stepwise batched generation with tool results returned as user messages, input-token accounting over all loop steps, local LLM inference (vLLM, greedy), cluster bootstrap over four task types |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered with a validity gate that passed (noplan 36.7%) so a gain was measurable; the same tasks in all four arms; plan length was the only change; Large and clear gain from any plan on a 7B model (+16.7 to +23.3 pp) at about the same input tokens for plan5 (+4%); Measured the input tokens over the whole loop and the output tokens separately / − 60 tasks and four clusters: wide intervals (C3 interval -16.7 to +33.3), so the dose-response between 2, 5 and 15 lines is not resolved; Simulated catalogue with two lookup tools and short loops; no tool-definition length, no dependent chains, no real coding loop; One 4-bit 7B model; a single wording of the plan instruction; the plan stays in the history and raises the input tokens of every later step |
| Potential benefits | Practical: for a small local model in a short tool loop, asking for a short plan before the first tool call raised the share of correct final answers by 17 to 23 points at similar input tokens (plan5); a plan of two lines was already enough in this test; do not expect token savings from the plan itself |
| Processing time | 00:20:59 |
| Conclusion | H1 is not supported: of the three confirmatory claims only the accuracy claim was confirmed, because a plan raised accuracy instead of saving tokens. In a simulated shop-catalogue tool loop (60 tasks of four types, 240 loops) Qwen2.5-7B-Instruct-AWQ answered 36.7% of the tasks correctly when it went straight to the tool calls (noplan, 619 input tokens per task), 58.3% with a plan of at most 2 lines (800 tokens), 53.3% with at most 5 lines (643 tokens) and 60.0% with at most 15 lines (765 tokens). C1 (plan5 cuts input tokens by at least 10%) was not confirmed: plan5 used 4% more (-11.7 pp reduction, interval [-27.8, +2.7]); C2 (plan5 not worse than noplan by 3 pp) was confirmed with room to spare (+16.7 pp, interval [+6.7, +26.7]); C3 (plan15 adds less than 5 pp over plan5) was not confirmed (+6.7 pp, interval [-16.7, +33.3], too wide to decide). The plan arms made fewer steps (3.4 to 3.6 against 4.2 for noplan except plan2 at 4.4) but wrote more tokens (output 88 to 145 against 36), and the gain was uneven across types (diff 0% to 27% and 73%, total 13% to 40%, instock 60% to 73% and 47%). Limits: a simulated catalogue with two lookup tools and 2 to 4 calls per task, four task types (four clusters), one 4-bit 7B model, 15 tasks per type; the accuracy gain is large but the intervals are wide and the dose-response is not monotone, so the best plan length is not identified. |
| Concluded on | 2026-12-29 |
| Fields that may benefit | agent tool use, context engineering, LLM evaluation |
| Relevance at conclusion | 2.15N 2 · E 1.5 · R 3 · T 1.25 · A 3 · C 2.5 |
| Relevance at last commit | 2.15N 2 · E 1.5 · R 3 · T 1.25 · A 3 · C 2.5 |
| DOI (Zenodo) | [10.5281/zenodo.25754112](https://doi.org/10.5281/zenodo.25754112) (all versions); v1.0.0: [10.5281/zenodo.25754113](https://doi.org/10.5281/zenodo.25754113) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000072](https://huggingface.co/datasets/Vigomba/experimentsAI-E000072) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-29 · ERS at conclusion: 2.15 · ERS at last commit: 2.15 · Total processing time: 00:20:59 (sum of all run durations in `logs/runs.jsonl`, smoke test included) · Queue of 2026-12-24 · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000072` before the first final model run. `derived_from`: E000022 (tool-output handling in coding-agent loops, same local setup).

## 1. Intention and hypothesis

Planning before acting is common in agent loops. A recent study finds that planning the whole horizon matches step-by-step accuracy with 2 to 3 times fewer input tokens, but it does not vary how long the plan is. This experiment asks, on a local 7B model, how plan length changes accuracy and input tokens in a loop of tool calls with checkable answers.

- **Environment (`src/rules.py`):** a simulated shop catalogue with 12 items; tools `price(item)` and `stock(item)`; the model writes one line `TOOL: price(apple)` per message, the result returns as the next user message `RESULT: ...`, and the model ends with `ANSWER: ...`; at most 10 steps; a loop that ends without an ANSWER counts as wrong.
- **Tasks (four types, 15 each, 60 per arm, the same tasks in all arms):** `total` (total cost of three items with quantities; 3 price calls), `cheapest` (cheapest of four named items; 4 price calls), `instock` (how many of four items have stock above zero; 4 stock calls), `diff` (price difference of two items times a quantity; 2 price calls). Answers are checked by number or item name.
- **Arms (system message only):** `noplan` (go straight to the first tool call), `plan2`, `plan5`, `plan15` (a plan of at most 2, 5 or 15 numbered lines before the first tool call; the plan stays in the history).
- **Model:** Qwen2.5-7B-Instruct-AWQ in vLLM, greedy, at most 300 new tokens per message; all loops advance one step at a time in one batch.
- **Input tokens:** the sum over the steps of the tokens of all messages sent to the model (system, user, assistant and result messages); output tokens are reported separately.
- **Validity gate:** `noplan` accuracy between 20% and 90%.
- **Confirmatory (family of 3, Holm):** C1 mean input-token reduction `plan5` against `noplan` at least 10% (lower end of the 95% bootstrap interval over the 60 tasks); C2 accuracy `plan5` - `noplan` > -3.0 pp (non-inferiority, one-sided cluster bootstrap over the four task types, 10 000 resamples); C3 accuracy `plan15` - `plan5` < +5.0 pp (long plans add little). **H1** = gate passed and C1, C2 and C3 confirmed at Holm p < 0.05.
- **Exploratory (uncorrected):** every arm against `noplan` for accuracy and the input-token ratio; per-type accuracy; steps, tool calls and output tokens.
- **Adaptation of the queue entry:** the queue entry asks for tool tasks with checkable outcomes and a plan-length dose-response of 0, 2, 5 and 15 lines for the 7B; the tasks are a simulated catalogue, not a real coding loop, and the plan stays in the history for every later step, which raises the input tokens of plan arms by construction; whether the plan saves tokens through fewer or shorter steps is what C1 tests.
- **Expectation written before the run:** I expect the plan to add tokens rather than save them in a loop this short, so I put H1 at about 10%; the interesting part is the dose-response of accuracy.
- **Disclosure:** the analysis was tested on synthetic data; a real smoke test (2 tasks per type and arm) runs before the pre-registration and is not used for any decision except to check the gate's premise and that loops end (smoke, 8 tasks per arm: accuracy noplan 25%, plan2 50%, plan5 50%, plan15 62%; input tokens 593, 1007, 686, 629; the plan was not changed, the gate premise holds narrowly, and the plan arms did not save tokens at plan5); `HF_HUB_OFFLINE=1` is set in the run scripts.
- **Literature (two real searches, 2026-12-29):** [1], [2], [3]; no study that directly varies plan length for a small model was found.

## 2. Methodology

### 2.1 Data
No external data; catalogue values and tasks are generated by `src/rules.py` (fixed seed in `configs/protocol.yaml`).

### 2.2 Model
Qwen/Qwen2.5-7B-Instruct-AWQ (about 5.5 GB, Hugging Face, local `.models` cache), vLLM, greedy.

### 2.3 Reproduce
```bash
cd experiments/E000072-plan-length
uv sync --frozen && bash scripts/reproduce.sh      # needs the model in ../../.models (see E000022) and a C compiler for Triton, or tools/zigcc
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); vLLM as in `uv.lock`. Greedy decoding, not bit-deterministic across batches.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 240 tool loops (60 tasks x 4 arms); the final run took 9 min including loading the model.

### 3.1 Accuracy and tokens by arm, and the confirmatory contrasts

| Arm | Accuracy (%) | Input tokens per task | Output tokens per task | Steps | Tool calls |
|---|---|---|---|---|---|
| noplan | 36.7 | 619 | 36 | 4.2 | 3.2 |
| plan2 | 58.3 | 800 | 88 | 4.4 | 3.4 |
| plan5 | 53.3 | 643 | 91 | 3.6 | 2.6 |
| plan15 | 60.0 | 765 | 145 | 3.4 | 2.4 |

Validity gate: noplan accuracy 36.7% (required 20% to 90%): **passed**

Confirmatory (Holm over 3)

| Contrast | Estimate | 95% CI | p (Holm) | Confirmed? |
|---|---|---|---|---|
| C1 input-token reduction plan5 vs noplan (>= 10%) | -11.7 pp | [-27.8, +2.7] | 1 | no |
| C2 accuracy plan5 - noplan (> -3.0 pp) | +16.7 pp | [+6.7, +26.7] | 0 | yes |
| C3 accuracy plan15 - plan5 (< +5.0 pp) | +6.7 pp | [-16.7, +33.3] | 1 | no |

H1 (gate, C1, C2 and C3): **not supported**

Exploratory (uncorrected), accuracy difference (pp) and token ratio against noplan

| Arm | Accuracy - noplan (pp) | Input tokens / noplan |
|---|---|---|
| plan2 | +21.7 | 1.29 |
| plan5 | +16.7 | 1.04 |
| plan15 | +23.3 | 1.24 |

By task type, accuracy (%)

| Type | noplan | plan2 | plan5 | plan15 |
|---|---|---|---|---|
| total | 13 | 33 | 40 | 33 |
| cheapest | 73 | 87 | 73 | 87 |
| instock | 60 | 67 | 73 | 47 |
| diff | 0 | 47 | 27 | 73 |


**Reading by the pre-registered analysis:** the gate passed (noplan 36.7%); C1 is not confirmed (plan5 used 4% more input tokens), C2 is confirmed (+16.7 pp [+6.7, +26.7]) and C3 is not (+6.7 pp, interval [-16.7, +33.3]). **H1 is not supported** (my expectation was about 10%).

### 3.2 Exploratory comparisons (uncorrected)
- **Any plan helped:** accuracy 36.7% (none), 58.3% (2 lines), 53.3% (5), 60.0% (15); +21.7, +16.7 and +23.3 pp.
- **Tokens:** input 619, 800, 643, 765; output 36, 88, 91, 145 per task; steps 4.2, 4.4, 3.6, 3.4.
- **By type:** diff 0%, 47%, 27%, 73%; total 13%, 33%, 40%, 33%; instock 60%, 67%, 73%, 47%; cheapest 73%, 87%, 73%, 87%.

### 3.4 Threats to validity (design, written before the runs)
- **What the tasks vary.** Every task has its own random prices, stock and items; there is one loop per task and arm, decoding is greedy, so there is no seed variation and no model initialization, train, validation or test split, and no tuning seed (no tuning stage); the intervals come from a bootstrap over tasks (tokens) and over four task types (accuracy) and do not cover other tools, other models or real coding loops; the arms are paired by task, not independent draws.
- **Scope of the conclusion.** Two lookup tools, 2 to 4 calls per task, four task types, one 4-bit 7B model; the result does not cover long horizons, tool-definition length or dependent chains.
- **Short loops.** With 2 to 4 tool calls the plan cannot save much; the cited savings come from long tool definitions and long horizons.
- **Plan in the history.** The plan is repeated in every later step, so plan arms start with more input tokens; the comparison is about the net effect.
- **Four clusters.** Wide intervals; a 3 pp margin is hard to confirm with 60 tasks.
- **Pre-registration.** Plan committed and pushed before the first final model run; hash in `experiment.yaml`.

- **Results-time caveats.** (1) 15 tasks per type and four clusters: the intervals are wide and the dose-response between 2, 5 and 15 lines is not resolved. (2) The diff type went from 0% to 73% with the long plan, which may reflect how the model orders subtraction rather than planning in general. (3) The plan stays in the history; a plan written once and dropped might change the token result.

### 3.5 Findings registered
- **F-263 (mixed):** plan5 +16.7 pp [+6.7, +26.7] (C2 confirmed) with no token saving (C1 not confirmed); plan15 against plan5 undecided (C3 not confirmed); H1 not supported.
- **F-264 (exploratory):** non-monotone dose-response; plan arms made fewer steps but wrote more tokens; gain uneven by type.

## 4. Paper draft

**Abstract.** Planning before acting is common in agent loops, but the length of the plan is rarely varied. In a simulated shop-catalogue tool loop with two lookup tools (60 tasks of four types, four arms, 240 loops) we asked a local 4-bit 7B model (Qwen2.5-7B-Instruct) for no plan or a plan of at most 2, 5 or 15 lines. Accuracy was 36.7% without a plan and 58.3%, 53.3% and 60.0% with plans; input tokens per task were 619, 800, 643 and 765. A plan of 5 lines did not cut input tokens (+4%) but raised accuracy by 16.7 pp [+6.7, +26.7]; whether 15 lines add more than 5 could not be decided (+6.7 pp [-16.7, +33.3]).

**Discussion.** A short plan helped a small model more than it cost: the same input tokens (plan5) and a large accuracy gain. The saving of the literature (fewer tokens from full-horizon planning) did not appear in a loop of 2 to 4 calls with short tool definitions, because the plan itself is repeated in every later step. The length of the plan mattered less than having one, but the intervals do not rank 2, 5 and 15 lines.

**Conclusion.** H1 is not supported (C2 confirmed, C1 and C3 not): plan5 +16.7 pp [+6.7, +26.7] at +4% input tokens.



## 5. Relevance score

Both dates: 2026-12-29. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: no variation of plan length for a small model found in two searches, 2.0; E: pre-registered, gate passed, one of three claims confirmed, wide intervals, 1.5; R: pinned environment and one command, no clean-clone run, 3.0; A: a usable recommendation with caveats, 3.0; C: live topic, 2.5). Hand computation: 0.25*2.0 + 0.25*1.5 + 0.15*3.0 + 0.10*1.25 + 0.15*3.0 + 0.10*2.5 = 0.500 + 0.375 + 0.450 + 0.125 + 0.450 + 0.250 = 2.150. ERS = **2.15** (N 2.0, E 1.5, R 3.0, T 1.25, A 3.0, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-29 searches (snippet-level) found full-horizon against step-by-step planning with 2 to 3 times fewer input tokens (arXiv:2605.08477), Plan+ReAct helping Qwen2.5-7B at higher hop counts (arXiv:2602.21265) and work on executing declared plans (arXiv:2609.38108); none varies the length of the plan for a small model: 2.0. |
| E evidence | 1.5 | A pre-registered design with a passed validity gate and the same tasks in all arms; C2 is confirmed but C1 and C3 are not confirmed, with 60 tasks, four clusters and wide intervals, a simulated catalogue and one 4-bit model: 1.5. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, generated tasks and tools, plan pushed before the final run (commit 9cb18f5f); one-command script; greedy decoding stable but not bit-deterministic across batches; 00:20:59 of summed run time (smoke test included); no clean-clone run and no third-party reproduction: 3.0. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: a controlled test of one small model on a simulated tool loop; not yet tried in a real coding loop. |
| A applicability | 3.0 | Directly usable by builders of small local tool agents: a short plan before the first tool call raised accuracy by 17 to 23 points at similar input tokens in this test, with the caveat that the best length is not identified and the tasks are simple: 3.0. |
| C timeliness | 2.5 | Planning in tool-using agents and the token cost of agent loops are a live topic in 2026 (the references came from the two searches): 2.5. |

Search queries: "plan length effect agent tool use accuracy token cost short plan vs long plan ReAct planning steps small language models"; "plan-then-execute versus step-by-step agents input tokens reduction full-horizon planning tool calls benchmark accuracy".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-29: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000067 | 1.5 | 2.0 | 3.0 | 3 | 1.25 | 2.0 | 2.5 | 2.00 |
| E000068 | 1.5 | 2.0 | 3.0 | 3 | 1.25 | 3.0 | 3.0 | 2.20 |
| E000069 | 1.5 | 1.5 | 3.0 | 3 | 1.25 | 2.5 | 2.5 | 1.95 |
| E000070 | 2.0 | 2.0 | 3.0 | 3 | 1.25 | 2.5 | 2.5 | 2.20 |
| E000071 | 1.5 | 2.0 | 3.0 | 3 | 1.25 | 3.0 | 2.5 | 2.15 |
| **E000072 (this)** | 2.0 | 1.5 | 3.0 | 3 | 1.25 | 3.0 | 2.5 | 2.15 |

- WARN: R: sentence identical to E000067: "greedy decoding stable but not bit-deterministic across batches;..."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Do Agents Need to Plan Step-by-Step? Rethinking Planning Horizon in Data-Centric Tool Calling (arXiv:2605.08477).
2. ToolMATH: a diagnostic benchmark for long-horizon tool use (arXiv:2602.21265).
3. Do LLM Agents Execute the Plans They Declare? (arXiv:2609.38108).
4. E000022 (this repository).
