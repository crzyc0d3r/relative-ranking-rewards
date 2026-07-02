# relative-ranking-rewards

A minimal, fully offline simulation of why **relative ranking beats absolute
scoring** when an LLM judge is the reward signal for group-relative RL
(the idea behind general-purpose reward functions such as
[RULER in OpenPipe's ART framework](https://github.com/OpenPipe/ART)).

## The problem

Verifiable-reward RL (math checkers, code compilers, exact-match verifiers)
gives group-relative optimizers like GRPO a clean 0/1 signal — but most agent
workloads (RAG answers, support replies, summaries) have no gold string to
match. Hand-written reward functions for these tasks take days to build, are
brittle to pipeline changes, and are hard to debug.

The alternative is an LLM judge. But LLM judges are **poorly calibrated at
absolute scoring** ("is this a 0.7 or a 0.4?") while being **reliable at
comparison** ("which of these four answers best follows the system
prompt?"). And group-relative optimizers don't need absolute numbers anyway:
they normalize rewards within each group, so *only the ordering carries
training signal*. Judging a whole group relatively is therefore a perfect
fit — that is the core insight this repo isolates and measures.

## What the simulation does

- A toy RAG-style **policy** picks among four behaviors with latent quality:
  `faithful (0.95)`, `faithful_verbose (0.70)`,
  `partial_hallucination (0.45)`, `ignores_context (0.05)`.
- Each step samples a **group** of 6 responses for the same query, scores
  them with a judge, computes group-normalized advantages
  (`(r − mean) / std`), and applies a REINFORCE update — the same
  normalization used by group-relative policy optimization.
- Two simulated judges provide rewards:
  - **AbsoluteJudge** — true quality + heavy independent noise (a judge
    scoring each answer in isolation, miscalibrated);
  - **RelativeJudge** — ranks the group jointly with only light comparison
    noise and emits evenly spaced rank scores in `[0, 1]`.
- A third run mixes a **binary verifiable reward** (gold fact present?) with
  the judge score `r = 0.5·verify + 0.5·judge`, showing how deterministic
  checks and judge rankings can be layered.

Expected result: the relative-ranking judge drives `P(faithful)` toward ~1
quickly and stably; the noisy absolute judge learns slower and less
reliably; the mixed signal separates "contains the fact" (verifiable) from
"is actually a good answer" (judge).

## Code map

| File | Purpose |
|---|---|
| `rank_rewards.py` | Behaviors and true qualities, `AbsoluteJudge`, `RelativeJudge`, `SoftmaxPolicy` with group-normalized REINFORCE, `train()` loop |
| `train.py` | Experiment driver: both judges + mixed verifiable reward, 20 seeds, summary table, `learning_curves.png` |
| `requirements.txt` | numpy, matplotlib |

```mermaid
flowchart LR
    P[Softmax policy] -->|sample G=6 responses| G[Trajectory group]
    G --> JA[Absolute judge: noisy scores]
    G --> JR[Relative judge: joint ranking]
    G --> V[Verifiable check: fact present?]
    JA --> N[Group normalization: r - mean / std]
    JR --> N
    V -->|mix 0.5/0.5| N
    N -->|advantages| U[Policy update]
    U --> P
```

## Run it

```bash
pip install -r requirements.txt
python train.py
```

Console output shows final behavior distributions and `P(faithful)` under
each reward signal; `learning_curves.png` plots the three learning curves.

## Practical notes this mirrors

- 4–8 trajectories per group gives the judge enough to compare without
  overwhelming it.
- The judge never needs a hand-written rubric per criterion: the ordering
  implied by "follow the system prompt" is enough once rewards are
  group-normalized.
- Deterministic verifiers and judge rankings are complementary — combine
  them when a task is partially verifiable.

For a production-grade implementation of these ideas (real LLM judges,
trajectory objects, GRPO training), see the open-source
[OpenPipe/ART](https://github.com/OpenPipe/ART) project.
