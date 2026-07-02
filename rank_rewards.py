"""Core pieces for the relative-vs-absolute judge experiment.

We model a tiny RAG-style agent that, for every query, exhibits one of
four response behaviors. Each behavior has a latent true quality:

    faithful              0.95   grounded, concise, correct
    faithful_verbose      0.70   grounded and correct, buried in filler
    partial_hallucination 0.45   right fact plus invented details
    ignores_context       0.05   "I'm not sure" despite the answer being given

The policy is a softmax over these behaviors. Training uses
group-relative advantages: sample a group of G responses for the same
query, score them with a judge, normalize scores within the group, and
push the policy toward above-average behaviors (the same normalization
trick group-relative optimizers like GRPO rely on).

Two simulated judges provide the scores:

- AbsoluteJudge: scores each response in isolation. Real LLM judges are
  poorly calibrated at this, so we add heavy independent noise.
- RelativeJudge: sees the whole group and only has to ORDER it, a task
  judges do far more reliably. We add light noise before ranking (an
  occasional adjacent swap) and emit evenly spaced rank scores in [0, 1].

The point: with group normalization, only the ordering carries signal,
so a judge that ranks reliably beats a judge that scores noisily.
"""

import numpy as np

BEHAVIORS = [
    "faithful",
    "faithful_verbose",
    "partial_hallucination",
    "ignores_context",
]
TRUE_QUALITY = np.array([0.95, 0.70, 0.45, 0.05])

# Verifiable component: does the response contain the gold fact at all?
# (faithful yes, verbose yes, partial hallucination yes, ignores no)
VERIFIABLE = np.array([1.0, 1.0, 1.0, 0.0])


class AbsoluteJudge:
    """Scores each trajectory independently on a miscalibrated 0-1 scale."""

    def __init__(self, noise=0.30, rng=None):
        self.noise = noise
        self.rng = rng if rng is not None else np.random.default_rng()

    def score(self, behaviors):
        q = TRUE_QUALITY[behaviors]
        raw = q + self.rng.normal(0.0, self.noise, size=len(behaviors))
        return np.clip(raw, 0.0, 1.0)


class RelativeJudge:
    """Ranks the whole group jointly, then emits evenly spaced rank scores."""

    def __init__(self, noise=0.05, rng=None):
        self.noise = noise
        self.rng = rng if rng is not None else np.random.default_rng()

    def score(self, behaviors):
        g = len(behaviors)
        # Comparison is easier than calibration: light noise before ranking.
        noisy = TRUE_QUALITY[behaviors] + self.rng.normal(0.0, self.noise, size=g)
        order = np.argsort(noisy)  # worst ... best
        scores = np.empty(g)
        if g == 1:
            scores[0] = 1.0
        else:
            scores[order] = np.linspace(0.0, 1.0, g)
        return scores


class SoftmaxPolicy:
    """Categorical policy over the four behaviors, trained by REINFORCE
    with group-normalized advantages."""

    def __init__(self, lr=0.15, rng=None):
        self.theta = np.zeros(len(BEHAVIORS))
        self.lr = lr
        self.rng = rng if rng is not None else np.random.default_rng()

    def probs(self):
        z = self.theta - self.theta.max()
        e = np.exp(z)
        return e / e.sum()

    def sample_group(self, g):
        return self.rng.choice(len(BEHAVIORS), size=g, p=self.probs())

    def update(self, behaviors, rewards):
        adv = rewards - rewards.mean()
        std = rewards.std()
        if std > 1e-8:
            adv = adv / std
        p = self.probs()
        grad = np.zeros_like(self.theta)
        for a, adv_i in zip(behaviors, adv):
            onehot = np.zeros_like(self.theta)
            onehot[a] = 1.0
            grad += adv_i * (onehot - p)  # grad log softmax
        self.theta += self.lr * grad / len(behaviors)


def train(judge, steps=300, group_size=6, lr=0.15, seed=0, verify_weight=0.0):
    """Train a policy against a judge; return P(faithful) per step.

    verify_weight > 0 mixes a binary verifiable reward (gold fact present)
    with the judge score: r = w * verifiable + (1 - w) * judge.
    """
    rng = np.random.default_rng(seed)
    judge.rng = rng
    policy = SoftmaxPolicy(lr=lr, rng=rng)
    p_faithful = np.empty(steps)
    for t in range(steps):
        group = policy.sample_group(group_size)
        r = judge.score(group)
        if verify_weight > 0:
            r = verify_weight * VERIFIABLE[group] + (1 - verify_weight) * r
        policy.update(group, r)
        p_faithful[t] = policy.probs()[0]
    return p_faithful, policy.probs()
