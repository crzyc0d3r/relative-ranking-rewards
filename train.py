"""Compare absolute-scoring vs relative-ranking judges as reward signals.

Runs the group-relative training loop under both judges (averaged over
several seeds), prints final behavior distributions, and saves a
learning-curve plot to learning_curves.png. Also demonstrates mixing a
binary verifiable reward with the judge score.

Run:
    python train.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rank_rewards import (
    BEHAVIORS,
    AbsoluteJudge,
    RelativeJudge,
    train,
)

STEPS = 300
SEEDS = 20
GROUP = 6


def run_many(make_judge, verify_weight=0.0):
    curves = []
    finals = []
    for s in range(SEEDS):
        curve, final = train(
            make_judge(), steps=STEPS, group_size=GROUP, seed=s,
            verify_weight=verify_weight,
        )
        curves.append(curve)
        finals.append(final)
    return np.mean(curves, axis=0), np.mean(finals, axis=0)


def print_dist(label, dist):
    parts = ", ".join(f"{b}={p:.2f}" for b, p in zip(BEHAVIORS, dist))
    print(f"{label:34s} {parts}")


def main():
    print(f"training: {STEPS} steps, groups of {GROUP}, "
          f"averaged over {SEEDS} seeds\n")

    abs_curve, abs_final = run_many(lambda: AbsoluteJudge(noise=0.30))
    rel_curve, rel_final = run_many(lambda: RelativeJudge(noise=0.05))
    mix_curve, mix_final = run_many(
        lambda: RelativeJudge(noise=0.05), verify_weight=0.5
    )

    print("final behavior distribution (mean over seeds):")
    print_dist("absolute judge (noisy scores)", abs_final)
    print_dist("relative judge (group ranking)", rel_final)
    print_dist("0.5*verifiable + 0.5*rel judge", mix_final)

    print("\nP(faithful) after training:")
    print(f"  absolute judge : {abs_final[0]:.2f}")
    print(f"  relative judge : {rel_final[0]:.2f}")
    print(f"  mixed reward   : {mix_final[0]:.2f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(abs_curve, label="absolute judge (noisy 0-1 scores)")
    ax.plot(rel_curve, label="relative judge (rank within group)")
    ax.plot(mix_curve, label="0.5 verifiable + 0.5 relative judge")
    ax.set_xlabel("training step")
    ax.set_ylabel("P(faithful behavior)")
    ax.set_ylim(0, 1)
    ax.set_title("Group-relative training under different reward signals")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("learning_curves.png", dpi=130)
    print("\nwrote learning_curves.png")


if __name__ == "__main__":
    main()
