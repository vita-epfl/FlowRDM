"""Success rate of manipulation fine-tuning runs over the last 40% of a step range (the statistic of the result table).

    python success_rates.py --last-iteration 104 <log of seed 0> <log of seed 1> <log of seed 2>

Reads the in-training evaluations from the logs of the fine-tuning script (``[iteration N] global eval SR: P% | global
episodes: E``, the evaluation with the sampler started from zero noise). For every run it averages the evaluations
at iterations in ``(0.6 * last_iteration, last_iteration]``; it prints the mean over the runs and its standard error.
One iteration is 48,000 environment steps (1,600 steps on 30 environments). The ranges of the reported curves end at
iteration 104 (Can, Box Cleanup), 166 (Square, Threading) and 90 (Tray Lift).
"""

import argparse
import re

EVALUATION = re.compile(r"\[iteration\s+(\d+)\] global eval SR: ([0-9.]+)% \| global episodes: (\d+)")


def evaluations(path):
    """Success rate by iteration; a later line of the same iteration replaces an earlier one."""
    rates = {}
    with open(path, errors="replace") as f:
        for line in f:
            match = EVALUATION.search(line)
            if match:
                rates[int(match.group(1))] = float(match.group(2)) / 100.0
    return rates


def window_mean(rates, last_iteration, share=0.4):
    values = [rate for iteration, rate in rates.items() if (1.0 - share) * last_iteration < iteration <= last_iteration]
    if not values:
        raise SystemExit("no evaluation inside the window")
    return sum(values) / len(values), len(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--last-iteration", type=int, required=True, help="last iteration of the step range")
    parser.add_argument("logs", nargs="+", help="one log per seed")
    args = parser.parse_args()
    means = []
    for path in args.logs:
        mean, count = window_mean(evaluations(path), args.last_iteration)
        means.append(mean)
        print(f"{path}: {mean:.4f} over {count} evaluations")
    average = sum(means) / len(means)
    if len(means) > 1:
        error = (sum((m - average) ** 2 for m in means) / (len(means) - 1)) ** 0.5 / len(means) ** 0.5
        print(f"mean {average:.3f} +- {error:.3f} (standard error over {len(means)} runs)")
    else:
        print(f"mean {average:.3f}")


if __name__ == "__main__":
    main()
