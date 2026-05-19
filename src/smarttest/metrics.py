"""
Evaluation metrics for Test Case Prioritization.

Implements:
- APFD (Average Percentage of Faults Detected)
- NAPFD (Normalized APFD - handles cycles with partial fault detection)
- NFPA (Normalized Fault Percentage Average)
"""

import numpy as np


def apfd(ordered_verdicts):
    """
    Average Percentage of Faults Detected.

    Args:
        ordered_verdicts: list[int] of 0/1 where 1 = failure, in prioritized order

    Returns:
        APFD score in [0, 1]. Higher is better.
    """
    n = len(ordered_verdicts)
    m = int(sum(ordered_verdicts))

    if n == 0 or m == 0:
        return 0.0

    # Sum of positions (1-indexed) of failing tests
    fault_positions = [i + 1 for i, v in enumerate(ordered_verdicts) if v == 1]
    sum_positions = sum(fault_positions)

    return 1.0 - (sum_positions / (n * m)) + (1.0 / (2.0 * n))


def napfd(ordered_verdicts, total_faults=None):
    """
    Normalized APFD - accounts for cycles where not all faults are in prioritized subset.
    """
    n = len(ordered_verdicts)
    m = int(sum(ordered_verdicts))

    if n == 0:
        return 0.0
    if total_faults is None:
        total_faults = m
    if total_faults == 0:
        return 1.0

    p = m / total_faults if total_faults > 0 else 1.0

    if m == 0:
        return 0.0

    fault_positions = [i + 1 for i, v in enumerate(ordered_verdicts) if v == 1]
    sum_positions = sum(fault_positions)

    return p - (sum_positions / (n * total_faults)) + (p / (2.0 * n))


def optimal_apfd(verdicts):
    """Upper bound: all failures first."""
    return apfd(sorted(verdicts, reverse=True))


def random_apfd_expected(verdicts):
    """Expected APFD for random ordering (theoretical)."""
    n = len(verdicts)
    m = int(sum(verdicts))
    if n == 0 or m == 0:
        return 0.0
    return 0.5 + (1.0 / (2.0 * n))


def compute_all_metrics(ordered_verdicts):
    """Returns dict of all metrics."""
    return {
        'apfd': apfd(ordered_verdicts),
        'napfd': napfd(ordered_verdicts),
        'optimal_apfd': optimal_apfd(ordered_verdicts),
        'num_tests': len(ordered_verdicts),
        'num_failures': int(sum(ordered_verdicts)),
    }
