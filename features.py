"""Feature extraction - the SAME function used in training.

The web app must turn a password into numbers in exactly the same way as
the training notebook, otherwise the model receives different inputs and
its predictions become wrong.
"""
import math
from collections import Counter

FEATURES = [
    "length", "n_upper", "n_lower", "n_digit", "n_special",
    "upper_ratio", "lower_ratio", "digit_ratio", "special_ratio",
    "n_char_classes", "n_unique", "unique_ratio",
    "entropy", "max_repeat", "n_sequential",
]


def extract_features(pw: str) -> dict:
    n = len(pw)
    up = sum(c.isupper() for c in pw)          # uppercase  A-Z
    lo = sum(c.islower() for c in pw)          # lowercase  a-z
    dg = sum(c.isdigit() for c in pw)          # numerical  0-9
    sp = n - up - lo - dg                      # special = everything else

    counts = Counter(pw)
    entropy = -sum((k / n) * math.log2(k / n) for k in counts.values())

    max_rep, run = 1, 1
    for a, b in zip(pw, pw[1:]):
        run = run + 1 if a == b else 1
        max_rep = max(max_rep, run)

    seq = sum(1 for a, b in zip(pw, pw[1:])
              if a.isalnum() and b.isalnum() and abs(ord(a) - ord(b)) == 1)

    return {
        "length": n, "n_upper": up, "n_lower": lo, "n_digit": dg, "n_special": sp,
        "upper_ratio": up / n, "lower_ratio": lo / n, "digit_ratio": dg / n, "special_ratio": sp / n,
        "n_char_classes": sum(x > 0 for x in (up, lo, dg, sp)),
        "n_unique": len(counts), "unique_ratio": len(counts) / n,
        "entropy": entropy, "max_repeat": max_rep, "n_sequential": seq,
    }
