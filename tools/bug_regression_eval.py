"""Re-introduce the three historical evaluation bugs and measure their effect.

Track-mode injection (N=10, 20 trials, same seeds and draw order as
tools/injection_eval.py) on every analyzable group under:

  current   all fixes in place
  bug_A     self-leakage: leave_one_out=False (each track inside its own centroid)
  bug_B     year regex: features._release_year patched to the old r"^(\\\\d{4})"
            (matches a literal backslash, so release_year is all NaN -> constant);
            restored in a finally block. features.py itself is never edited.
  bug_C     injection leak: the true artist id stays in credited_artist_ids
  all_bugs  A + B + C together

Usage: python tools/bug_regression_eval.py [--groups ...] [--trials 20] [--n-inject 10]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import data_source
from src.analysis import features as features_module
from src.analysis.profiles import build_artist_profiles
from src.analysis.scoring import score_tracks

_argv = sys.argv
sys.argv = [_argv[0]]
try:
    from tools.injection_eval import BASE_SEED, _relabel
finally:
    sys.argv = _argv

CONFIGS = {
    "current": dict(a=False, b=False, c=False),
    "bug_A_self_leakage": dict(a=True, b=False, c=False),
    "bug_B_year_regex": dict(a=False, b=True, c=False),
    "bug_C_injection_leak": dict(a=False, b=False, c=True),
    "all_bugs": dict(a=True, b=True, c=True),
}


def _old_release_year(values: pd.Series) -> pd.Series:
    """The buggy original: raw string with a doubled backslash matches a literal backslash."""
    return pd.to_numeric(values.astype("string").str.extract(r"^(\\d{4})")[0], errors="coerce")


@contextmanager
def patched_release_year(enabled: bool):
    original = features_module._release_year
    if enabled:
        features_module._release_year = _old_release_year
    try:
        yield
    finally:
        features_module._release_year = original


def _relabel_leaky(frame: pd.DataFrame, row: int, new_id: str, true_id: str) -> None:
    """Old injection bug: add the new id but keep the true id in credited_artist_ids."""
    frame.at[row, "artist_id"] = new_id
    credited = str(frame.at[row, "credited_artist_ids"])
    parts = credited.split("|") if credited and credited != "nan" else []
    if new_id not in parts:
        parts = [new_id] + parts
    frame.at[row, "credited_artist_ids"] = "|".join(dict.fromkeys(parts))


def run_trial(base: pd.DataFrame, n_inject: int, seed_offset: int, a: bool, b: bool, c: bool):
    rng = np.random.default_rng(BASE_SEED + seed_offset)
    frame = base.copy().reset_index(drop=True)
    artist_ids = frame["artist_id"].astype(str).unique().tolist()
    n = min(n_inject, len(frame))
    rows = rng.choice(len(frame), size=n, replace=False)  # same draw order as injection_eval
    imp = np.zeros(len(frame), dtype=bool)
    imp[rows] = True
    relabel = _relabel_leaky if c else _relabel
    for row in rows:
        true_id = str(frame.at[row, "artist_id"])
        new_id = rng.choice([x for x in artist_ids if x != true_id])
        relabel(frame, row, new_id, true_id)
    with tempfile.TemporaryDirectory() as td:
        csv = Path(td) / "injected.csv"
        frame.to_csv(csv, index=False)
        with patched_release_year(b):
            feats = features_module.load_features(csv)
    scored = score_tracks(feats, build_artist_profiles(feats), leave_one_out=not a)
    gap = scored["score_gap"].to_numpy()
    flagged = scored["best_other_score"].to_numpy() > scored["assigned_score"].to_numpy()
    auc = float(roc_auc_score(imp.astype(int), gap)) if len(np.unique(gap)) > 1 else float("nan")
    return float(flagged[imp].mean()), float(flagged[~imp].mean()), auc


def evaluate(groups, trials, n_inject):
    rows = []
    for g in groups:
        base = data_source.load_group(g).frame.copy()
        for name, cfg in CONFIGS.items():
            out = np.array([run_trial(base, n_inject, t, **cfg) for t in range(trials)])
            rows.append({"group": g, "config": name, "recall": np.nanmean(out[:, 0]),
                         "fpr": np.nanmean(out[:, 1]), "auc": np.nanmean(out[:, 2]),
                         "auc_std": np.nanstd(out[:, 2])})
            r = rows[-1]
            print(f"{g:<10} {name:<22} recall {r['recall']:.1%} FPR {r['fpr']:.1%} "
                  f"AUC {r['auc']:.3f} +/- {r['auc_std']:.3f}", flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="*", default=None)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--n-inject", type=int, default=10)
    p.add_argument("--out", default=str(ROOT / ".agents" / "tasks" / "followup" / "bug_regression.md"))
    args = p.parse_args(argv)
    groups = args.groups or data_source.available_groups()
    df = evaluate(groups, args.trials, args.n_inject)

    L = ["# Bug re-introduction check\n",
         f"Track injection N={args.n_inject}, {args.trials} trials, seeds BASE_SEED+trial "
         "(same as tools/injection_eval.py). Recall/FPR use the default rule (best-fit != assigned).\n"]
    for metric, title, pct in (("recall", "Recall", True), ("fpr", "False-positive rate", True),
                               ("auc", "ROC AUC", False)):
        L += [f"## {title}\n", "| group | " + " | ".join(CONFIGS) + " |", "|---|" + "---|" * len(CONFIGS)]
        fmt = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:.3f}")
        for g in groups:
            vals = [df[(df.group == g) & (df.config == c)][metric].iloc[0] for c in CONFIGS]
            L.append(f"| {g} | " + " | ".join(fmt(v) for v in vals) + " |")
        means = [df[df.config == c][metric].mean() for c in CONFIGS]
        L += ["| **mean** | " + " | ".join(fmt(v) for v in means) + " |", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
