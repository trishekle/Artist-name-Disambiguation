"""Leave-one-group-out evaluation of the learned block-weight scorer.

Compares, per held-out group, the hand-weighted score (default scorer), the
text block alone, and a logistic regression on the four block similarities
(src/analysis/learned_weights.py). Injection reuses tools/robust_eval.py's seeded
helpers (track mode: N=10 tracks; release mode: 1 album).

Leakage rules
* Split by group: the model, the decision thresholds (1% / 5% FPR on the
  training groups' clean tracks) and, in variant A1, the TF-IDF / scaler /
  encoder are fit on the training groups only.
* The true artist (recorded before injection) is used only for labels and
  metrics; model inputs are block similarities.
* Variant A1 (spec-strict): feature transformers fit on the training groups'
  clean tracks, applied to every train and held-out frame.
  Variant A2 (within-group unsupervised): each group's transformers are fit on
  its own (possibly injected) tracks without labels, which is the default pipeline.

Usage:
  python tools/learned_weights_eval.py
  python tools/learned_weights_eval.py --groups WITCH Morphine Sublime --trials 3 --train-trials 3
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import data_source
from src.analysis.features import fit_transformers, load_features
from src.analysis.learned_weights import (
    TrialData, choose_threshold, coefficients, fit_model, gap_from_scores,
    pair_probabilities, training_rows,
)
from src.analysis.profiles import build_artist_profiles
from src.analysis.scoring import BLOCK_ORDER, WEIGHTS, compute_block_tensor

# robust_eval imports tools.injection_eval, which reads sys.argv at import time.
_saved_argv = sys.argv
sys.argv = [_saved_argv[0]]
try:
    from tools.robust_eval import BASE_SEED, inject_releases, inject_tracks
finally:
    sys.argv = _saved_argv

SETTINGS = [("track", 10), ("release", 1)]
VARIANTS = ("A1", "A2")
FPRS = (0.01, 0.05)
W_VEC = np.array([WEIGHTS[b] for b in BLOCK_ORDER])


def prepare_trial(group: str, base: pd.DataFrame, mode: str, size: int, t: int, transformers):
    """Inject, rebuild features/profiles on the corrupted labels, return TrialData or None."""
    true_ids = base["artist_id"].astype(str).to_numpy()  # ground truth, before injection
    frame = base.copy().reset_index(drop=True)
    if mode == "track":
        rng = np.random.default_rng(BASE_SEED + t)
        imp, _ = inject_tracks(frame, size, rng)
    else:
        rng = np.random.default_rng([BASE_SEED, 1, size, t])
        imp, _ = inject_releases(frame, size, rng)
        if imp is None:
            return None
    credited_ids = frame["artist_id"].astype(str).to_numpy()
    assert ((credited_ids != true_ids) == imp).all()
    for row in np.where(imp)[0]:
        assert true_ids[row] not in str(frame.at[row, "credited_artist_ids"]).split("|")
    with tempfile.TemporaryDirectory() as td:
        csv = Path(td) / "injected.csv"
        frame.to_csv(csv, index=False)
        features = load_features(csv, transformers)
    profiles = build_artist_profiles(features)
    blocks, artist_ids = compute_block_tensor(features, profiles, leave_one_out=True)
    col = {a: i for i, a in enumerate(artist_ids)}
    assigned_idx = np.array([col[a] for a in features.frame["artist_id"].astype(str)])
    true_idx = np.array([col.get(a, -1) for a in true_ids])
    counts = np.bincount(assigned_idx, minlength=len(artist_ids))
    single = counts[assigned_idx] == 1
    keep = ~single & (true_idx >= 0)
    return TrialData(group, features.frame["track_id"].astype(str).to_numpy(), blocks,
                     assigned_idx, true_idx, imp, keep)


def scorer_gaps(trial: TrialData, model) -> dict[str, np.ndarray]:
    """Per-track gap (best other - credited) for every scorer, kept tracks only."""
    k = trial.keep
    b, a = trial.blocks[k], trial.assigned_idx[k]
    out = {"weighted": gap_from_scores(b @ W_VEC, a),
           "learned": gap_from_scores(pair_probabilities(model, b), a)}
    for i, name in enumerate(BLOCK_ORDER):
        out[f"only_{name}"] = gap_from_scores(b[:, :, i], a)
    out["text_only"] = out["only_text"]
    return out


def _auc(imp: np.ndarray, gap: np.ndarray) -> float:
    if imp.sum() and (~imp).sum() and len(np.unique(gap)) > 1:
        return float(roc_auc_score(imp.astype(int), gap))
    return float("nan")


def evaluate_fold(held: str, train: list[TrialData], test: list[TrialData]) -> dict:
    X, y, ids = training_rows(train, held)
    model = fit_model(X, y)
    train_gaps = {}
    for t in train:
        if t.group == held:
            continue
        for name, g in scorer_gaps(t, model).items():
            train_gaps.setdefault(name, ([], []))
            train_gaps[name][0].append(g[~t.impostor[t.keep]])
    thresholds = {name: {fpr: choose_threshold(np.concatenate(v[0]), fpr) for fpr in FPRS}
                  for name, v in train_gaps.items()}
    per_trial = {}
    pooled = {}
    for t in test:
        imp = t.impostor[t.keep]
        for name, g in scorer_gaps(t, model).items():
            per_trial.setdefault(name, []).append(_auc(imp, g))
            pooled.setdefault(name, ([], []))
            pooled[name][0].append(g[imp])
            pooled[name][1].append(g[~imp])
    # Control: same pipeline trained on shuffled labels should score about 0.5.
    # One shuffle gives a random-sign model (AUC anywhere), so average 10 shuffles.
    shuf = []
    for s in range(10):
        shuffled = fit_model(X, np.random.default_rng(s).permutation(y))
        shuf += [_auc(t.impostor[t.keep], scorer_gaps(t, shuffled)["learned"]) for t in test]
    shuf = [a for a in shuf if a == a]
    res = {"n_train_rows": int(len(y)), "coef": coefficients(model),
           "shuffled_auc": float(np.mean(shuf)) if shuf else float("nan"),
           "per_trial_auc": per_trial}
    for name in per_trial:
        aucs = np.array([a for a in per_trial[name] if not np.isnan(a)])
        imp_g, cl_g = np.concatenate(pooled[name][0]), np.concatenate(pooled[name][1])
        r = {"auc": float(aucs.mean()) if len(aucs) else float("nan"),
             "auc_std": float(aucs.std()) if len(aucs) else float("nan")}
        for fpr in FPRS:
            thr = thresholds[name][fpr]
            r[f"recall_{int(fpr * 100)}"] = float((imp_g > thr).mean())
            r[f"fpr_{int(fpr * 100)}"] = float((cl_g > thr).mean())
        res[name] = r
    res["n_imp"] = int(sum(t.impostor[t.keep].sum() for t in test))
    res["n_clean"] = int(sum((~t.impostor[t.keep]).sum() for t in test))
    return res


def _ms(values):
    v = np.array([x for x in values if x == x])
    return (float(v.mean()), float(v.std())) if len(v) else (float("nan"), float("nan"))


def _fmt(m, s, pct=False):
    if m != m:
        return "n/a"
    return f"{m:.1%} ± {s:.1%}" if pct else f"{m:.3f} ± {s:.3f}"


def build_report(groups, results, cmd, n_trials, n_train, runtime):
    L = ["# Learned block weights: leave-one-group-out evaluation\n",
         f"Command: `{cmd}`  \nTest trials per group: {n_trials}; training trials per training group: "
         f"{n_train}; runtime {runtime / 60:.1f} min. Thresholds are chosen on the TRAINING groups' clean "
         "tracks (for each scorer separately) and applied to the held-out group. "
         "Recall/FPR pooled over the held-out group's trials; AUC is the mean over trials.\n",
         "A1 = TF-IDF/scaler/encoder fit on training groups only (spec-strict). "
         "A2 = fit on the held-out group's own tracks, no labels (current default pipeline). "
         "In both, the logistic regression and thresholds use training groups only. "
         "The 'weighted' and 'text only' baselines use the same features as the learned model "
         "in the same variant.\n"]
    for mode, size in SETTINGS:
        label = f"track N={size}" if mode == "track" else f"release {size} album"
        for var in VARIANTS:
            L.append(f"## {label}, variant {var}\n")
            L.append("| held-out | AUC weighted | AUC text | AUC learned | R@1% w / t / l | R@5% w / t / l "
                     "| FPR@5% got w / t / l |")
            L.append("|---|---|---|---|---|---|---|")
            cols = {k: [] for k in ["aw", "at", "al", "r1w", "r1t", "r1l", "r5w", "r5t", "r5l"]}
            for g in groups:
                r = results.get((var, mode, size, g))
                if not r:
                    L.append(f"| {g} | skipped | | | | | |")
                    continue
                w, t, l = r["weighted"], r["text_only"], r["learned"]
                for k, v in zip(cols, [w["auc"], t["auc"], l["auc"], w["recall_1"], t["recall_1"],
                                       l["recall_1"], w["recall_5"], t["recall_5"], l["recall_5"]]):
                    cols[k].append(v)
                L.append(f"| {g} | {w['auc']:.3f} | {t['auc']:.3f} | {l['auc']:.3f} | "
                         f"{w['recall_1']:.1%} / {t['recall_1']:.1%} / {l['recall_1']:.1%} | "
                         f"{w['recall_5']:.1%} / {t['recall_5']:.1%} / {l['recall_5']:.1%} | "
                         f"{w['fpr_5']:.1%} / {t['fpr_5']:.1%} / {l['fpr_5']:.1%} |")
            m = {k: _ms(v) for k, v in cols.items()}
            L.append(f"| **mean ± std** | {_fmt(*m['aw'])} | {_fmt(*m['at'])} | {_fmt(*m['al'])} | "
                     f"{_fmt(*m['r1w'], True)} / {_fmt(*m['r1t'], True)} / {_fmt(*m['r1l'], True)} | "
                     f"{_fmt(*m['r5w'], True)} / {_fmt(*m['r5t'], True)} / {_fmt(*m['r5l'], True)} | |")
            L.append("")
            beats = m["al"][0] > m["at"][0]
            wins = sum(1 for a, b in zip(cols["al"], cols["at"]) if a > b)
            L.append(f"Learned mean AUC {m['al'][0]:.3f} vs text-only {m['at'][0]:.3f} "
                     f"({'above' if beats else 'NOT above'} text-only; beats text-only in "
                     f"{wins}/{len(cols['al'])} held-out groups).\n")

    L.append("## Block-alone AUC (mean over held-out groups), baseline reproduction\n")
    L.append("| setting | variant | full weighted | only_text | only_duration | only_release | "
             "only_collaboration |")
    L.append("|---|---|---|---|---|---|---|")
    for mode, size in SETTINGS:
        for var in VARIANTS:
            vals = {k: _ms([results[(var, mode, size, g)][k]["auc"] for g in groups
                            if (var, mode, size, g) in results])[0]
                    for k in ["weighted", "only_text", "only_duration", "only_release", "only_collaboration"]}
            L.append(f"| {mode} {size} | {var} | {vals['weighted']:.3f} | {vals['only_text']:.3f} | "
                     f"{vals['only_duration']:.3f} | {vals['only_release']:.3f} | "
                     f"{vals['only_collaboration']:.3f} |")
    L.append("")

    L.append("## Shuffled-label control (learned AUC with training labels shuffled; expect ~0.5)\n")
    L.append("| setting | variant | mean over held-out groups | min | max |")
    L.append("|---|---|---|---|---|")
    for mode, size in SETTINGS:
        for var in VARIANTS:
            v = [results[(var, mode, size, g)]["shuffled_auc"] for g in groups
                 if (var, mode, size, g) in results]
            L.append(f"| {mode} {size} | {var} | {np.nanmean(v):.3f} | {np.nanmin(v):.3f} | {np.nanmax(v):.3f} |")
    L.append("")

    L.append("## Learned coefficients per fold (standardized inputs; positive = more likely the true artist)\n")
    for mode, size in SETTINGS:
        for var in VARIANTS:
            L.append(f"### {mode} {size}, {var}\n")
            L.append("| held-out | " + " | ".join(BLOCK_ORDER) + " |")
            L.append("|---|" + "---|" * len(BLOCK_ORDER))
            rows = []
            for g in groups:
                r = results.get((var, mode, size, g))
                if r:
                    c = [r["coef"]["standardized"][b] for b in BLOCK_ORDER]
                    rows.append(c)
                    L.append(f"| {g} | " + " | ".join(f"{x:.3f}" for x in c) + " |")
            if rows:
                L.append("| **mean** | " + " | ".join(f"{x:.3f}" for x in np.mean(rows, axis=0)) + " |")
            L.append("")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description="Leave-one-group-out learned block weights evaluation.")
    p.add_argument("--groups", nargs="*", default=None)
    p.add_argument("--trials", type=int, default=20, help="held-out test trials per group")
    p.add_argument("--train-trials", type=int, default=10, help="training trials per training group")
    p.add_argument("--out-dir", default=str(ROOT / ".agents" / "tasks" / "learned-weights"))
    args = p.parse_args(argv)

    start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = args.groups or data_source.available_groups()
    bases = {g: data_source.load_group(g).frame.copy() for g in groups}
    results = {}
    a2_cache = {}

    def trials_for(group, mode, size, ts, transformers, cache_key):
        out = []
        for t in ts:
            key = (cache_key, group, mode, size, t)
            if key not in a2_cache:
                a2_cache[key] = prepare_trial(group, bases[group], mode, size, t, transformers)
            if a2_cache[key] is not None:
                out.append(a2_cache[key])
        return out

    for var in VARIANTS:
        for held in groups:
            train_groups = [g for g in groups if g != held]
            transformers = fit_transformers([bases[g] for g in train_groups]) if var == "A1" else None
            key = f"A1:{held}" if var == "A1" else "A2"
            for mode, size in SETTINGS:
                t0 = time.time()
                train = []
                for g in train_groups:
                    train += trials_for(g, mode, size, range(args.train_trials), transformers, key)
                test = trials_for(held, mode, size, range(args.trials), transformers, key)
                if not test:
                    print(f"{var} {mode} {size} held-out {held}: no eligible trials", flush=True)
                    continue
                assert all(t.group != held for t in train)
                res = evaluate_fold(held, train, test)
                results[(var, mode, size, held)] = res
                print(f"{var} {mode:<7} {size:>2} held-out {held:<10} AUC weighted "
                      f"{res['weighted']['auc']:.3f} text {res['text_only']['auc']:.3f} "
                      f"learned {res['learned']['auc']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            if var == "A1":  # A1 trials are fold-specific; free memory
                for k in [k for k in a2_cache if k[0] == key]:
                    del a2_cache[k]

    runtime = time.time() - start
    cmd = "python tools/learned_weights_eval.py " + " ".join(argv if argv is not None else sys.argv[1:])
    report = build_report(groups, results, cmd.strip(), args.trials, args.train_trials, runtime)
    (out_dir / "learned_weights_results.md").write_text(report, encoding="utf-8")
    rows = [{"variant": var, "mode": mode, "size": size, "held_out": g, "trial": i,
             "scorer": name, "auc": auc}
            for (var, mode, size, g), r in results.items()
            for name, aucs in r["per_trial_auc"].items() for i, auc in enumerate(aucs)]
    pd.DataFrame(rows).to_csv(out_dir / "learned_weights_per_trial.csv", index=False)
    dump = {"|".join(map(str, k)): v for k, v in results.items()}
    (out_dir / "learned_weights_results.json").write_text(json.dumps(dump, indent=1), encoding="utf-8")
    print(f"\nWrote {out_dir / 'learned_weights_results.md'} (runtime {runtime / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
