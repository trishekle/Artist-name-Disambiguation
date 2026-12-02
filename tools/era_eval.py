"""Era-based injection: which tracks / albums get moved to the wrong artist.

Varies the injection design of tools/robust_eval.py along one axis, release era:

* era-matched    (hard):  impostors whose release_year is CLOSEST to the target
                          (wrong) artist's median release_year.
* era-mismatched (easy):  impostors whose release_year is FARTHEST from it.
* random:                 impostors drawn at random from the same eligible pool
                          (same target-first procedure, for a like-for-like baseline).

The target artist is chosen first (random, seeded), then the N tracks (or one
album) are chosen by era distance among items NOT owned by the target. Every
source artist keeps at least 2 tracks. Items without a parseable release year
are excluded from the ranking (counted and reported). Genre-based impostors are
out of scope: no genre data is ingested.

Usage:
  python tools/era_eval.py
  python tools/era_eval.py --groups WITCH --trials 5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import data_source
from src.analysis.features import _release_year
from src.analysis.scoring import WEIGHTS
from tools.robust_eval import (BASE_SEED, _auc, _mean_std, _f, _precision_at_k, _relabel,
                               score_frame, summarize)

ERAS = ("matched", "mismatched", "random")


def _years(frame: pd.DataFrame) -> np.ndarray:
    return _release_year(frame["album_release_date"]).to_numpy(dtype=float)


def era_order(years: np.ndarray, candidates: np.ndarray, target_year: float, era: str,
              rng: np.random.Generator) -> np.ndarray:
    """Order candidate indices for selection. Candidates with NaN year must be removed already.

    matched -> ascending |year - target_year|; mismatched -> descending; random -> shuffled.
    Ties are broken randomly (seeded), so repeated trials vary among equally distant items.
    """
    candidates = rng.permutation(candidates)
    if era == "random":
        return candidates
    dist = np.abs(years[candidates] - target_year)
    key = dist if era == "matched" else -dist
    return candidates[np.argsort(key, kind="stable")]


def select_era_tracks(frame: pd.DataFrame, n: int, target_id: str, era: str,
                      rng: np.random.Generator) -> tuple[list[int], int]:
    """Pick up to ``n`` track rows to move to ``target_id``, ranked by era distance.

    Returns (rows, n_missing_year_excluded). Eligible rows: not owned by the target,
    with a release year, and moving them leaves the source artist with >= 2 tracks.
    Returns ([], n_missing) if the target has no release years.
    """
    years = _years(frame)
    artist = frame["artist_id"].astype(str).to_numpy()
    target_years = years[(artist == target_id) & ~np.isnan(years)]
    missing = int(((artist != target_id) & np.isnan(years)).sum())
    if len(target_years) == 0:
        return [], missing
    target_year = float(np.median(target_years))
    pool = np.where((artist != target_id) & ~np.isnan(years))[0]
    counts = pd.Series(artist).value_counts().to_dict()
    chosen: list[int] = []
    for row in era_order(years, pool, target_year, era, rng):
        src = artist[row]
        if counts[src] - 1 >= 2:
            counts[src] -= 1
            chosen.append(int(row))
            if len(chosen) == n:
                break
    return chosen, missing


def select_era_albums(frame: pd.DataFrame, n_albums: int, target_id: str, era: str,
                      rng: np.random.Generator) -> tuple[list[str], int]:
    """Pick up to ``n_albums`` albums (album_id) to move to ``target_id`` by era distance.

    Same eligibility as robust_eval.inject_releases: the album's owner keeps >= 2
    tracks after the move. Albums not owned by the target and with a release year
    only. Returns (album_ids, n_albums_missing_year_excluded).
    """
    years = _years(frame)
    artist = frame["artist_id"].astype(str).to_numpy()
    albums = frame["album_id"].astype(str).to_numpy()
    target_years = years[(artist == target_id) & ~np.isnan(years)]
    info = pd.DataFrame({"album": albums, "owner": artist, "year": years}).groupby("album").agg(
        owner=("owner", "first"), size=("owner", "size"), year=("year", "min"))
    info = info[info["owner"] != target_id]
    missing = int(info["year"].isna().sum())
    if len(target_years) == 0:
        return [], missing
    target_year = float(np.median(target_years))
    info = info.dropna(subset=["year"]).sort_index()
    names = info.index.to_numpy()
    year_arr = info["year"].to_numpy()
    order = era_order(year_arr, np.arange(len(names)), target_year, era, rng)
    counts = pd.Series(artist).value_counts().to_dict()
    chosen: list[str] = []
    for k in order:
        owner, size = info["owner"].iloc[k], int(info["size"].iloc[k])
        if counts[owner] - size >= 2:
            counts[owner] -= size
            chosen.append(str(names[k]))
            if len(chosen) == n_albums:
                break
    return chosen, missing


def inject_era(frame: pd.DataFrame, mode: str, size: int, era: str, rng: np.random.Generator):
    """Corrupt ``frame`` in place. Returns (impostor_mask or None, n_missing_year_excluded)."""
    artist_ids = sorted(frame["artist_id"].astype(str).unique())
    target = str(rng.choice(artist_ids))
    mask = np.zeros(len(frame), dtype=bool)
    if mode == "track":
        rows, missing = select_era_tracks(frame, size, target, era, rng)
        if len(rows) < size:
            return None, missing
    else:
        albums, missing = select_era_albums(frame, size, target, era, rng)
        if len(albums) < size:
            return None, missing
        rows = np.where(frame["album_id"].astype(str).isin(albums).to_numpy())[0]
    for row in rows:
        _relabel(frame, row, target, str(frame.at[row, "artist_id"]))
        mask[row] = True
    return mask, missing


def run_era_setting(base: pd.DataFrame, mode: str, size: int, era: str, n_trials: int):
    trials, missing_counts = [], []
    weights = {"full": dict(WEIGHTS)}
    for t in range(n_trials):
        rng = np.random.default_rng([BASE_SEED, 2, size, t])  # same seeds for every era setting
        frame = base.copy().reset_index(drop=True)
        imp, missing = inject_era(frame, mode, size, era, rng)
        missing_counts.append(missing)
        if imp is None:
            trials.append({"trial": t, "skipped": True})
            continue
        gaps, single = score_frame(frame, weights)
        keep = ~single
        imp_k, g = imp[keep], gaps["full"][keep]
        flagged = g > 0
        trials.append({
            "trial": t, "skipped": False, "n_imp": int(imp_k.sum()), "n_clean": int((~imp_k).sum()),
            "excl_imp": int((imp & single).sum()), "excl_clean": int((~imp & single).sum()),
            "imp": imp_k, "gaps": {"full": g},
            "recall_default": float(flagged[imp_k].mean()) if imp_k.sum() else float("nan"),
            "fpr_default": float(flagged[~imp_k].mean()) if (~imp_k).sum() else float("nan"),
            "p_at_5": _precision_at_k(imp_k, g, 5), "p_at_10": _precision_at_k(imp_k, g, 10),
            "auc": {"full": _auc(imp_k, g)}})
    return trials, missing_counts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Era-based injection evaluation.")
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--track-size", type=int, default=10)
    parser.add_argument("--release-size", type=int, default=1)
    parser.add_argument("--out", default=str(ROOT / ".agents" / "tasks" / "followup" / "era_results.md"))
    args = parser.parse_args(argv)

    start = time.time()
    groups = args.groups or data_source.available_groups()
    settings = [("track", args.track_size), ("release", args.release_size)]
    bases = {g: data_source.load_group(g).frame.copy() for g in groups}
    res, miss = {}, {}
    for mode, size in settings:
        for era in ERAS:
            for g in groups:
                trials, mc = run_era_setting(bases[g], mode, size, era, args.trials)
                n_art = bases[g]["artist_id"].astype(str).nunique()
                res[(mode, era, g)] = summarize(trials, n_art, 0.01)
                miss[(mode, era, g)] = mc
                r = res[(mode, era, g)]
                print(f"{mode:<7} {era:<10} {g:<10} trials {r['n_trials']} skipped {r['n_skipped']} "
                      f"AUC {_f(r.get('auc_mean'))} +/- {_f(r.get('auc_std'))} "
                      f"rec@5%FPR {_f(r.get('recall_at_5'), True)} ({time.time() - start:.0f}s)", flush=True)

    L = ["# Era-based injection results\n",
         f"Command: `python tools/era_eval.py {' '.join(argv or sys.argv[1:])}`. Trials per setting: {args.trials}. "
         f"Seeds `default_rng([{BASE_SEED}, 2, size, trial])`, identical across eras. Target artist drawn first; "
         "impostors chosen by |release_year - target median year|. Single-track-artist tracks excluded "
         "from metrics. Genre-based impostors are out of scope (no genre data ingested).\n"]
    for mode, size in settings:
        label = f"track N={size}" if mode == "track" else f"release {size} album(s)"
        L += [f"## {label}\n", "### AUC and recall at 5% FPR, mean ± std across groups\n",
              "| era | AUC | recall @5% FPR | recall default | FPR default |", "|---|---|---|---|---|"]
        for era in ERAS:
            rows = [res[(mode, era, g)] for g in groups if res[(mode, era, g)].get("n_trials")]
            def ms(k, pct=False):
                m, s = _mean_std([r.get(k, float("nan")) for r in rows])
                return f"{_f(m, pct)} ± {_f(s, pct)}"
            L.append(f"| {era} | {ms('auc_mean')} | {ms('recall_at_5', True)} | "
                     f"{ms('recall_default', True)} | {ms('fpr_default', True)} |")
        L += ["", "### Per group (AUC mean ± std over trials; recall @5% FPR; trials run / skipped; "
              "mean items without year excluded per trial)\n",
              "| group | era | AUC | recall @5% FPR | trials (skipped) | no-year excluded |", "|---|---|---|---|---|---|"]
        for g in groups:
            for era in ERAS:
                r = res[(mode, era, g)]
                m = float(np.mean(miss[(mode, era, g)]))
                if not r.get("n_trials"):
                    L.append(f"| {g} | {era} | n/a | n/a | 0 ({r['n_skipped']}) | {m:.1f} |")
                    continue
                L.append(f"| {g} | {era} | {_f(r['auc_mean'])} ± {_f(r['auc_std'])} | "
                         f"{_f(r['recall_at_5'], True)} | {r['n_trials']} ({r['n_skipped']}) | {m:.1f} |")
        L.append("")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out} ({(time.time() - start) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
