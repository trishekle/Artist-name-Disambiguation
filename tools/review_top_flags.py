"""Hand-review sheet: the top-K highest score-gap tracks of each group (real data, no injection).

Writes labels/top_flags_<GROUP>.csv (labels/ is git-ignored) with evidence columns
(same logic as tools/make_labels.py) and EMPTY verdict columns for a human to fill.
If labels/labels_<GROUP>.csv exists, its MusicBrainz verdict is joined on track_id.

Usage: python tools/review_top_flags.py [GROUP ...] [--k 15] [--threshold 0.0536]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import data_source
from src.analysis.profiles import build_artist_profiles
from src.analysis.scoring import score_tracks

DEFAULT_K = 15
DEFAULT_THRESHOLD = 0.0536
HUMAN_COLUMNS = ["your_verdict", "true_artist_id", "reason", "source"]


def build_review_sheet(group: str, k: int = DEFAULT_K, threshold: float = DEFAULT_THRESHOLD,
                       labels_dir: Path | None = None) -> pd.DataFrame:
    labels_dir = labels_dir or ROOT / "labels"
    features = data_source.load_group(group)
    profiles = build_artist_profiles(features)
    scored = score_tracks(features, profiles)  # leave-one-out, current pipeline
    scored["gap"] = scored["score_gap"]
    top = scored.sort_values("gap", ascending=False, kind="stable").head(k).reset_index(drop=True)

    raw = features.frame.copy()
    raw["release_year"] = raw["album_release_date"].astype("string").str.extract(r"^(\d{4})")[0]
    group_ids = set(profiles)

    def other_collaborators(row):
        ids = str(row["credited_artist_ids"]).split("|")
        names = str(row["credited_artist_names"]).split("|")
        return ", ".join(dict.fromkeys(n for i, n in zip(ids, names) if i and i not in group_ids))

    raw["other_collaborators"] = raw.apply(other_collaborators, axis=1)
    evidence = raw[["track_id", "album_name", "release_year", "album_type", "duration_ms",
                    "other_collaborators", "credited_artist_names"]]

    sheet = pd.DataFrame({
        "rank": range(1, len(top) + 1),
        "track_id": top["track_id"],
        "track_name": top["track_name"],
        "credited_artist_id": top["artist_id"],
        "best_fit_artist_id": top["best_other_artist_id"],
        "gap": top["gap"].round(4),
        "flagged_at_threshold": top["gap"] > threshold,
    }).merge(evidence, on="track_id", how="left")
    for col in HUMAN_COLUMNS:
        sheet[col] = ""

    mb_path = labels_dir / f"labels_{group}.csv"
    if mb_path.exists():
        mb = pd.read_csv(mb_path, dtype=str)
        if "your_verdict" in mb.columns:
            mb = mb[["track_id", "your_verdict"]].rename(columns={"your_verdict": "musicbrainz_verdict"})
            sheet = sheet.merge(mb.drop_duplicates("track_id"), on="track_id", how="left")
    return sheet


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="*")
    p.add_argument("--k", type=int, default=DEFAULT_K)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = p.parse_args(argv)
    groups = args.groups or data_source.available_groups()
    out_dir = ROOT / "labels"
    out_dir.mkdir(exist_ok=True)
    for g in groups:
        sheet = build_review_sheet(g, args.k, args.threshold, out_dir)
        path = out_dir / f"top_flags_{g}.csv"
        sheet.to_csv(path, index=False)
        mb = (f", musicbrainz verdicts: {sheet['musicbrainz_verdict'].value_counts(dropna=False).to_dict()}"
              if "musicbrainz_verdict" in sheet else "")
        print(f"{g}: wrote {len(sheet)} rows to {path} (flagged at >{args.threshold}: "
              f"{int(sheet['flagged_at_threshold'].sum())}; max gap {sheet['gap'].max():.4f}{mb})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
