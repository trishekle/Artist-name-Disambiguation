"""Tests for injection realism (_relabel), release injection and era selection. No data/ files."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tools.robust_eval import _relabel, inject_releases  # robust_eval imports injection_eval safely
from tools.era_eval import select_era_albums, select_era_tracks


def _frame() -> pd.DataFrame:
    """Artists A (old, 1980s), B (modern), C (1990s); each owns several albums of 3 tracks."""
    plan = [("A", 1980), ("A", 1982), ("A", 1985), ("B", 2018), ("B", 2020), ("B", 2022),
            ("C", 1995), ("C", 1998)]
    rows = []
    for k, (artist, year) in enumerate(plan):
        for n in range(3):
            rows.append({
                "track_id": f"t{k}_{n}", "track_name": f"song {k} {n}", "artist_id": artist,
                "album_id": f"alb{k}", "album_name": f"album {k}",
                "album_release_date": f"{year}-06-01",
                "credited_artist_ids": f"{artist}|guest",
            })
    return pd.DataFrame(rows)


def test_relabel_rewrites_credits_and_keeps_guests():
    frame = _frame()
    _relabel(frame, 0, "B", "A")
    assert frame.at[0, "artist_id"] == "B"
    parts = frame.at[0, "credited_artist_ids"].split("|")
    assert "A" not in parts and "B" in parts and "guest" in parts


def test_inject_releases_moves_whole_album_and_keeps_source_size():
    frame = _frame()
    before = frame["artist_id"].value_counts().to_dict()
    mask, moves = inject_releases(frame, 1, np.random.default_rng(0))
    assert mask is not None and len(moves) == 1
    alb, old, new, k = moves[0]
    sel = (frame["album_id"] == alb).to_numpy()
    assert sel.sum() == k == mask.sum() and mask[sel].all()
    assert (frame.loc[sel, "artist_id"] == new).all()
    for credited in frame.loc[sel, "credited_artist_ids"]:
        assert old not in credited.split("|") and new in credited.split("|")
    assert (frame["artist_id"] == old).sum() == before[old] - k >= 2


def _years(frame, rows):
    return pd.to_datetime(frame.loc[rows, "album_release_date"]).dt.year.to_numpy()


def test_era_matched_tracks_closer_than_mismatched():
    frame = _frame()  # target B has median year 2020
    matched, _ = select_era_tracks(frame, 5, "B", "matched", np.random.default_rng(1))
    mism, _ = select_era_tracks(frame, 5, "B", "mismatched", np.random.default_rng(1))
    assert len(matched) == len(mism) == 5
    assert np.abs(_years(frame, matched) - 2020).mean() < np.abs(_years(frame, mism) - 2020).mean()
    for rows in (matched, mism):
        assert (frame.loc[rows, "artist_id"] != "B").all()
        counts = frame["artist_id"].value_counts().to_dict()
        for src in frame.loc[rows, "artist_id"]:
            counts[src] -= 1
        assert min(counts[a] for a in ("A", "C")) >= 2


def test_era_albums_matched_vs_mismatched_and_missing_years():
    frame = _frame()
    frame.loc[frame["album_id"] == "alb0", "album_release_date"] = None  # no year -> excluded
    m, missing = select_era_albums(frame, 1, "B", "matched", np.random.default_rng(2))
    f, _ = select_era_albums(frame, 1, "B", "mismatched", np.random.default_rng(2))
    assert missing == 1 and "alb0" not in m + f
    year = lambda alb: int(frame.loc[frame["album_id"] == alb, "album_release_date"].iloc[0][:4])
    assert abs(year(m[0]) - 2020) < abs(year(f[0]) - 2020)
