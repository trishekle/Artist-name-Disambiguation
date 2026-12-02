"""Tests for the opt-in learned block-weight scorer (synthetic data only, offline)."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.features import fit_transformers, load_features
from src.analysis.learned_weights import (
    TrialData, choose_threshold, fit_model, gap_from_scores, make_model, pair_probabilities,
    pair_table, score_tracks_learned, training_rows,
)
from src.analysis.profiles import build_artist_profiles
from src.analysis.scoring import BLOCK_ORDER, WEIGHTS, compute_block_tensor, compute_score_matrix
from tests.fixtures import ARTIST_A, ARTIST_B, _row, two_artist_frame

ARTIST_C = "CCCCCCCCCCCCCCCCCCCCCC"
GUEST = "GGGGGGGGGGGGGGGGGGGGGG"
W_VEC = np.array([WEIGHTS[b] for b in BLOCK_ORDER])

# Setting LW_MUTATE_LEAVE_ONE_OUT=1 re-introduces the old "track inside its own
# artist's centroid" bug (leave_one_out=False) so the leakage test can be seen failing.
MUTATE = os.environ.get("LW_MUTATE_LEAVE_ONE_OUT") == "1"


def _load(tmp_path, frame, name="g.csv", transformers=None):
    csv = tmp_path / name
    frame.to_csv(csv, index=False)
    features = load_features(csv, transformers)
    return features, build_artist_profiles(features)


def _frame_with_single_track_artist() -> pd.DataFrame:
    extra = _row("tC1", "Odd One", ARTIST_C, "albC", "Lonely", 300000, 2000, 1)
    return pd.concat([two_artist_frame(), pd.DataFrame([extra])], ignore_index=True)


def test_block_tensor_matches_weighted_score_matrix(tmp_path):
    features, profiles = _load(tmp_path, _frame_with_single_track_artist())
    for loo in (True, False):
        blocks, ids = compute_block_tensor(features, profiles, leave_one_out=loo)
        matrix, ids2 = compute_score_matrix(features, profiles, leave_one_out=loo)
        assert ids == ids2 and blocks.shape == (len(features.frame), len(ids), len(BLOCK_ORDER))
        np.testing.assert_allclose(blocks @ W_VEC, matrix, atol=1e-9)


def test_default_transformers_path_unchanged_and_prefit_matches(tmp_path):
    frame = two_artist_frame()
    base, _ = _load(tmp_path, frame, "a.csv")
    # Fitting on the same frame must reproduce the default (fit-on-own-rows) features.
    fitted = fit_transformers([frame])
    pre, _ = _load(tmp_path, frame, "b.csv", transformers=fitted)
    for name in ("numeric", "album", "text", "collaborators"):
        np.testing.assert_allclose(getattr(base, name).toarray(), getattr(pre, name).toarray(), atol=1e-9)
    # Unseen tokens in a new frame are ignored and the column count stays that of the fit.
    other = two_artist_frame().assign(track_name="zzzz unseen words", album_name="qqqq")
    held, _ = _load(tmp_path, other, "c.csv", transformers=fitted)
    assert held.text.shape[1] == pre.text.shape[1] and held.numeric.shape[1] == pre.numeric.shape[1]


def test_model_is_scaler_then_logistic_regression():
    model = make_model()
    assert isinstance(model, Pipeline)
    assert [type(step) for _, step in model.steps] == [StandardScaler, LogisticRegression]


def _synthetic_trial(group, rng, n=200, impostor_rate=0.3, signal=1.5):
    """Two artists, four blocks; the TRUE artist's block scores are shifted up by ``signal``."""
    assigned = rng.integers(0, 2, n)
    impostor = rng.random(n) < impostor_rate
    true_idx = np.where(impostor, 1 - assigned, assigned)
    blocks = rng.normal(size=(n, 2, len(BLOCK_ORDER)))
    blocks[np.arange(n), true_idx, :] += signal
    return TrialData(group, np.array([f"{group}-{i}" for i in range(n)]), blocks, assigned,
                     true_idx, impostor, np.ones(n, dtype=bool))


def _held_out_auc(model, test):
    gap = gap_from_scores(pair_probabilities(model, test.blocks), test.assigned_idx)
    return roc_auc_score(test.impostor.astype(int), gap)


def test_separable_signal_is_learned():
    rng = np.random.default_rng(0)
    train = [_synthetic_trial(f"g{i}", rng) for i in range(4)]
    X, y, _ = training_rows(train, held_out="none")
    test = _synthetic_trial("test", rng, n=400)
    assert _held_out_auc(fit_model(X, y), test) > 0.9


def test_shuffled_labels_give_chance_auc_on_held_out_group():
    rng = np.random.default_rng(1)
    train = [_synthetic_trial(f"g{i}", rng, n=400) for i in range(4)]
    test = _synthetic_trial("test", rng, n=1500)
    X, y, _ = training_rows(train, held_out="test")
    aucs = [_held_out_auc(fit_model(X, np.random.default_rng(100 + s).permutation(y)), test)
            for s in range(200)]
    # A shuffled-label model has near-zero coefficients of random sign, so a single
    # repeat lands anywhere in ~[0.2, 0.9]; the mean over many repeats is what is ~0.5.
    assert abs(float(np.mean(aucs)) - 0.5) <= 0.05, np.mean(aucs)
    assert _held_out_auc(fit_model(X, y), test) > 0.9  # control: real labels do learn


def test_training_rows_exclude_held_out_group_and_labels_use_true_artist():
    rng = np.random.default_rng(2)
    trials = [_synthetic_trial(g, rng, n=50) for g in ("A", "B", "C")]
    for held in ("A", "B", "C"):
        X, y, ids = training_rows(trials, held_out=held)
        held_ids = set(next(t for t in trials if t.group == held).track_ids)
        assert not held_ids & set(ids)
        assert len(X) == len(y) == len(ids) == 2 * 50 * 2
    # Exactly one positive pair per track, at the TRUE artist (not the credited one).
    t = trials[0]
    _, y = pair_table(t.blocks, t.true_idx)
    y = y.reshape(len(t.true_idx), 2)
    assert (y.sum(axis=1) == 1).all() and (y.argmax(axis=1) == t.true_idx).all()
    assert (y.argmax(axis=1)[t.impostor] != t.assigned_idx[t.impostor]).all()


def test_threshold_uses_only_given_training_scores():
    clean = np.arange(100, dtype=float)
    thr = choose_threshold(clean, 0.05)
    assert (clean > thr).mean() <= 0.05 + 1e-9
    assert choose_threshold(clean + 1000, 0.05) == pytest.approx(thr + 1000)


# --------------------------------------------------------------------------- leakage / ID removal

def _text_loo_reference(features, assigned_ids, artist_ids):
    """Independent leave-one-out text similarity of each track to its credited artist."""
    text = features.text.toarray()
    ref = np.full(len(text), np.nan)
    for artist in set(assigned_ids):
        members = np.where(assigned_ids == artist)[0]
        if len(members) < 2:
            continue
        for i in members:
            others = text[[m for m in members if m != i]].mean(axis=0)
            denom = np.linalg.norm(text[i]) * np.linalg.norm(others)
            ref[i] = text[i] @ others / denom if denom else 0.0
    return ref


def _assigned_text_scores(features, profiles, leave_one_out):
    text_only = {"text": 1.0, "duration": 0.0, "release": 0.0, "collaboration": 0.0}
    matrix, ids = compute_score_matrix(features, profiles, text_only, leave_one_out=leave_one_out)
    assigned = features.frame["artist_id"].astype(str).to_numpy()
    cols = np.array([ids.index(a) for a in assigned])
    return matrix[np.arange(len(matrix)), cols], assigned, ids


def _assert_no_self_leakage(features, profiles, leave_one_out):
    """A track's score vs its credited artist must not include the track itself."""
    got, assigned, ids = _assigned_text_scores(features, profiles, leave_one_out)
    ref = _text_loo_reference(features, assigned, ids)
    ok = ~np.isnan(ref)
    np.testing.assert_allclose(got[ok], ref[ok], atol=1e-9,
                               err_msg="assigned score differs from the leave-one-out reference")


def _outlier_frame() -> pd.DataFrame:
    """Artist A plus one obvious outlier (tA9) that looks like artist B."""
    outlier = _row("tA9", "Soft Clouds Calm", ARTIST_A, "albA", "Calm Horizons", 430000, 2021, 4)
    return pd.concat([two_artist_frame(), pd.DataFrame([outlier])], ignore_index=True)


def test_no_self_leakage_in_assigned_score(tmp_path):
    """Fails under LW_MUTATE_LEAVE_ONE_OUT=1 (track back in its own centroid)."""
    features, profiles = _load(tmp_path, _outlier_frame())
    _assert_no_self_leakage(features, profiles, leave_one_out=not MUTATE)


def test_leakage_check_detects_the_old_bug(tmp_path):
    """Mutation test: with leave_one_out=False the leakage check must fail."""
    features, profiles = _load(tmp_path, _outlier_frame())
    with pytest.raises(AssertionError):
        _assert_no_self_leakage(features, profiles, leave_one_out=False)
    # Same symptom as the original bug: the outlier's assigned score is inflated without LOO.
    outlier = int(features.frame.index[features.frame["track_id"] == "tA9"][0])
    loo, _, _ = _assigned_text_scores(features, profiles, True)
    full, _, _ = _assigned_text_scores(features, profiles, False)
    assert loo[outlier] < full[outlier]


def _inject(frame: pd.DataFrame, track_id: str, new_id: str, true_id: str) -> pd.DataFrame:
    frame = frame.copy()
    row = frame.index[frame["track_id"] == track_id][0]
    frame.at[row, "artist_id"] = new_id
    frame.at[row, "credited_artist_ids"] = f"{new_id}|{GUEST}"
    assert true_id not in frame.at[row, "credited_artist_ids"]
    return frame


def test_removing_same_name_artist_ids_does_not_change_scores(tmp_path):
    """Interpretation of 'drop all artist-ID fields'.

    The collaborator block is built from ``credited_artist_ids``, so dropping every ID
    field would delete that block. Instead remove only the group's OWN same-name artist
    IDs (ARTIST_A / ARTIST_B) from ``credited_artist_ids`` and keep guest IDs. The
    collaborator feature already excludes the credited artist's id, so blocks and
    learned scores must be identical: the assigned/true ids are not smuggled in there.
    """
    frame = two_artist_frame()
    frame["credited_artist_ids"] = [f"{a}|{GUEST}" if i % 2 == 0 else a
                                    for i, a in enumerate(frame["artist_id"])]
    frame = _inject(frame, "tA1", ARTIST_B, ARTIST_A)
    frame = _inject(frame, "tB2", ARTIST_A, ARTIST_B)

    def strip(ids):
        return "|".join(p for p in ids.split("|") if p not in (ARTIST_A, ARTIST_B))

    stripped = frame.assign(credited_artist_ids=frame["credited_artist_ids"].map(strip))
    f1, p1 = _load(tmp_path, frame, "with.csv")
    f2, p2 = _load(tmp_path, stripped, "without.csv")
    b1, _ = compute_block_tensor(f1, p1)
    b2, _ = compute_block_tensor(f2, p2)
    assert b1[:, :, BLOCK_ORDER.index("collaboration")].any(), "guest block must stay populated"
    np.testing.assert_allclose(b1, b2, atol=1e-12)

    _, column_ids = compute_block_tensor(f1, p1)
    true_ids = [ARTIST_A] * 3 + [ARTIST_B] * 3  # before injection, in frame order
    true_idx = np.array([column_ids.index(a) for a in true_ids])
    X, y = pair_table(b1, true_idx)
    model = fit_model(X, y)
    g1 = score_tracks_learned(f1, p1, model)["score_gap"].to_numpy()
    g2 = score_tracks_learned(f2, p2, model)["score_gap"].to_numpy()
    np.testing.assert_allclose(g1, g2, atol=1e-12)
