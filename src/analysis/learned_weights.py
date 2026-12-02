"""Opt-in learned combination of the per-block compatibility scores.

The default scorer (``scoring.score_tracks``) combines the four blocks with
hand-set weights and is unchanged. This module fits a logistic regression on the
block similarities instead:

* one training row per (track, same-name artist) pair; features are that pair's
  four block similarities (``scoring.BLOCK_ORDER``), leave-one-out for the
  track's credited artist;
* label 1 if that artist is the track's TRUE artist, else 0. The true artist
  is only ever used to build labels; it is never a model input;
* model = ``Pipeline(StandardScaler, LogisticRegression)`` with default
  regularisation.

A track's per-artist score is the model probability; its gap is
``max probability over the other artists - probability of the credited artist``,
the same shape as ``score_tracks``' ``score_gap``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FeatureSet
from .profiles import ArtistProfile
from .scoring import BLOCK_ORDER, compute_block_tensor


def pair_table(blocks: np.ndarray, true_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten ``blocks`` (tracks x artists x blocks) to pair rows and 0/1 labels.

    ``true_idx[i]`` is the artist column of track ``i``'s true artist. Row order is
    track-major, so ``X.reshape(n_tracks, n_artists, -1)`` recovers ``blocks``.
    """
    n_tracks, n_artists, n_blocks = blocks.shape
    X = blocks.reshape(n_tracks * n_artists, n_blocks)
    y = (np.arange(n_artists)[None, :] == np.asarray(true_idx)[:, None]).astype(int).ravel()
    return X, y


@dataclass
class TrialData:
    """Block scores of one (possibly injected) trial of one group.

    ``true_idx`` and ``impostor`` are ground truth for labels/metrics only.
    ``keep`` drops tracks that cannot be scored fairly (single-track credited artist).
    """

    group: str
    track_ids: np.ndarray
    blocks: np.ndarray
    assigned_idx: np.ndarray
    true_idx: np.ndarray
    impostor: np.ndarray
    keep: np.ndarray


def training_rows(trials: list[TrialData], held_out: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair rows (X, y, track_id per row) from every group EXCEPT ``held_out``."""
    xs, ys, ids = [], [], []
    for trial in trials:
        if trial.group == held_out:
            continue
        X, y = pair_table(trial.blocks[trial.keep], trial.true_idx[trial.keep])
        xs.append(X)
        ys.append(y)
        ids.append(np.repeat(trial.track_ids[trial.keep], trial.blocks.shape[1]))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(ids)


def make_model() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression())])


def fit_model(X: np.ndarray, y: np.ndarray) -> Pipeline:
    return make_model().fit(X, y)


def pair_probabilities(model: Pipeline, blocks: np.ndarray) -> np.ndarray:
    """Probability that each artist is the track's true artist (tracks x artists)."""
    n_tracks, n_artists, n_blocks = blocks.shape
    return model.predict_proba(blocks.reshape(-1, n_blocks))[:, 1].reshape(n_tracks, n_artists)


def gap_from_scores(scores: np.ndarray, assigned_idx: np.ndarray) -> np.ndarray:
    """best other artist's score minus the credited artist's score, per track."""
    rows = np.arange(len(scores))
    masked = scores.copy()
    masked[rows, assigned_idx] = -np.inf
    return masked.max(axis=1) - scores[rows, assigned_idx]


def choose_threshold(train_clean_gaps: np.ndarray, target_fpr: float = 0.05) -> float:
    """Gap cutoff giving ``target_fpr`` on the given (training) clean tracks."""
    return float(np.quantile(np.asarray(train_clean_gaps), 1 - target_fpr))


def coefficients(model: Pipeline) -> dict[str, dict[str, float]]:
    """Per-block coefficients: on standardized inputs (comparable) and on raw block scores."""
    scaler, lr = model.named_steps["scale"], model.named_steps["lr"]
    std = lr.coef_.ravel()
    raw = std / scaler.scale_
    return {"standardized": dict(zip(BLOCK_ORDER, map(float, std))),
            "raw": dict(zip(BLOCK_ORDER, map(float, raw)))}


def score_tracks_learned(
    features: FeatureSet,
    profiles: dict[str, ArtistProfile],
    model: Pipeline,
    leave_one_out: bool = True,
) -> pd.DataFrame:
    """Learned-scorer counterpart of ``scoring.score_tracks`` (same columns)."""
    blocks, artist_ids = compute_block_tensor(features, profiles, leave_one_out=leave_one_out)
    probs = pair_probabilities(model, blocks)
    assigned_ids = features.frame["artist_id"].astype(str).to_numpy()
    assigned_idx = np.array([artist_ids.index(a) for a in assigned_ids])
    rows = np.arange(len(probs))
    masked = probs.copy()
    masked[rows, assigned_idx] = -np.inf
    best = masked.argmax(axis=1)
    result = features.frame[["track_id", "track_name", "artist_id", "artist_name"]].copy()
    result["assigned_score"] = probs[rows, assigned_idx]
    result["best_other_score"] = masked[rows, best]
    result["best_other_artist_id"] = [artist_ids[i] for i in best]
    result["score_gap"] = result["best_other_score"] - result["assigned_score"]
    return result
