# Artist Name Disambiguation

An exploratory study of a focused question: **can metadata alone identify
misattributed tracks among same-name artists?** Different artists sometimes share
an exact name (two "WITCH", three "Funhouse"), and tracks occasionally get
credited to the wrong one. This project builds a transparent, metadata-only
pipeline that scores how well each track fits each same-name artist, reframes
those scores as a bipartite **track ↔ artist graph**, flags mismatches as
**review candidates**, and then **evaluates honestly whether the approach
works.**

Short version of the finding: **metadata alone catches single mislabeled tracks,
but not mislabeled whole albums.** When individual tracks are planted under the
wrong artist, the tool separates them from correct tracks with ROC AUC around
0.92 across six groups (0.5 = no signal). When a whole album is moved, AUC drops
to about 0.6, close to chance, and recall at 5% false positives falls to 18%.
Real misattributions often move whole releases, so this is the main limitation.
See *Evaluation & findings* and *Robustness checks*. (An earlier version of this project
reported the opposite; that was due to bugs in the evaluation, documented honestly
below.) It is a *review-candidate* tool with a tunable precision/recall
trade-off, not an auto-corrector, and it is not pitched as a replacement for
Spotify's audio+metadata system (see *Background*).

> The tool's output is a **review signal, not proof** — a flagged track means
> "worth a human look," not "confirmed wrong." Analysis uses **metadata only**
> (names, durations, albums, collaborators) — never audio.

## Background

Informed by Spotify Research, *Which Witch? Artist name disambiguation and
catalog curation using audio and metadata* (Regan, Hristova, Beguerisse Díaz;
ISMIR 2023):
https://research.atspotify.com/2023/11/which-witch-artist-name-disambiguation-and-catalog-curation-using-audio-and-metadata

Spotify combines audio embeddings with metadata in a model trained on historical
corrections, and reports that audio dominates the misattribution signal while
metadata contributes comparatively little. This project deliberately takes the
metadata-only, audio-free path — partly to respect Spotify's API terms, partly to
see how far transparent metadata can go on its own. The answer, once the
evaluation was done correctly, is: far enough to catch stray single-track
mislabels, but not whole-album ones (see *Evaluation & findings*).

## Demo

![Interactive graph demo](docs/Demo_v1.gif)

<!--
To record this GIF:
1. Run `streamlit run app.py` and open it in your browser.
2. Record a ~10-15s clip: pick a group, show the agreement rate, pan/zoom the
   graph, toggle "review candidates only", click a track to inspect its scores.
3. Save it as docs/Demo_v1.gif (a screen recorder like ScreenToGif or the macOS
   screen recorder exported to GIF works well; keep it under ~5 MB).
The docs/ folder is tracked, so commit the GIF and this image will render.
-->

## Data and credentials (read first)

- **No catalog data is included in this repo.** The `data/` directory is
  git-ignored. You regenerate it yourself from the Spotify Web API.
- Spotify API credentials live in a git-ignored `.env` file and are never
  committed. Create one in the project's parent directory:

  ```
  SPOTIFY_CLIENT_ID=your_client_id
  SPOTIFY_CLIENT_SECRET=your_client_secret
  ```

- Only Spotify **metadata** is stored, for identity/catalog analysis. Do not add
  audio to this project. Keeping catalog data out of version control respects
  Spotify's API terms on storing and redistributing their data.

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+.

## Generate data (ingestion)

Ingestion is keyed on verified Spotify **artist IDs**, since display names are
not unique. Produces one CSV per same-name group at `data/spotify_tracks_<name>.csv`.

```bash
# Discover the exact-name artist IDs for a name (no ingestion)
python -m src.ingestion.ingestion --discover "WITCH"

# Ingest every exact-name artist returned for a display name
python -m src.ingestion.ingestion --artist-name "WITCH"

# Or ingest from the manually verified list in data/same_name_artists.json
python -m src.ingestion.ingestion --use-verified-config
```

A group is **analyzable only if its CSV has ≥ 2 distinct artist IDs** (a single
artist has nothing to compare against).

## Run the analysis

### Interactive app (recommended)

```bash
streamlit run app.py
```

Opens in your browser. Pick a same-name group, see the **agreement rate**,
explore the interactive graph (pan / zoom / hover), filter to **review
candidates**, and click a track to inspect its per-artist scores. Big dots are
artists; small dots are tracks (red = review candidate, green = agrees).

### Command line

```bash
# Graph-based agreement report + review candidates
python -m src.analysis.outliers data/spotify_tracks_WITCH.csv --graph

# Also print the original threshold-based flags for comparison
python -m src.analysis.outliers data/spotify_tracks_WITCH.csv --graph --compare

# Original threshold mode (default, no --graph)
python -m src.analysis.outliers data/spotify_tracks_WITCH.csv
```

## How it works

| Stage | File | What it does |
|-------|------|--------------|
| Ingestion | `src/ingestion/ingestion.py` | Pull catalog metadata from Spotify, keyed by artist ID |
| Data seam | `src/analysis/data_source.py` | Single load point (CSV today, swappable for a database later) |
| Features | `src/analysis/features.py` | Interpretable metadata blocks (numeric, album, text, collaborators), leakage-aware |
| Profiles | `src/analysis/profiles.py` | Per-artist centroids and summary stats |
| Scoring | `src/analysis/scoring.py` | Track-vs-artist compatibility; full score matrix |
| Graph | `src/analysis/graph.py` | Bipartite track↔artist graph + agreement metric |
| MST method | `src/analysis/mst.py` | Pairwise + minimum-spanning-tree outlier splitter |
| CLI | `src/analysis/outliers.py` | Threshold mode (default) and `--graph` mode |
| App | `app.py`, `src/app_core.py` | Interactive Streamlit UI |
| Evaluation | `tools/` | Labeling-sheet generator, label scorer, and synthetic-injection evaluations |

**Agreement metric:** a track "agrees" if its highest-scoring artist is the one
it is credited to; disagreements are review candidates, ranked by how much a
rival artist fit better (the score gap).

## Tests

```bash
python -m pytest tests -q -p no:importnb
```

(The `-p no:importnb` flag disables an unrelated third-party pytest plugin that
otherwise crashes collection in this environment.)

## Evaluation & findings

### Why synthetic injection instead of a hand-labeled set

Streaming platforms like Spotify already attribute catalogs correctly in the
vast majority of cases; same-name misattribution is a niche case. This project
ingests by verified artist IDs, and a MusicBrainz cross-check of 94 tracks found
no real misattributions. A hand-labeled set would therefore contain almost no
positives to measure recall on, and hand-labeling hundreds of tracks to find a
handful of errors was not practical. Synthetic injection is the workaround that
made the most sense: it plants known errors, so recall and AUC can be measured
directly. Real data is still used for what it can measure: the false-positive
rate on verified-correct tracks.

The project is evaluated with a **controlled synthetic-injection experiment**,
not just eyeballing. The idea: start from a same-name group whose tracks are all
verified-correct, deliberately relabel some tracks to the *wrong* same-name
artist (planting known misattributions, including rewriting the credited artist
ID so it mimics a real mislabel), rebuild the whole pipeline on the corrupted
labels, and measure how well the tool separates planted errors from correct
tracks. Because the planted errors are known, this gives a real
recall / false-positive / AUC read without needing a hand-labeled corpus.

### An important correction

An earlier version of this project concluded that *metadata carries essentially
no signal* for same-name disambiguation. **That conclusion was wrong — it was an
artifact of bugs in the evaluation and scoring, not a property of the data.**
Three bugs mattered:

1. **A regex bug** (`r"^(\\d{4})"` matched a literal backslash) silently turned
   the release-year feature into a constant, removing a useful signal.
2. **Self-leakage in the centroids** — each track was included in its own
   assigned artist's average, inflating its assigned-artist score so it was
   almost never flagged. Fixed with **leave-one-out** scoring (a track is scored
   against its artist's centroid computed *without* that track).
3. **Unrealistic injection** — the planted impostor kept its true artist ID in
   the credited-IDs field, leaking the right answer back in as a feature.

### Results (controlled injection, leave-one-out, flag = best-fit ≠ assigned)

| Group | Artists | Recall (before → after) | False-positive (before → after) | ROC AUC (after) | Random baseline |
|-------|:-------:|:-----------------------:|:--------------------------------:|:---------------:|:---------------:|
| WITCH | 2 | 0.5% → **84.5%** | 6.5% → 15.2% | **0.93** | 50% |
| Morphine | 3 | 17.0% → **88.5%** | 16.0% → 22.1% | **0.92** | 66.7% |
| Funhouse | 3 | 15.5% → **91.5%** | 12.6% → 22.3% | **0.92** | 66.7% |
| Northland | 4 | 26.0% → **94.0%** | 3.3% → 11.7% | **0.97** | 75% |
| RAINBOW | 2 | 64.5% → **95.0%** | 2.7% → 7.3% | **0.99** | 50% |
| Sublime | 2 | 0.0% → **72.5%** | 20.6% → 31.2% | **0.78** | 50% |

(20 trials, 10 injected tracks per trial; mean over trials. "Before" = the buggy
pipeline; "after" = with the three fixes above. The buggy pipeline did not
compute AUC. AUC std across trials is 0.01–0.05 for every group except Sublime,
where it is 0.12.)

**Finding:** with a correct evaluation, **metadata alone carries a strong signal
for single-track (track-level) misattribution**. This result is scoped to that
case: it does not carry over to whole-release misattribution (AUC about 0.6; see
*Robustness checks* below). ROC AUC of 0.92–0.99 on five of six groups (where
0.5 is no signal) means the score gap separates planted impostors from correct
tracks well, and recall sits above the random-flag baseline on every group.
Sublime is the weakest case: AUC 0.78 still shows a signal, but its 31%
false-positive rate makes argmax flagging noisy there. The earlier "metadata is useless" result was caused by evaluation bugs
suppressing the signal below random chance — a cautionary tale about trusting a
metric before auditing it.

This does **not** claim to match a production audio+metadata system (see
*Background*); it says the transparent, metadata-only approach is genuinely
useful for single-track errors, with a tunable precision/recall trade-off via the
score-gap threshold.

(The evaluation scripts live in `tools/`; run them to reproduce the numbers. Raw
per-run outputs and the hand-verified labeling data are kept out of this public
repo.)

Leave-one-out applies only to the centroids: the TF-IDF vocabulary and the
numeric scaler are still fit on all tracks, including the held-out one.

### Robustness checks

`tools/robust_eval.py` repeats the injection test on all six groups (20 trials per
setting, fixed seeds) and adds **release-level injection**: instead of single
tracks, a whole album (every track with the same `album_id`) is moved to a
different same-name artist, with credited IDs rewritten the same way. Real
misattributions usually move whole releases, so this is the more realistic test.

| Check | Result (mean ± std across 6 groups) |
|-------|-------------------------------------|
| ROC AUC, track injection (2 / 5 / 10 tracks) | 0.97 ± 0.03 / 0.95 ± 0.06 / 0.92 ± 0.07 |
| ROC AUC, release injection (1 / 2 albums) | **0.58 ± 0.26 / 0.62 ± 0.20** |
| Recall at 5% FPR, track injection (10 tracks) | 66% ± 23% |
| Recall at 5% FPR, release injection (1 album) | **18% ± 25%** |
| Leave-one-group-out threshold (5% FPR on the other five groups), track, 10 tracks | threshold ≈ 0.05 in every fold; held-out FPR 4.8% ± 3.2%, recall 66% ± 16% |
| Same, release, 1 album | held-out FPR 5.0% ± 4.8%, recall 18% ± 22% (0% on Funhouse and Sublime) |
| Block ablation, track injection | removing **text** costs the most (AUC 0.92 → 0.78); collaboration alone ≈ 0.54, duration alone ≈ 0.62 |
| Block ablation, track injection (note) | text alone (AUC 0.95) beats the full weighted score (0.92), and dropping the duration block raises AUC to 0.96, so the hand-set weights are not optimal |
| Block ablation, release injection | text alone falls to 0.49; release-year/position block alone is best (0.73) |
| Real MusicBrainz-verified tracks at gap > 0.0536 (median LOGO threshold) | 1 of 94 flagged (1.1%; Funhouse 0/37, WITCH 1/57) |

**Era-based injection.** `tools/era_eval.py` varies *which* items are moved. The
target artist is drawn first, then the impostor tracks (10) or album (1) are
chosen by distance between their release year and the target artist's median
release year: *matched* (closest, hardest), *mismatched* (farthest, easiest) or
*random*. 20 seeded trials per setting; tracks of single-track artists are
excluded; trials where a group cannot supply enough eligible items are skipped
(Funhouse and Sublime skip some). Genre-based impostors are not tested because
no genre data is ingested. Mean ± std across 6 groups:

| Injection | Era | ROC AUC | Recall at 5% FPR |
|-----------|-----|:-------:|:----------------:|
| Track, 10 | matched | 0.58 ± 0.23 | 15% ± 18% |
| Track, 10 | mismatched | 0.70 ± 0.23 | 36% ± 36% |
| Track, 10 | random | 0.91 ± 0.06 | 64% ± 17% |
| Release, 1 album | matched | 0.52 ± 0.26 | 11% ± 15% |
| Release, 1 album | mismatched | 0.68 ± 0.28 | 26% ± 33% |
| Release, 1 album | random | 0.61 ± 0.25 | 19% ± 24% |

When impostors come from the same era as the target artist, track-level AUC
falls from 0.91 to 0.58, so part of the earlier track-level signal is era
(release year and album-title text). Per-group values vary widely (track mode,
era-matched: RAINBOW 0.91, Morphine 0.86, WITCH 0.33, Funhouse 0.35). Note that
AUC below 0.5 on some groups means the moved items look *more* like the target
artist than the true one in these small groups. The per-group tables are in
the `tools/era_eval.py` output.

**Bug re-introduction check.** `tools/bug_regression_eval.py` re-creates each old
bug in turn (track injection, 10 tracks, 20 trials, same seeds as
`tools/injection_eval.py`) to confirm the fixed pipeline does not show it. The
year-regex bug is simulated inside the script; the source is unchanged.
Mean across 6 groups:

| Configuration | Recall (default rule) | FPR | ROC AUC |
|---------------|:--------------------:|:---:|:-------:|
| Current (all fixes) | 87.7% | 18.3% | 0.920 |
| Self-leakage only (no leave-one-out) | 53.9% | 10.1% | 0.796 |
| Year-regex bug only | 87.3% | 19.0% | 0.915 |
| Injection leak only (true id kept in credits) | 41.6% | 18.1% | 0.537 |
| All three bugs | 20.6% | 10.3% | 0.417 |

With all three bugs, WITCH recall is 0.5% (AUC 0.05), matching the original
failure. Self-leakage and the injection leak each cost a lot; the year-regex
bug alone costs little (AUC 0.920 → 0.915), so it was the least important of the
three.

**Headline caveat: the strong track-level result does not hold for whole-release
misattributions.** When an entire album is moved, AUC drops from about 0.92 to
about 0.6, close to chance. It falls below 0.5 on Funhouse (0.38) and Sublime
(0.17), and only RAINBOW stays high (0.97). The track-level number mostly
measures whether a moved track's album-mates still point to the true artist,
mainly through album-title text. When the whole album moves, that clue is gone.
In small groups, the moved album can also make up most of the wrong artist's
profile, so its tracks look like they fit there. Metadata-only scoring as built
here can catch stray single-track mislabels with a threshold near 0.05 that
transfers across groups. It should not be relied on to catch misattributed
releases. Full per-group tables are in the script's report output.

### Learned block weights

`tools/learned_weights_eval.py` tests an opt-in alternative to the hand-set
weights: a logistic regression (StandardScaler + LogisticRegression, default
regularisation) on the four leave-one-out block similarities, with one row per
(track, same-name artist) pair and label 1 for the track's true artist. A track's
gap is the best other artist's probability minus the credited artist's. The
evaluation is leave-one-group-out over the 6 groups: the model and the 1% / 5%
FPR thresholds are fit on injected trials of 5 groups and applied to the 6th.
**A2** fits TF-IDF and the scaler on the held-out group's own tracks without
labels (the default pipeline). **A1** fits them on the training groups only. The
default scorer is unchanged. Mean ± std over held-out groups, 20 test trials per
group:

| Setting | Variant | Weighted (default) | Text only | Learned | Recall at 5% FPR (weighted / text / learned) |
|---------|:-------:|:------------------:|:---------:|:-------:|:--------------------------------------------:|
| Track, 10 | A2 | 0.920 ± 0.070 | 0.950 ± 0.064 | **0.963 ± 0.063** | 68% / 76% / 86% |
| Track, 10 | A1 | 0.854 ± 0.105 | 0.782 ± 0.097 | **0.911 ± 0.112** | 63% / 51% / 77% |
| Release, 1 album | A2 | 0.584 ± 0.260 | 0.485 ± 0.246 | **0.655 ± 0.283** | 18% / 11% / 40% |
| Release, 1 album | A1 | 0.541 ± 0.266 | 0.457 ± 0.213 | **0.626 ± 0.251** | 32% / 34% / 48% |

Mean standardized coefficients (A2, track / release): release 2.62 / 2.53,
text 1.04 / 0.91, collaboration 0.98 / 0.53, duration 0.22 / 0.18. They are
similar in every fold.

The learned weights beat both the hand-set weights and text alone in all four
settings, and beat text alone in every held-out group in three of them (5 of 6 in
track A1). The model leans mostly on the release block, which the hand-set
weights gave only 0.15. That does not fix release-level misattributions. In
release mode the release block alone (AUC 0.73) still beats the learned
combination (0.66), and Funhouse and Sublime stay below 0.5. The 5% FPR threshold
also transfers poorly to some groups: on Sublime the learned scorer's held-out
FPR is 33% (A2) and 40% (A1). The shuffled-label control averages 0.57 (A2,
track mode) rather than exactly 0.5, with folds ranging from 0.41 to 0.69, so
fold-level differences of a few points are noise. With 6 groups and synthetic
injection, this is evidence that the hand-set weights are poorly chosen, not a
tuned production model.

### A real evaluation set (Reddit → Spotify → MusicBrainz → score)

The injection experiment is synthetic. To evaluate on *real* same-name
collisions without hand-labeling every track, there is a four-stage workflow
that keeps ground truth factual and traceable:

1. **Reddit — discovery hint only.** `tools/discover_same_name_reddit.py`
   searches a few music subreddits (via the official Reddit API, no scraping)
   for same-name confusion threads and surfaces candidate band names plus the
   source thread URL. This is **only a lead** for which names to ingest — it is
   never ground truth and never a label source.
2. **Spotify ingestion (now capturing ISRC).** Feed those names to
   `src/ingestion/ingestion.py`, which pulls each exact-name artist's catalog
   metadata keyed by artist ID and records each track's **ISRC** (an exact
   recording identity used in the next stage).
3. **MusicBrainz labeling.** `tools/musicbrainz_labels.py` derives each verdict
   from **MusicBrainz facts** — preferring the ISRC as an exact match — and
   records which MB fact produced it, writing `labels/labels_<group>.csv` and
   `labels/answer_key_<group>.csv` in the schema the scorers expect.
4. **Cross-group aggregation.** `tools/evaluate_dataset.py` pools the per-group
   confusion matrices from `tools/evaluate_labels.py` into one dataset-wide
   estimate plus a per-group breakdown.

Caveats that keep this honest:

- **Coverage is partial.** Only tracks MusicBrainz can resolve get a verdict;
  unresolved tracks are left `unsure` and **excluded** — never silently scored
  right or wrong. The numbers describe the resolvable slice of the catalog, not
  the whole catalog.
- **Reddit is a discovery hint, not evidence.** Nothing Reddit says enters a
  label; it only points at which names to look up.
- **No LLM-fabricated labels.** The only label source is a MusicBrainz fact or
  `unsure`. Labels are never invented by a model.

## What I learned / limitations

- **Audit the metric before trusting the result.** The most important lesson of
  this project: a buggy evaluation produced recall *below random chance*, which
  looked like "metadata has no signal" but was really three bugs
  (a dead regex, self-leakage in the centroids, and an unrealistic injection).
  A result that is worse than random is a red flag for a bug, not a finding.
- **Leave-one-out is essential** when scoring a point against a profile it
  contributed to; otherwise every item flatters itself.
- **Honest evaluation matters.** An even earlier "97% agreement" figure was also
  misleading — it measured self-consistency, not correctness. Controlled injection
  is a better read, but track-level injection also overstated performance:
  release-level injection is the more realistic test (see *Robustness checks*).
- **Limitations that remain:** whole-album misattributions are mostly missed
  (AUC about 0.6); evaluation covers six groups with modest catalogs;
  the false-positive rate (15–22%) means this is a *review-candidate* tool, not an
  auto-corrector; and it is not benchmarked against a production audio+metadata
  system.

## If this were taken further

- **Richer signal:** a **collaboration / relationship graph** (who produced,
  wrote, performed, or featured), ideally enriched from **MusicBrainz**, which
  maintains deep relationship data and already separates same-name artists.
- **Lower false positives:** calibrate the score-gap threshold per group, or add a
  confidence estimate so only high-certainty flags surface.
- **Audio** (on an openly licensed dataset) would be the other direction, matching
  Spotify's finding — noted as a direction, not a claim.
