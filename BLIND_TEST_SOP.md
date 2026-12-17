# Blind-test SOP — Challenge 3.10 (detector_v6)

The organizer (Mohtadin Hashemi) posted on Slack #challenge-3-10 (2026-12-16 06:30 CST):
the blind-test package `challenge_3_10_participants_blind_test.zip` (~420 MB) was not
online yet and would be released on the afternoon of Dec 16 US time (≈ early morning
Dec 17 Beijing time). It contains the 50 hidden test `.afmr` scans (opaque random hex IDs),
`code/evaluation/blind_submit.py`, `starter/quickstart_blind_test.ipynb` and
`BLIND_TEST_README.md`. We must:

1. stream the 50 blind scans with `detector_v6:Detector`;
2. write `predictions.csv` with the official `blind_submit.py` (`--tau 0.9752239588496892`);
3. **send `predictions.csv` to the organizer** (he wrote: "Please send me your predictions
   when you have the results for the blind test"), together with a minimal environment
   description and an example command — he will re-run our code in his environment and
   check that the predictions match ("transferable outputs").

## 0. Environment (one-time)

The participant package's pinned runtime (`setup_env`) does **not** include pandas,
scikit-learn or joblib. Use an isolated venv with pinned versions (recommended):

```bash
python -m venv .venv-sub
.venv-sub/bin/python -m pip install -r requirements.txt     # Linux/macOS
.venv-sub\Scripts\python -m pip install -r requirements.txt  # Windows
```

(or install `pandas==3.1.1 scikit-learn==1.9.1 joblib==1.6.0 threadpoolctl==3.8.0` into
the official runtime; keep its numpy/scipy). Check: `python -c "import numpy, scipy, pandas, sklearn, joblib"`.

## 1. Download and extract (new empty directory)

```bash
# download challenge_3_10_participants_blind_test.zip from the link posted by the organizer
mkdir -p blind_test && cd blind_test
unzip ../challenge_3_10_participants_blind_test.zip   # follow BLIND_TEST_README.md inside
```

## 2. Smoke test (1 scan, ~30-50 s)

```bash
cd <blind-package-root>      # folder containing code/evaluation/blind_submit.py and data/blind_test/
PYTHONPATH="<path-to-this-submission>" \
python code/evaluation/blind_submit.py \
  --detector detector_v6:Detector \
  --manifest data/blind_test/manifest.json --scans data/blind_test \
  --out blind_smoke.csv --tau 0.9752239588496892 --limit 1
```

Note: `blind_submit.py` defaults to `--tau 0.5`; you MUST pass `--tau 0.9752239588496892`
(equivalently 0.975224). With 0.5 the detector over-triggers on clean scans.

## 3. Full run (50 scans)

`blind_submit.py` is serial. To use 3-4 cores safely, run the sharded helper in this
folder (it calls the official script per shard and merges rows in manifest order):

```bash
cd <blind-package-root>
python "<path-to-this-submission>/run_blind_sharded.py" \
  --blind-submit code/evaluation/blind_submit.py \
  --detector detector_v6:Detector \
  --manifest data/blind_test/manifest.json --scans data/blind_test \
  --out predictions.csv --tau 0.9752239588496892 --shards 3
```

Serial alternative (25-40 min): `PYTHONPATH=<submission> python code/evaluation/blind_submit.py
--detector detector_v6:Detector --manifest data/blind_test/manifest.json --scans data/blind_test
--out predictions.csv --tau 0.9752239588496892`.

## 4. Validate `predictions.csv` before sending

- 50 data rows (+1 header) and 12 columns: `scan_id, file, sha256, degraded, predicted_class,
  onset_line, p_deg_max, p_class_0, p_class_1, p_class_2, p_class_3, p_class_4`.
- `scan_id`, `file`, `sha256` exactly match `data/blind_test/manifest.json` (same order).
- `degraded` ∈ {0,1}; `onset_line` = -1 when degraded=0, else in [103,1023];
  `predicted_class` ∈ 0..4; `p_class_*` sum to 1 (±1e-4); `p_deg_max` in [0,1].
- Sanity: flagged fraction should be near the validation behaviour (~65% of scans
  flagged in val: 26 valid + 2 premature + 1 false alarm of 50 = 29/50; expect ~25-35/50),
  and class distribution should not collapse to a single class.
- Save the CSV, the shard manifests/CSVs, the run command and environment versions.

## 5. Send to the organizer

- Channel: Slack #challenge-3-10; email: hashemi@auburn.edu (see BLIND_TEST_README.md;
  attach `predictions.csv` or a public link).
- Include: (a) `predictions.csv`; (b) minimal environment: Python 3.12, `pip install -r
  requirements.txt` (numpy 2.3.5, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1,
  joblib 1.6.0); (c) example command (step 2/3 above); (d) note the submission folder /
  commit URL; (e) a one-line summary of predicted class distribution and flagged count.
- After sending: log the timestamp and what was sent; do not edit predictions afterwards.

## 6. Fallback if the package is not released before submission

Document honestly in the write-up: "the blind-test package was not released before the
submission deadline; we report public validation results and the streaming pipeline is
reproducible on the provided gated val split with the command in the README."
