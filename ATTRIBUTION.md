# Attribution, licences and provenance

This folder is the Challenge 3.10 (SPM Tip Degradation Detection) submission for the
3rd Machine Learning for Microscopy Hackathon (December 2026). All work was done during
the hackathon; no pre-hackathon material, private data or pre-trained model is used.

## Official challenge materials (not redistributed here)

- Participant package `challenge_3_10_participants_gated_only`: digital twin simulator
  (`code/simulator/`), evaluation harness and baseline (`code/evaluation/`), gated
  `.afmr` scans and manifests. The package's own terms apply; this repository does not
  redistribute any of its data or code trees except as noted below.
- `detector.py` in this folder is a self-contained adaptation of functions from the
  official `code/evaluation/baseline.py` (`apparent_log_radius`, `RiseTracker`,
  `level_image`, `erode_rows`, `cone_sphere_kernel`, `cap_profile`, `opening_1d`,
  `upsample`, `combine_channels`) — same mathematical definitions, rewritten/trimmed for
  this submission. Attribution: Challenge 3.10 participant package (Mohtadin Hashemi,
  Auburn University, 2026). The package did not ship a separate LICENSE file; this
  attribution is given for provenance and the official terms govern those functions.
- `synth_gen.py` imports the official `simulator` package (surfaces, tips, twin) at
  runtime from the participant package; synthetic scans are generated with it.

## Datasets referenced by the challenge

- `afMLevel-data` (Heath-AFM-Lab), CC-BY-4.0 — experimental AFM scans used inside the
  official participant package (validation/test mixes). Not redistributed here.
- SimuScan v0.1.0 surfaces — as distributed in the official participant package.

## Our code and models

- `detector_v6.py` (final Detector), `online_feats.py`, `online_levels.py`,
  `stream_features.py`, `featlib_synth.py`, `featlib_levels.py`, `models/*.joblib`,
  training/analysis scripts in this folder and `training/` — original work of this team,
  released under the MIT License (see `LICENSE`), except the adapted official functions
  noted above.
- Python libraries: numpy, scipy, pandas, scikit-learn, joblib (see `requirements.txt`);
  matplotlib for figures only.

## Figures

`figures/*.png` are produced by `make_figures_310.py` from public validation predictions.
