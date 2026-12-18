# figures/ — captions and provenance

All figures were produced from the real detector / baseline / earlier v6 run outputs on the
public validation split (and the fresh synthetic holdout where stated). No organizer data
files are redistributed; only rendered figures are shipped.

| file | caption |
|---|---|
| `fig1_architecture.svg` | Method architecture: one trace/retrace row at a time enters four causal evidence channels (morphological cascade, FastStep physics branch, SynthSeq row-sequence MLP, GhostSolo double-tip expert); Fusion2 maps their shared exceedance to `p_deg(y)`; trigger-aligned classifier2 and post-scan Recon v7 run at the end of the scan. |
| `fig2_streaming_example_val029.png` | **Hero.** Validation scan `val_029` (abrupt fracture at line 185, 1 nm/px). Top: raw trace rows 130–320 with the onset line and the baseline alarm; bottom: online degradation probability `p_deg(y)` of the official baseline (τ = 0.500, alarm at line 256, latency +71) and FastStep-Fusion (τ = 0.199, alarm at line 185, latency 0). Arrays are the same ones used by the official scorer. |
| `fig3_results_panel.png` | System comparison on validation (valid detections, mean and median latency, macro-F1, radius and surface RMSE for the official baseline, earlier own detector v6 and FastStep-Fusion); per-scan latency strip plot by true class (dots = scans; missed and premature scans placed at the official `1024 − y0` penalty; bars = class medians); verification and fresh-seed holdout summary. |
| `fig4_reconstruction_and_failures.png` | (a, b) Reconstructed vs true effective tip radius for a blunting scan (`val_021`, onset 831) and a fracture scan (`val_042`, onset 340), with the official baseline. (c) Deconvolved surface vs truth on a bacteria scan (`val_040`). (d) The two validation clean scans that false-alarm: `val_001` (alarm line 168, peak 0.90 at line 474) and `val_024` (alarm line 273, peak 0.43 at line 514). |

Notes:
- `fig2` shows the timing behaviour directly: for `val_029` the FastStep-Fusion alarm
  coincides with the injected onset (latency 0 lines) while the official baseline fires 71
  lines later.
- `fig3` includes the lower-scoring cases: holdout clean false alarms 4/16, class-3 F1 0.421.
- `fig4d` shows the two validation clean false alarms at their true scale; `p_deg` can exceed
  τ well after an earlier alarm, and it can decay again.

The underlying preview data for these panels were extracted from the frozen run outputs
(`runs/v7_2_val`, `runs/v7_2_holdout`, baseline `pred_val`, v6 `v6_val`) and the public
validation manifest/truth; those arrays are not part of this repository.
