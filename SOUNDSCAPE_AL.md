# Real soundscape adaptation — checkpoint 1

## Audit

- `src/al.py` simulates labeling by revealing existing focal-recording targets. It has no oracle or unlabeled soundscape pool. Keep it as a controlled simulation baseline.
- `src/preprocess.py` reads at most 60 s and selects the three loudest windows. This is suitable for the old focal model but misses events in field soundscapes. The new pool runner uses all consecutive 5-second windows, same 32 kHz / 128 x 313 log-mel representation and normalization.
- `results/soundscape_sanity.csv` and the README show teacher/student agreement, not target-domain accuracy. The attached handover reports 24,459 focal recordings and 8,444 unlabeled soundscapes; verify actual file counts from the mounted Kaggle release. Preserve the existing focal split and never train on the hidden test soundscapes.
- `src/engine.py` and `src/distill.py` hardcode CUDA and batch size 64. Later adaptation should start with batch 8 on RTX 2050 and use early validation, mixed precision and gradient accumulation as needed.
- The repository's notebook named `06_soundscape_and_web_export.ipynb` contains compression cells and git pushes rather than a complete soundscape workflow. Do not rerun these cells blindly.
- Keep the deployed MobileNetV3 ONNX and fixture logits unchanged until the candidate model passes evaluation and regenerated browser parity tests.

## Run a clean benchmark

Use the existing requirements and an environment where torch, timm, librosa, soundfile and numpy are available. On Kaggle, attach the competition dataset and a private copy of `baseline_best.pt`; on Colab, mount the existing Drive project and unzip the Kaggle data. Do not expose credentials or copy data/model weights to Git. Use a persistent output directory when possible.

```bash
git clone -b feat/real-soundscape-active-learning https://github.com/jeevithrao/ML_AL_MC.git
cd ML_AL_MC
python -m unittest discover -s tests -p 'test_soundscape*.py' -v
python src/soundscape_pool.py --pool /kaggle/input/birdclef-2024/unlabeled_soundscapes --checkpoint /PATH/TO/baseline_best.pt --out /kaggle/working/soundscape_v1 --batch 8 --limit 10
python src/soundscape_review.py --cache /kaggle/working/soundscape_v1 --out /kaggle/working/review_v1 --budget 10
```

Replace paths with real locations; for a laptop or Colab use your local or mounted equivalents. `--device cpu` is available for a smoke test. Use batch 4 if CUDA OOM occurs. Do not use the separately hidden `test_soundscapes` directory. Do not benchmark on a populated cache: the report contains fresh and cached counts separately. Inspect `run_report.json` for counts, elapsed time, failed files, and window throughput. Extrapolate fresh-window throughput to the full pool; rerun without `--limit` only after the smoke test. `--limit 10` is for benchmarking, not a training subsample. Results are written one recording at a time, with source stamps and checkpoint/config hashes. Rerun the same command to resume; if the checkpoint changes use a new output directory. Kaggle working storage may be ephemeral, so save outputs before ending the session.

## Outputs and guardrails

- `manifest.json`: ordered species codes and inference config.
- `predictions/*.npz`: recording-relative path, starts, RMS, full sigmoid vector for every window. These are scores, not observed labels.
- `run_report.json`: detected/processed/cached recordings, windows, failures, timing. A nonzero exit indicates at least one failed file; inspect and retry.
- `window_candidates.csv`: all processed windows, tentative positives at >=0.9 score, review-needed and near-silent states. The threshold is provisional and not calibrated on soundscapes. No unlabeled species is declared a verified negative.
- `review_queue.csv`: high binary entropy (top five species), one window per recording, round-robin by predicted species. This is a heuristic acquisition queue, not a core-set embedding method and not actual annotation. Empty verified-species/source fields are for independent review.

## Next checkpoint

Benchmark the real pool, then integrate BirdNET or another independent model using explicit scientific-name/taxonomy mapping to the 182 species (unmapped species abstain), align its intervals with our 5 s windows, and compare model outputs. Human-confirmed labels, when available, must remain distinguishable from weak/pseudo-labels. Build a recording-grouped, independently verified soundscape evaluation set before claiming target-domain improvements; otherwise report agreement and coverage only. Use confidence-weighted and masked BCE on selected pseudo-labels rather than treating all missing detections as true negatives; compare against a matched no-pseudo-label control and a random acquisition strategy. Retrain/distill and export FP32 ONNX only after evaluation, including recalculated fixture logits and parity checks. Neither real audio inference nor training has been validated in this repository checkpoint yet.
