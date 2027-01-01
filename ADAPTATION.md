# CP4 — matched-control, weak-supervision fine-tuning

Code ready; actual training blocked until the CP2 benchmark and real CP1/CP3 outputs exist. No new scores or trained model are claimed. The independent BirdNET is a weak-label oracle, not an expert annotator. Actual active learning requires asking an independent annotator for selected ambiguous recordings; the current CP4 uses high-confidence consensus for adaptation. The original focal active-learning simulation remains a separate experiment.

## Requirements

- Original `baseline_best.pt`, exact 182-class order (`results/classes.json`).
- Focal mel bank (the consolidated `mels_all.npy` aligned with `results/chunk_index.csv`). Restore the original archive and consolidate if needed. Use the repository's `data_prep.consolidate` with explicit paths:

```bash
PYTHONPATH=src python -c "import pandas as pd; from data_prep import consolidate; print(consolidate(pd.read_csv('results/chunk_index.csv'), mel_dir='/PATH/mels', out='/PATH/mels_all.npy'))"
```

On Windows PowerShell set `$env:PYTHONPATH='src'` before the Python command. Do not regenerate or shuffle the focal index. The script checks array shape, split names and recording leakage, but the original matching order must be preserved. Do not modify the soundscapes after CP1/CP3.

- Real CP3 `consensus_report.json`, `labels/` from the same checkpoint and soundscape pool. Ensure pool is the real `unlabeled_soundscapes` directory; hidden test remains untouched.

## First experiment

```bash
python src/adapt_soundscapes.py --pool /PATH/unlabeled_soundscapes --consensus /PATH/consensus_v1 --checkpoint /PATH/baseline_best.pt --focal-mels /PATH/mels_all.npy --out /PATH/adaptation_r1 --round 1 --budget 2048 --batch 8 --epochs 2 --steps 300 --lr 0.0001 --weak-weight 0.2
```

Defaults are conservative initial engineering choices, not tuned values. Start with a smaller smoke test (`--budget 32 --steps 2 --epochs 1 --batch 2` and a different output directory), then scale according to CP2 measured throughput. AMP, separate backward passes and modest batch size are intended for 4 GB VRAM but not yet verified. If OOM, try batch 4/2 **in a new output directory**. GPU or CPU (`--device cpu`) can be selected; real CPU training may be slow. Save output to persistent storage. `--resume` resumes an interrupted epoch-boundary checkpoint if configuration, selected labels and source fingerprints match. Mid-epoch progress is not saved.

## Experiment design

- Baseline: original teacher, untouched.
- Control: same starting weights, focal supervised BCE only.
- Adapted: matching starting weights, focal batches, optimizer, focal step counts and nominal hyperparameters; add confidence-weighted masked weak positive BCE with multiplier 0.2. The additional forward pass may change batch-normalization statistics and stochastic dropout state; this is not a compute-matched control. Uncertain classes are not trained as negatives. No standalone positive-only training.
- Weak sample acquisition: one bucket per least-common positive class among candidates, round-robin, higher confidence first within a bucket, cap four windows per recording. This is a diversity heuristic, not embedding core-set or true oracle-driven active learning. Optional `--strategy random` allows a matched-budget random weak-label control in a separate run.
- Baseline/control/adapted are evaluated on the original focal validation set using macro ROC-AUC; test rows are never evaluated or used for adaptation. Best checkpoint for each arm is selected by focal validation only. This is a retention check, not proof of field soundscape improvement. We need an independently annotated soundscape holdout before model promotion; report agreement and coverage separately from accuracy.

## Outputs

`config.json`, `selection.json`, `control_best.pt`, `adapted_best.pt`, respective resumable last checkpoints, and `adaptation_report.json` with learning curves, AUC, counts, and timings. No app changes. Unknown positives remain unknown, and no fabricated labels enter supervised training.

## Next round

Only after real validation, explicitly choose an adapted candidate (do not overwrite baseline). Rerun CP1 with the candidate checkpoint in a new cache, regenerate CP3 using the same fixed BirdNET run and a new consensus output directory, then run CP4 with that checkpoint, `--round 2`, a fresh adaptation directory, and the corresponding consensus. CP4 rejects teacher hash/class mismatch. Reusing the same BirdNET CSV is fine if the dataset has not changed. Compare to a new matched control from the same starting teacher, cap label budgets and stop if the focal retention or independent target-domain validation degrades. Repeated labels are not necessarily new human annotations; track them explicitly by recording/window. No automatic loop runs indefinitely or silently promotes a model.

## Tests

`python -m unittest discover -s tests -p 'test_adapt_soundscapes.py' -v`

Synthetic inventory, label mask and deterministic selection tests run with NumPy. The PyTorch masked-loss gradient check runs when torch is installed. No real model training was performed in the initial CPU-only development workspace.
