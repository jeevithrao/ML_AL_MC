# CP5 — student distillation and final evaluation

Implementation prepared. No trained candidate, real GPU benchmark, or held-out evaluation results exist yet. CP1–CP4 real runs must finish first. Do not publish a new model until evaluation and browser parity pass and the user explicitly approves the deployment.

## Distillation

The existing app expects MobileNetV3-small with 182 ordered logits and the same 128 x 313 mel normalization. Reuse the original student checkpoint, explicitly select the CP4 adapted EfficientNet-B0 checkpoint, and train the student with the existing-style sigmoid knowledge-distillation loss (T=2, alpha=0.5 by default). The separate weak loss mixes consensus-positive BCE and teacher soft targets only at accepted positive positions. No missing label is interpreted as a verified negative. Teacher weights are frozen. Use the exact CP4 training windows, not a new unlabeled pool. Input fingerprints and selected windows are checked; run CP4 and CP5 on the same mounted mel/audio data (if copied or changed, regenerate CP4 artifacts rather than bypass the check). The focal validation score selects the best checkpoint, not the hidden test. Small-batch AMP and separate backward passes are intended for 4 GB VRAM, not verified on that GPU.

```bash
python src/distill_adapted.py --adaptation /PATH/adaptation_r1 --consensus /PATH/consensus_v1 --pool /PATH/unlabeled_soundscapes --old-student /PATH/mnv3s_kd_T2_a05_best.pt --focal-mels /PATH/mels_all.npy --out /PATH/distilled_r1 --batch 8 --epochs 2 --steps 300
```

Start with a small smoke run (`--batch 2 --steps 2 --epochs 1`) in a different output directory. Use `--resume` on the same configuration for epoch-boundary resume. If out of GPU memory, choose a smaller batch in a fresh directory. Output contains `student_best.pt`, `student_last.pt`, `config.json`, and `distillation_report.json`. Do not claim improved accuracy using only the validation loss. Keep original student and teacher weights unchanged.

## Final comparison (after freezing the candidate)

```bash
python src/evaluate_candidates.py --old-teacher /PATH/baseline_best.pt --old-student /PATH/mnv3s_kd_T2_a05_best.pt --adapted-teacher /PATH/adaptation_r1/adapted_best.pt --new-student /PATH/distilled_r1/student_best.pt --focal-mels /PATH/mels_all.npy --out /PATH/final_comparison
```

This evaluates four fixed checkpoints on the unchanged focal validation and test split using macro ROC-AUC, macro AP, F1 at fixed threshold 0.5, per-class metrics and rare-species AUC (lowest quartile train positive-window counts). Only classes with explicit positives and negatives enter these macro comparisons, and the scored class counts are reported. The original clean focal score is not directly comparable to field scores or the official Kaggle benchmark. Parameter count, checkpoint file size and CPU model-forward median latency (batch 1, 2 threads by default, 10 warmups and 30 runs) are separately measured. Latency excludes spectrogram computation, file I/O and ONNX/browser runtime; CP6 will measure deployment compatibility. Do not retune on the test split after running this comparison.

## Optional real-field holdout (required before claiming field accuracy)

Reserve whole recordings **before annotation or training**, independently of our model and BirdNET. An expert/human annotator must explicitly identify which species are present and which are confidently absent within a five-second window. Leave ambiguous or unreviewed classes absent from the CSV; the evaluator masks them instead of treating them as negatives. The following example is a format illustration only, not a genuine annotation:

```csv
recording,start_s,species,label,annotator
field_example.ogg,0,compea,1,expert_id
field_example.ogg,0,commyn,0,expert_id
```

Add these flags to the final comparison command:

```bash
--field-root /PATH/heldout_field_audio --field-labels /PATH/verified_labels.csv --used-selection /PATH/adaptation_r1/selection.json
```

Repeat `--used-selection` for **every** CP4 round that trained a selected candidate. The evaluator blocks overlap by original recording path or basename with selected adaptation recordings and the focal dataset, but cannot independently verify annotator identity, relabeled duplicates under a different filename, or whether the holdout was chosen without model feedback. These remain research protocol requirements. The evaluation metric is a masked macro ROC-AUC/AP/F1 over explicitly annotated positives and negatives; if no class has both, the aggregate is null, not zero. Agreement with BirdNET is never reported as ground truth. An official hidden Kaggle test remains separate and must never be used for training.

`evaluation_report.json` contains the metrics, class support, efficiency and model fingerprints. Review the focal retention and field result plus resource footprint; no automatic deployment gate approves a model solely on clean focal AUC, agreement or speed.

## Tests

`python -m unittest discover -s tests -p 'test_distill_evaluate.py' -v`

Synthetic tests cover masked metric computation, overlapping-recording rejection, exact CP4 sample reuse and teacher-gradient detachment (the last requires PyTorch). The initial development environment lacked PyTorch and the real data, so no numerical training or real-model evaluation has been verified.
