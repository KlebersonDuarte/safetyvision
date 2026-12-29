# Clothing conflicts and ownership

**Exploratory development experiment.** The [internal evaluation](holdout.md) remains failed at 16/17 gates. We kept the existing model, API, operating point and person policy. No candidate was run on the consumed 105 images. The later review was informed by the failures and is separate from the prediction-blind ledger.

## What went wrong

Of 13 missed provisional clothing absences, four had opposing classes on nearly identical boxes (pair IoU 0.934–0.981). Two had ambiguous owners, two lacked qualifying evidence, two had no matched person, two were classified as equipped and one had low visibility. Neither missing evidence nor a visible helmet determines clothing status or job requirements.

On the development split, 114/691 training images and 52/204 validation images contain both classes. There are 1,104 vest and 343 no_vest boxes in training and 608 and 119 in validation. No opposite-class annotation pair overlaps at IoU ≥ 0.50. This check cannot rule out inconsistent semantics, missing labels or ownership errors.

The original detector gave seven conflicting clothing decisions across six validation scenes. Opposite boxes overlap at IoU 0.809–0.978. Four cases link to a vest annotation and three to no_vest under one-to-one clothing-family matching. Both outputs reach the same torso. A confidence winner could turn uncertainty into an unsupported flag. Keep conflicts inconclusive.

## Paired continuation

Each run starts from the pinned fine-tuned YOLO26s PPE checkpoint. Four additional epochs with the first ten modules frozen, AdamW, initial learning rate 0.0001, no warm-up, AMP, seed 42, 960 px, batch 8, two workers. Compare the last epoch in each arm. The [training configuration](https://docs.ultralytics.com/modes/train/) changes only the class weighting exponent between continuations. Ultralytics 8.4.251 with cls_pw=0.5 applied weights of 0.686, 0.833, 0.794, 1.261 and 1.425 in catalog order. This affects all five classes.

| Detector | mAP50–95 | no_vest AP50 | TP / FP / FN | Precision | Recall | Conflicts |
|---|---:|---:|---:|---:|---:|---:|
| Original | 55.13% | 49.44% | 58 / 15 / 61 | 79.45% | 48.74% | 7 |
| Uniform | 54.67% | 48.74% | 58 / 20 / 61 | 74.36% | 48.74% | 9 |
| Weighted | 55.11% | 51.82% | 59 / 20 / 60 | 74.68% | 49.58% | 10 |

Single-image CUDA predictions on 204 validation images. AP uses ranked predictions down to 0.001 with the existing 300-box cap. Fixed no_vest counts, precision and recall use score ≥ 0.25 and IoU ≥ 0.50. Conflicts count person reviews. After same-class matches, vest → no_vest and no_vest → vest substitutions were 6/17, 7/15 and 7/14 respectively. A second box on the same object can count as an extra detection without a substitution.

Training took 90.7 and 86.3 seconds respectively on an RTX 3060, excluding staging and the subsequent single-image capture. Both peaked at about 3,014 MiB of PyTorch tensor allocations during training. Trainer validation curves use the trainer's own batch pipeline. Compare checkpoints using the table above. One seed and a one-box recall difference give little evidence for switching.

## Clothing ownership

We replayed a previously examined challenge of 128 people in 73 validation images. The references are provisional. For the original detector, 105 reference clothing cues matched a prediction within the clothing family. Of the remaining 23 people, 13 lacked a reference cue and ten had an unmatched cue.

| Original model policy | Aligned | Wrong owner | Withheld | Correct decisive states / 128 | Potential absence flags across all validation images |
|---|---:|---:|---:|---:|---:|
| Current | 88 | 4 | 13 | 89 | 61 |
| Shared torso | 88 | 4 | 13 | 89 | 61 |
| Center check | 88 | 1 | 16 | 89 | 60 |
| Vest only | 88 | 1 | 16 | 89 | 61 |
| Existing full guard | 83 | 0 | 22 | 84 | 60 |

- Shared torso abstains if a second torso also contains a cue center and covers at least 60% of its box.
- Center check addresses multiple same-class cues with any pair below 0.50 IoU on one person. Keep only a unique positive cue containing the torso center. Otherwise abstain. Three incorrect links became withheld. One link to an unmatched person box persisted.
- Vest only restricts that rule to positive decisions. We added it after seeing the center check suppress one possible absence with a matched negative annotation. Across validation it changed one equipped decision to inconclusive and preserved every existing negative decision. The center rules were designed after inspecting development errors, so this sample cannot confirm generalization.
- The full guard includes crowding and stricter ownership checks. Zero observed wrong links came at the cost of five aligned cues.

All three detectors with current geometry recovered 11/12 provisional clothing absences in the challenge. The uniform and weighted runs produced 87 correct decisive states each, with one and two flags on uncertain references respectively, compared with zero for the original. The vest-only variant left both at 87 and withheld three wrong links each. A withheld cue does not recover a missed person. Evaluate any proposed change on fresh, independently reviewed scenes, including crowds and occlusions. Do not infer compliance or initiate worker actions.

## Reproduce locally

Use the existing verified local dataset, private development ledger and pinned checkpoint. The original captures are under runs/torso-02. The comparison validates the training recipe, hashes and split, reuses recorded ranked AP and recomputes fixed-point and ownership metrics. The private operator review is never an input.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -W error tests/test_torso_comparison.py
.\.venv\Scripts\python.exe -m scripts.torso_comparison runs/torso-02
```

For a fresh GPU comparison use a new output directory. The Docker build needs the cached dependency layers or access to the package registries. Only development pairs and the pinned model are mounted for offline execution.

```powershell
$ppe=(Resolve-Path datasets/construction-ppe/ppe-v1).Path
$base=(Resolve-Path runs/tuning-02/pair/yolo26s/fit/weights/best.pt).Path
$out=(New-Item -ItemType Directory -Path runs/torso-repeat -ErrorAction Stop).FullName
docker build --target runtime -q -t safetyvision:torso-review .
if($LASTEXITCODE){exit 1}
foreach($arm in 'original','uniform','weighted'){
  docker run --rm --network none --gpus all --read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,size=1800m --shm-size=2g `
    -v "${ppe}/manifest.jsonl:/ppe/manifest.jsonl:ro" `
    -v "${ppe}/images/train:/ppe/images/train:ro" `
    -v "${ppe}/labels/train:/ppe/labels/train:ro" `
    -v "${ppe}/images/val:/ppe/images/val:ro" `
    -v "${ppe}/labels/val:/ppe/labels/val:ro" `
    -v "${base}:/base/best.pt:ro" `
    -v "${out}:/results" `
    safetyvision:torso-review python -m scripts.torso_training $arm
  if($LASTEXITCODE){exit 1}
}
.\.venv\Scripts\python.exe -m scripts.torso_comparison $out
```

The local outputs include run.json, validation.json, training curves, comparison.json and comparison.png. Keep all captures, media, ledgers and checkpoints out of Git.
