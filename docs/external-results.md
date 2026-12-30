# External clothing assessment · CHVG v1

**Result — failed clothing recall.** This assessment follows [the protocol frozen at 0e2fbab](external-protocol.md). It covers high-visibility clothing only. The provisional reference states are a prediction-blind Codex reading. A second human assessment is still needed. No application, checkpoint or threshold changed.

## Scope and integrity

[CHVG v1](https://figshare.com/articles/dataset/CHVG_Dataset/19625166/1) by Md. Ferdous and Sk. Md. Masudul Ahsan, 2022. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per the published item. [Related paper](https://doi.org/10.7717/peerj-cs.999). The local study used crops, diagnostic overlays and separate provisional clothing labels. No source media, individual labels, archives or predictions are distributed.

The verified ZIP contains 1,699 JPEG/XML pairs at 640 × 640. In the registered 1,329-image filename family, selection considered 49 candidates and rejected one near-duplicate within the sample. No screened candidate matched the prior corpus under the exact byte or perceptual checks. The 48 selected images contain 153 annotated people. The source includes watermarked, staged, distorted and tightly cropped imagery, partial annotations and repeated subjects in composites. Counts refer to annotated instances. Image screening cannot guarantee independence from pretraining or establish representativeness of live cameras.

All 153 instances were reviewed before inference. After recording the provisional readings, the link review assigned 69 source vest boxes to unambiguous equipped people. A pre-inference center check caught two transposed link indices, corrected before freezing the final links. No source no_vest class exists. The private sample, readings, final links and capture have separate SHA-256 checks. One PyTorch CUDA prediction per image on RTX 3060, with YOLO26s PPE at 960 and threshold 0.25. Both policies received identical predictions.

## Alert results

| Metric | Both policies | Criterion | Outcome |
|---|---:|---:|---|
| Possible absence recall | 11/45 (24.44%) | ≥ 70% | Fail |
| Evaluable flag precision | 11/12 (91.67%) | ≥ 80% | Pass |
| False flags per 100 equipped | 1/72 × 100 = 1.39 | ≤ 5 | Pass |

There were 15 possible absence flags. Twelve had evaluable matches, one involved an unclear reference and two were on unmatched detections. Precision applies only to the twelve. The small support limits interpretation.

| Reference | Detected clothing | Possible absence | Inconclusive | No evidence | Unmatched person |
|---|---:|---:|---:|---:|---:|
| Visible clothing (72) | 31 | 1 | 10 | 1 | 29 |
| Possible absence (45) | 0 | 11 | 5 | 2 | 27 |
| Unclear (36) | 2 | 1 | 1 | 3 | 29 |

The current policy returned 16 inconclusive and six no-evidence states for the 68 matched people. The detector produced 83 person boxes in total. Of the 85 unmatched references, 31 were in images without any predicted person, 19 had no overlapping person, 31 had overlap below 0.50 and four lost a one-to-one match.

Of the 34 missed possible absences, 27 involved unmatched people (10 without a person detection in the image, eight without overlap and nine below the IoU threshold). The other seven involved three cropped regions, two without qualifying evidence, one low-visibility region and one ambiguous owner. Even perfect alerts on all 18 matched possible absences would reach only 40% end-to-end recall with these person matches.

## Ownership comparison

| Policy | Aligned | Wrong person | Unmatched recipient | Withheld | Correct decisive states |
|---|---:|---:|---:|---:|---:|
| Current | 31 | 1 | 0 | 15 | 42/153 |
| Vest only | 29 | 1 | 0 | 17 | 41/153 |

Of 69 linked cues, 47 matched and 22 were missed. Another 84 people had no linked source cue. The variant changed two evidence sets and one person state. It withheld two aligned links, retained the wrong link and left the alerts unchanged. The variant remains offline. A second pixel-coordinate calculation reproduced the matched people, true, false, unclear and unmatched alerts and assigned cue counts. Both calculations use the same provisional labels.

The next development question is person localization, including partial people and mismatched box conventions. Use development scenes for changes. This external sample is now consumed. Any subsequent confirmation needs new independent data.

## Reproduction

Run from the repository root. The archive is available as [Figshare file 34858290](https://ndownloader.figshare.com/files/34858290). Save as `datasets/external-ppe/chvg.zip`. The sample command needs the original verified 1,000-image corpus, local OpenCV and a new output directory. It creates a deterministic sample and blind sheets.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -W error tests/test_external_review.py
.\.venv\Scripts\python.exe -m scripts.external_sample runs/external-reproduction
```

To reproduce the recorded metrics use the local locked folder containing sample.json, readings.json, links.json and gpu.json. No GPU or model is needed for replay. A fresh checkout intentionally omits these private artifacts.

```powershell
.\.venv\Scripts\python.exe -m scripts.external_review runs/external-01
```

The capture used the runtime Docker image with networking disabled, read-only dataset and model mounts at their repository paths, and an output directory mounted at /review. The command was `python -m scripts.external_review /review --capture`. It requires the locked inputs and an absent gpu.json. Replay accepts only the exact registered capture. Independent human readings require a separate study with their own provenance.
