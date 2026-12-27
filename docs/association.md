# Person-level PPE review

This offline experiment uses the frozen [torso ROI comparison](torso-review.md). The full 960 prediction remains the control. The comparison includes additional crop detections to measure their impact. No training, camera, identity tracking or automated enforcement is involved.

## Rebuild the local report

From the project root, use the original validation manifest, local captures and two private review ledgers. SHA-256 checks bind this report to the saved prediction files. Float differences across runs require a separate provenance review before a new experiment. No GPU is needed to replay.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.association_report datasets/construction-ppe/ppe-v1 runs/calibration-01 runs/roi-01 runs/association-01
Start-Process .\runs\association-01\index.html
.\.venv\Scripts\python.exe -m pytest -q -W error
~~~

Place focus.csv and controls.csv under the output directory. Each has a header of row,person,item,cue,state,visibility in that order. Use an existing validation row, zero-based reference indices for person and cue, and leave cue blank if no reference exists. Use helmet or high_visibility_clothing for item and sufficient, insufficient or unknown for visibility. Use the four states below. Reference judgments may disagree with the dataset class. Preserve the source files. Never reuse an image across the two ledgers. Never include actual media or review records in a commit.

## Decision policy

The reusable review_frame function accepts a Pillow image and Detection objects in original-pixel xyxy coordinates. Input indices are frame-local IDs. It rejects invalid geometry, classes, scores and cutoffs. A people-only frame omits assessments and counts. A valid PPE frame with no detections has zero counts. Callers must treat a failed decode or inference as a failure.

1. Apply the raw score cutoff inclusively (0.25 here). Estimate regions spanning the person's width and 0–32% of height for the head or 10–74% for the torso.
2. Require the cue center inside its region and at least 60% of the cue area covered. Rank by coverage. Withhold candidates within 0.15 of the best eligible score as ambiguous. A weak position without a qualifying owner is inconclusive for the affected region. Off-region items stay unassigned. Geometry is a heuristic. A carried item near a head may still look worn.
3. Check the region and candidate boxes for a boundary within one pixel or a native short side below 16 px. Mark these insufficient. Coverage of at least half the region by another person means unknown visibility. This proxy cannot establish depth order or detect all obstruction by structures.
4. For eligible evidence, thumbnail grayscale patches to fit 64 × 64. Flag low contrast below 20 levels between percentiles 5 and 95, or low detail below 3 mean absolute adjacent-pixel levels on both axes. These screens cannot establish visibility by themselves. Their values are exploratory and versioned in body-regions-v1.
5. Conflicts, unresolved ownership, unreliable location, known inadequate visibility or evidence with unknown visibility yield **inconclusive**. A usable positive cue yields **detected**. Explicit usable absence evidence yields **potentially_missing** for human review. No cue without a known problem yields **not_detected**.
6. Preserve reasons, withheld IDs and unassigned detections. Count each flagged person once per frame, each possibly missing item separately. A missed person is a detection error. Never turn it into an assessment or a negative count.

See [relative position and intersection features for PPE](https://link.springer.com/article/10.1007/s40747-023-01028-0). The numerical choices here are local experimental settings.

## Validation

Greedily match people one-to-one at IoU ≥ 0.50. Match cues separately within head and torso families, independent of positive or negative class. This separates a class swap from an ownership error. A linked reference cue assigned to the wrong detected person counts as wrong_owner. Unmatched or withheld cues do not demonstrate correct ownership. Score the four-state assessment separately, counting missed people in the denominator and missed absence totals.

| Full 960, 204 frames | Detected | Potentially missing | Not detected | Inconclusive |
| --- | ---: | ---: | ---: | ---: |
| Helmet | 356 | 118 | 94 | 154 |
| Clothing | 527 | 61 | 67 | 67 |

Of 722 person detections, 697 matched and 25 were unmatched. Another 51 reference people were missed. These are frame-local counts. They do not estimate unique workers or violations. Full-image abstentions include 34 ownership disputes and 13 evidence conflicts. Both image-quality thresholds were exercised by synthetic tests but did not trigger on this validation run.

Six provisional clothing judgments cover five known difficult images. The separate controls cover both items for 26 people in different scene groups. Codex reviewed person crops without predicted overlays for the controls. These labels have no independent human verification. Both methods agreed on 32/52 control states, with ten assessments unavailable due to five missed people. Of five expected possible absences, one was missed. Three of 19 uncertain references received a decisive response. Only 31 control associations per mode had a matched reference cue assigned to its matched person. No wrong owner was observed among those evaluable pairs. The remaining cases need further evidence.

The ROI comparison introduced a false clothing flag on a disputed scene. Keep the full control and review crops manually. A larger independently labeled evaluation including ownership, unusual poses and occlusion is needed before using these heuristics beyond exploratory review.
