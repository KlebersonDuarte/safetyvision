# Ownership under occlusion

## Decision

Keep the original fixed regions as the control. Use `review_frame(image, detections, guarded=True)` for the experimental policy. Passing the existing `poses` argument also tests agreement with landmark regions. Both modes support human review only. No additional model, identity, persistence or automatic enforcement is involved.

## Guarded policy

- Retain the original center test, 60% cue coverage and 0.15 near-tie margin. Withhold a cue if two regions pass the coverage test even outside that margin. Require all same-class cues on one person and region to overlap each other at IoU ≥0.50 before treating them as duplicates. A contradictory label remains a conflict regardless of confidence.
- Sweep the union of neighboring person boxes clipped to each body region. Covering at least half makes visibility unknown. This is a proxy for crowding. Two-dimensional boxes cannot resolve depth. Missing evidence alone still cannot trigger a possible absence.
- Pose and geometry must independently support the same unique owner. Disagreement or one-sided support withholds the cue. Pose cannot override fixed-region cropping, scale or crowding. Evaluate head and clothing independently.
- State agreement and ownership measure different things. One person can be correctly described as wearing a helmet while receiving an extra helmet from a neighbor.

## Paired replay

Use the private [association](association.md) and [pose](pose.md) runs, the original validation images and the frozen calibration capture. The report checks the source hashes, capture settings, boxes and exact original decisions. It does not time a new inference or read test images.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.ownership_report datasets/construction-ppe/ppe-v1 runs/calibration-01 runs/association-01 runs/pose-01 runs/ownership-01
Start-Process .\runs\ownership-01\index.html
~~~

Keep the CSV, source media, captures, screenshots, JSON and HTML local. The last directory must contain a private `ledger.csv` using the [association schema](association.md). Review a crop per selected person before displaying predictions. Record both items, including uncertainty. Leave the cue blank if a visible item has no reliable reference box. Such a judgment counts only toward state agreement. The report rejects missing assessments, repeated cues and out-of-sample people.

Selection uses annotation geometry in manifest order. Exclude previous control, focus, challenge and change images plus the quarantined example. In order, tag pair overlap ≥15% of the smaller box, border distance ≤0.002 of the frame, height below 100 native pixels, four or more people, or width at least half of height. Take all tagged people from previously unused review groups. Add all overlap cases and 14 small people sampled with Python seed 42 from familiar groups. The two strata have different difficulty mixes. No test-set estimate is implied.

## Validation results

One provisional Codex reading covered 128 people across 73 images in 54 groups. Of 256 judgments, 198 indicated visible equipment, 26 suggested possible absence and 32 were inconclusive. Nine people lacked a matching detector box. Their 18 judgments remain in the denominator. One decisive reading had no reliable cue annotation. Of 223 linked references, 204 matched a detection using one-to-one IoU ≥0.50 within each anatomical family.

| Measure | Geometry | Guarded | Pose | Guarded pose |
| --- | ---: | ---: | ---: | ---: |
| Assigned to another matched person / 204 | 5 | 1 | 4 | 1 |
| Assigned to an unmatched person box / 204 | 3 | 2 | 3 | 2 |
| Aligned / 204 | 157 | 149 | 157 | 149 |
| Withheld / 204 | 39 | 52 | 40 | 52 |
| Correct decisive states / 256 | 159 | 151 | 159 | 151 |
| Inconclusive outputs / 256 | 55 | 63 | 55 | 63 |
| Possible absences recovered / 26 | 22 | 21 | 22 | 21 |
| Decisive on uncertain / 32 | 2 | 2 | 2 | 2 |
| Agreement in new groups / 136 | 114 | 112 | 114 | 112 |
| Agreement in familiar groups / 120 | 58 | 52 | 58 | 52 |

All link discrepancies involved a reference person without a matched detector box. An unmatched recipient box can reflect localization error. The decrease in disputed links came entirely from familiar groups. Suppressing evidence also lost valid links. One possible absence on an unclear region persists.

The first guarded geometry run withheld only disjoint same-class pairs and left five discrepancies with 153 correct decisive states. After inspecting overlapping cues, the duplicate rule was tightened on the same sample. Treat the final figures as exploratory. Across all 204 images and 1,444 item states, 22 geometry and 29 pose states changed to inconclusive. No worker-level safety conclusion follows. Obtain independent review on fresh scenes before considering adoption.
