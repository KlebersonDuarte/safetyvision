# Frozen clothing check

Register before opening the next images. This check measures generalization to unused images from the same external source. It cannot establish independence of worksites, training provenance or human adjudication. The [internal acceptance failure](holdout.md) stands. No model promotion, threshold search or retry on this sample.

## Selection and review

Use the [CHVG v1 protocol](external-protocol.md) and its exact archive, ordered XML names and duplicate screen against the 1,000 prior images and every earlier selection. Require an exact prefix of the 48 consumed and 96 development records. Take the next 64 eligible images, in order, with all person instances. No replacements. Keep media, per-person labels and predictions local. Source [Ferdous and Ahsan, CHVG v1](https://figshare.com/articles/dataset/CHVG_Dataset/19625166/1), 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [related paper](https://doi.org/10.7717/peerj-cs.999).

Read person crops in scene context before inference, with all PPE boxes hidden. Use one provisional Codex reading per reference. Preserve any subsequent human review separately. Neither a missing annotation nor an empty detection is a reference absence. Do not infer job requirements.

- P means a visible high-visibility garment on that person. Include vests, shirts, jackets and coveralls with recognizable high-visibility panels or reflective strip patterns. A bright helmet, safety harness, plain saturated color or another person's clothing does not suffice.
- N means possible absence only when enough of that person's torso is visible to distinguish ordinary clothing from high-visibility gear and no such garment is visible.
- ? means unclear. Use it for ambiguous ownership, indistinct color-only evidence, inadequate detail, head-only views, heavy occlusion or insufficient torso visibility.

Freeze the frame list, reference and readings by digest before GPU inference. Mount only frame IDs, checksums, images and weights for inference. Keep all models and scoring policies from f4673f7 unchanged.

## Comparisons and decision

Run the tuned YOLO26s PPE and original YOLO26s COCO once per frame, CUDA FP32, 960 px and score ≥ 0.25. Share the full-frame detections across the [three arms](person-detectors.md). Use body-regions-v1. Control uses tuned people and equipment. Split uses COCO people and tuned equipment. Candidate uses split plus only the frozen [advisory torso rule](torso-crops.md) at 640 px. Keep the same crop batch formation. Suggestions can change only undetected clothing to present. Require identical absence flags for split and candidate, including unmatched predictions. Do not use confirm or recover as alternatives after seeing results.

- Primary endpoint is candidate possible-absence recall including missed people. Keep the [external floors](external-protocol.md) of 70% recall, 80% evaluable flag precision and at most five false flags per 100 equipped people, with ≥ 5 N and ≥ 10 P. Block any unsupported or undefined metric. All floors must pass before considering further qualification.
- Match predicted and reference people one-to-one at IoU ≥ 0.50 using the existing matcher. Report counts, missed people, flags on uncertain and unmatched people, clothing recognition among P, incorrect presence among N and all new suggestions by reference status. Compare split against control and candidate against split. No claims of improved alert performance from a presence-only rule.
- Treat new suggestions as promising only if at least one additional P is recovered and none is on N, uncertain or unmatched people. This descriptive check cannot certify a small sample. No changes to the application based on this run.
