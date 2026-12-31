# Construction-PPE · local dataset v1

**Source** — [Ultralytics Construction-PPE Dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe/), Ultralytics team, November 2026. Images and annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [model release](release.md) ships trained weights separately. No dataset images or annotations are distributed. The prepared copy retains original JPEG bytes, filters and renumbers labels, clips rounding errors and reassigns splits by reviewed scene groups. Its LICENSE.txt and NOTICE.txt travel with the prepared copy.

## Reproduce on Windows

Use the Python environment from the [README](../README.md). Run from the repository root. The checks environment includes Pillow. The optional similarity review also needs the OpenCV version from requirements/local.txt.

```powershell
$base = "datasets/construction-ppe"
New-Item -Type Directory -Force $base | Out-Null
$source = "$base/construction-ppe.zip"
if (!(Test-Path $source)) {
    curl.exe --fail --location --proto "=https" --proto-redir "=https" --output $source https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip
}
.\.venv\Scripts\python.exe scripts/prepare_ppe.py $source "$base/ppe-v1"
```

Only prepare into a new directory. The tool checks the archive SHA-256 before opening it, validates each image against the supplier manifest and decodes all pixels. Invalid classes, malformed or duplicate rows, unsafe filenames, non-finite numbers and large coordinate errors stop the run. It stages work next to the destination and never extracts arbitrary archive paths. Leave the source unchanged. A changed upstream ZIP requires a fresh audit and version.

Run verification again without rebuilding the dataset. The container needs no GPU, network access or writable dataset mount.

```powershell
docker build -t safetyvision:ppe .
$root = (Resolve-Path "$base/ppe-v1").Path
docker run --rm --network none --mount "type=bind,source=$root,target=/ppe,readonly" safetyvision:ppe python scripts/verify_ppe.py /ppe
.\.venv\Scripts\python.exe scripts/review_scenes.py $root > "$base/review.json"
```

The verifier checks the frozen manifest, file digests, group separation, class order and the actual Ultralytics image-label reader. It expects a clean image and label tree without generated training caches. Keep a pristine copy for verification. The review command ranks candidates for visual review. It never discards images or changes assignments.

## Frozen release

- Archive SHA-256 — `e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232`
- Prepared manifest SHA-256 — `137cf2de3eaa14f755bc4d368686a1a542218ae37d47d38162a7afa48a83e82d`
- Local files — data.yaml, manifest.jsonl, audit.json, attribution, images and labels. All remain under the ignored datasets directory.

| Class | Source ID | New ID | Train | Validation | Internal test | Total |
|---|---:|---:|---:|---:|---:|---:|
| person | 5 | 0 | 1,480 | 748 | 215 | 2,443 |
| helmet | 0 | 1 | 1,004 | 485 | 87 | 1,576 |
| vest | 2 | 2 | 1,104 | 608 | 104 | 1,816 |
| no_helmet | 6 | 3 | 438 | 253 | 122 | 813 |
| no_vest | 11 | 4 | 343 | 119 | 105 | 567 |
| **Boxes** | | | **4,369** | **2,213** | **633** | **7,215** |
| **Images** | | | **691** | **204** | **105** | **1,000** |

The original 12 classes cover 14,863 boxes. Of 94 boundary excursions within 0.000005 normalized units, 69 belong to retained classes. Eight training images show only excluded objects and remain as background with empty labels. One image has loose equipment without a person. A detector can find equipment without establishing that it is worn.

## Scene review and limitations

The original 800/200 split has no test set. Decoded pixel checks found no exact duplicates. Similar viewpoints remained across the original split, including three images of a site entrance. The audit used global 63-bit DCT fingerprints (Hamming distance at most 12) and local SIFT matches (at least eight votes). Both are screening heuristics. The linked scene groups in scripts/prepare_ppe.py are manual decisions keyed to zero-based rows in the pinned source manifest. Visually similar locations are grouped conservatively. Unassigned rows are singletons. The numbered validation series uses recurring positions 21 and 23 modulo 25, zero-based within that series, for part of the internal holdout.

No original validation example enters training. There are 77 original training images reassigned to validation and 32 to internal test. The latter also contains 73 original validation images. Model selection used development data only. The internal test was opened after [protocol registration](acceptance-protocol.md). It is now consumed for [this evaluation](holdout.md). Apply augmentation to training only.

Source images include collected and generated content. The manifest does not certify real versus generated provenance per image. The two filename families occur in different proportions across splits. Scene screening cannot prove site independence. This internal test cannot replace authorized independent real-camera validation. No conclusions about worker compliance or production safety follow from these counts.

## Annotation guide

Use one normalized YOLO row per visible object in the order class, center x, center y, width and height. Inspect the full frame and zoom into small objects. Mark heads and torsos separately. The vest category covers high-visibility clothing. Use no_helmet only for a visibly uncovered head and no_vest only for a visible torso lacking high-visibility clothing. Avoid assigning absence from occlusion, cropping or an empty detection. Mark ownership and visibility separately for person-level review. Keep ambiguous examples for adjudication rather than silently changing existing labels.

At a 640-pixel long side, 350 helmet and 308 no_helmet boxes have a shorter side below eight pixels. Evaluate small objects separately and compare input sizes on validation data before adopting a larger model or resolution.
