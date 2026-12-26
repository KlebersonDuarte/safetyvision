# From a bounding box to a training example

Open [annotation-lab.html](annotation-lab.html) locally in a browser. It is a self-contained illustration with no model, camera, network requests or saved inputs. The class selector changes the example scene. An absent item needs visible evidence. If the head is hidden, omit both head labels.

## Draw and check

1. Choose **Helmet**, then **Try drawing**. Drag from the upper left of the shell to the lower right of the brim. The four numeric inputs are a keyboard alternative.
2. Turn on **Show reference**. The dashed box is the target. IoU is the intersection area divided by the union area. A perfect fit gives 1. Reset and change only the left edge from 80 to 100 to get 0.75.
3. Read the five fields in order. A 400 × 250 image with edges (80, 30) and (160, 70) has center (120, 50), width 80 and height 40. Dividing horizontal values by 400 and vertical values by 250 gives the row below.

```text
1 0.3000 0.2000 0.2000 0.1600
```

One line describes one object. The local IDs are 0 person, 1 helmet, 2 vest, 3 no_helmet and 4 no_vest. Do not add confidence to a training label. Keep visibility notes and person associations outside the five fields.

## Transform both image and annotation

Reset before each trial. Mirror changes x to 1 − x. Brightness keeps all geometry. Scaling to 90% gives 360 × 225 pixels inside the original canvas. Integer padding adds 20 pixels on the left and 12 on top. The new center is (128, 57), so the new row is **1 0.3200 0.2280 0.1800 0.1440**.

The Python exercise uses deterministic per-row randomness from seed, epoch and row ID. Each training image has a 50% chance of mirroring, a brightness factor in [0.85, 1.15] and a 25% chance of shrinking to 85–100% with neutral padding. These are conservative practice settings. No automatic crops or vertical flips are applied. The goal is to test geometry without erasing head or torso evidence. No augmentation benefit has been measured.

## Local practice on the frozen dataset

Prepare [v1](dataset.md) first. In a separate ignored directory, save your manual work as manual.json before looking at the reference labels. The example below illustrates the schema with synthetic coordinates. Replace the row ID and coordinates with your own observations from training. Each canvas must contain the entire image with no padding or cropping. Use a common canvas for one batch and select similar aspect ratios.

```json
{
  "canvas": [400, 250],
  "images": [
    {
      "row_id": 443,
      "people": [
        {"person": [44, 30, 196, 250], "head": [1, 80, 30, 160, 70], "torso": [2, 62, 113, 178, 250]}
      ]
    }
  ]
}
```

A person uses four pixel edges. A visible head or torso begins with its class ID followed by its edges. Use null for an unresolved region. An empty people list encodes a person-free exercise. This person-centered format does not represent loose gear. Do not replace original training labels with these exercise files.

```powershell
$base = "datasets/construction-ppe"
python -m scripts.annotation_lab "$base/ppe-v1" "$base/practice-v1/manual.json" "$base/practice-v1/run-02" --seed 42
```

Use Python 3.13 in the project environment. The destination must be new and outside the frozen dataset. The script checks manifest and training-pair hashes, rejects non-training IDs and processes one frame at a time. It exports manual rows by manifest ID and a comparison report. The matching pass takes same-class pairs by descending IoU at a minimum of 0.50, using each box once. This is annotation agreement on a practice subset, never detector accuracy.

The exercise generated 357 mirrored and 174 scaled views across 691 training images at seed 42, epoch 0. The operations can overlap. No augmented image was persisted. Keep this policy separate from Ultralytics training defaults to avoid applying transforms twice.
