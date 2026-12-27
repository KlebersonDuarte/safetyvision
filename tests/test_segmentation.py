import numpy as np
import pytest
from PIL import Image

from safetyvision.association import Detection, review_frame
from safetyvision.segmentation import screen
from scripts.segmentation_report import changes, load_masks, reviewed

SIZE = (300, 360)
PERSON = (50, 20, 250, 340)
HEAD = (60, 35, 105, 90)
SECOND = (170, 35, 230, 90)


def scene():
    return Image.fromarray(np.random.default_rng(28).integers(0, 256, SIZE[::-1], dtype=np.uint8))


def instance(box=PERSON):
    mask = np.zeros(SIZE[::-1], dtype=bool)
    x, y, r, b = box
    mask[y:b, x:r] = True
    return box, mask


def test_remove_extra_helmet_but_keep_supported_link():
    items = [
        Detection("person", 0.9, PERSON),
        Detection("helmet", 0.9, HEAD),
        Detection("helmet", 0.95, SECOND),
    ]
    box, mask = instance()
    mask[:100, :130] = False
    result = review_frame(scene(), items, instances=[(box, mask), instance((40, 30, 120, 200))])
    check = result["reviews"][0]["helmet"]
    assert check["state"] == "detected"
    assert check["evidence_ids"] == [2]
    assert check["mask_rejections"] == {1: "weak_mask_support"}
    assert result["unassigned_ids"] == check["withheld_ids"] == [1]
    assert result["counts"]["flagged_people"] == 0


def test_competitor_veto_does_not_create_or_transfer_alert():
    items = [Detection("person", 0.9, PERSON), Detection("no_helmet", 0.9, HEAD)]
    result = review_frame(scene(), items, instances=[instance(), instance((40, 30, 120, 200))])
    review = result["reviews"][0]
    assert review["helmet"]["state"] == "inconclusive"
    assert review["helmet"]["mask_rejections"] == {1: "competing_mask"}
    assert review["high_visibility_clothing"]["state"] == "not_detected"
    assert result["counts"]["possible_missing_items"] == 0
    assert result["unassigned_ids"] == [1]


def test_empty_or_ambiguous_pairs_keep_original_geometry():
    items = [Detection("person", 0.9, PERSON), Detection("helmet", 0.9, HEAD)]
    for instances in ([], [instance(), instance()]):
        result = review_frame(scene(), items, instances=instances)
        assert not result["masks"]["matches"]
        assert result["reviews"][0]["helmet"]["evidence_ids"] == [1]
    items.append(Detection("no_helmet", 0.95, HEAD))
    check = review_frame(scene(), items, instances=[instance()])["reviews"][0]["helmet"]
    assert check["reason_code"] == "conflicting_evidence"


@pytest.mark.parametrize(
    "mask", [np.ones((300, 360), bool), np.zeros((360, 300), bool), np.ones((360, 300), np.uint8)]
)
def test_reject_malformed_or_empty_mask(mask):
    with pytest.raises(ValueError, match="mask"):
        review_frame(scene(), [], instances=[(PERSON, mask)])


def test_support_limits_and_incompatible_options():
    assert screen(0, [0.50]) is None
    assert screen(0, [0.49]) == "weak_mask_support"
    assert screen(0, [0.7, 0.6]) == "competing_mask"
    with pytest.raises(ValueError):
        screen(0, [float("nan")])
    with pytest.raises(ValueError):
        review_frame(scene(), [], instances=[], guarded=True)


def test_review_does_not_relabel_original_or_create_owner(tmp_path):
    entry = dict(
        row=1, person=0, item="helmet", expected="inconclusive", visibility="unknown", cue=None
    )
    path = tmp_path / "review.csv"
    header = "row,person,item,expected\n"
    line = "1,0,helmet,detected\n"
    path.write_text(header + line)
    updated, focus = reviewed([entry], path)
    assert updated == focus
    assert updated[0]["expected"] == "detected" and updated[0]["cue"] is None
    assert entry["expected"] == "inconclusive"
    for rows in ("", line * 2, "2,0,helmet,detected\n"):
        path.write_text(header + rows)
        with pytest.raises(ValueError):
            reviewed([entry], path)


def test_mask_round_trip_uses_exact_width_and_mask_count(tmp_path):
    path = tmp_path / "pixels.npy"
    _, mask = instance()
    np.save(path, np.packbits(mask[None], axis=2))
    assert np.array_equal(load_masks(path, [PERSON], SIZE)[0][1], mask)
    with pytest.raises(ValueError):
        load_masks(path, [], SIZE)


def test_report_counts_link_loss_even_when_state_is_unchanged():
    items = [
        Detection("person", 0.9, PERSON),
        Detection("helmet", 0.9, HEAD),
        Detection("helmet", 0.95, SECOND),
    ]
    box, mask = instance()
    mask[:100, :130] = False
    original = review_frame(scene(), items)
    candidate = review_frame(scene(), items, instances=[(box, mask)])
    frames = {7: dict(geometry=original, segment=candidate)}
    entries, stats = changes(frames)
    assert len(entries) == 1 and stats["state_changes"] == 0 and stats["weak_mask_support"] == 1
    candidate["reviews"][0]["helmet"]["evidence_ids"].append(99)
    with pytest.raises(ValueError, match="promoted"):
        changes(frames)
