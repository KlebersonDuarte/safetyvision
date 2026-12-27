import json
from pathlib import Path

import pytest

from safetyvision.association import ITEMS, assign, reconcile
from scripts.association_report import ledger
from scripts.ownership_report import difficulty, measure, split
from scripts.pose_report import write_viewer
from scripts.prepare_ppe import Box


def test_overlap_precedes_border_and_small():
    person = Box(0, 0.1, 0.2, 0.2, 0.4)
    row = dict(height=100, width=100)
    assert difficulty(row, person, [(0.15, 0.1, 0.21, 0.3)]) == "overlap"
    assert difficulty(row, person, []) == "border"


def test_reject_incomplete_or_duplicate_reviews():
    entries = [dict(row=3, person=1, item=k) for k in ITEMS]
    samples = {"new": [(3, 1, "wide")]}
    assert split(entries, samples)["new"][0]["difficulty"] == "wide"
    for bad in [entries[:1], entries * 2]:
        with pytest.raises(ValueError, match="exactly"):
            split(bad, samples)


def test_optional_unlinked_cue_is_never_scored_as_an_owner(tmp_path):
    path = tmp_path / "ledger.csv"
    path.write_text("row,person,item,cue,state,visibility\n1,0,helmet,,detected,sufficient\n")
    refs = {1: [Box(0, 0.5, 0.5, 0.5, 0.5)]}
    with pytest.raises(ValueError, match="Missing"):
        ledger(path, refs)
    entries = ledger(path, refs, allow_unlinked=True)
    output = {1: {"geometry": dict(links={}, mode="geometry", reviews=[])}}
    counts = measure(entries, output, "geometry")
    assert counts["no_reference"] == counts["missed_person_items"] == 1
    assert counts["matched_cues"] == 0


@pytest.mark.parametrize(
    "links,metric", [({1: 2}, "unmatched_box"), ({1: 2, 3: 0}, "other_person")]
)
def test_distinguish_unmatched_box_from_other_person(links, metric):
    entry = dict(
        row=1, person=4, item="helmet", expected="detected", visibility="sufficient", cue=1
    )
    reviews = [dict(person_detection_id=0, helmet=dict(evidence_ids=[2]))]
    output = {1: {"geometry": dict(links=links, mode="geometry", reviews=reviews)}}
    counts = measure([entry], output, "geometry")
    assert counts["wrong_owner"] == counts[metric] == counts["matched_cues"] == 1
    assert counts["useful"] == 0


def test_pose_cannot_break_geometry_dispute_or_switch_owner():
    from safetyvision.association import Detection

    cue = {5: Detection("helmet", 0.99, (20, 20, 40, 40))}
    hit = (0, 0, 50, 50)
    left = assign({0: hit}, cue, guarded=True)
    for other in [{1: hit}, {0: hit, 1: hit}]:
        right = assign(other, cue, guarded=True)
        for pair in [(left, right), (right, left)]:
            owned, disputed, weak = reconcile(*pair)
            assert not owned and not weak
            assert disputed == {0: [5], 1: [5]}


@pytest.mark.parametrize("name", ["pose_report", "ownership_report", "segmentation_report"])
def test_offline_template_escapes_embedded_data(tmp_path, name):
    source = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    payload = {"text": "</script><script>bad()"}
    write_viewer(source, tmp_path, payload, {}, {})
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert all(
        token not in html for token in ("__STYLE__", "__VIEWER__", "__DATA__", "<script>bad")
    )
    assert "function display()" in html
    assert json.loads((tmp_path / "summary.json").read_bytes()) == payload
