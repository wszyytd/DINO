import pytest
import numpy as np
from PIL import Image

import audit_multicar_v2_clean as audit


RULE = dict(
    min_pixels=dict(probe=6000, orbit=6000, descent=4800),
    min_fill=0.55,
    min_clean_fraction=0.65,
    max_clean_gap_deg=65,
)


def obs(raw, confirmed, status, clean, *, fill=0.65):
    return dict(
        raw_quality=dict(
            visible_pixels=raw,
            touches_boundary=False,
            projected_in_frame_ratio=1,
            mask_fill_ratio=fill,
        ),
        quality=dict(confirmed_pixels=confirmed, eligible=clean),
        visibility=dict(status=status),
        azimuth=2,
        elevation=60,
    )


def test_counterfactual_keeps_visibility_fill_and_restore_controls():
    row = dict(
        state_id="cross_low_probe_000",
        stage="cross_ref",
        objects={
            "A": obs(6500, 6200, "passed", True),
            "B": obs(5200, 4800, "passed", False),
            "C": obs(5900, 3100, "rejected", False),
            "D": obs(6100, 0, "inconclusive", False),
            "E": obs(7000, 6500, "passed", False, fill=0.54),
            "F": obs(6500, 5800, "passed", False),
        },
    )
    results = audit.groups([row], RULE)
    assert [v[0]["reasons"] for v in results.values()] == [
        [],
        ["raw_px", "confirmed_px"],
        ["rejected", "raw_px", "confirmed_px"],
        ["inconclusive", "confirmed_px"],
        ["fill"],
        ["confirmed_px"],
    ]
    assert audit.min_median(results["cross_ref", "D"], "unknown") == "—"
    row["objects"]["C"]["quality"]["eligible"] = True
    with pytest.raises(ValueError, match="replay differs"):
        audit.groups([row], RULE)


def test_high_probe_and_coverage():
    objects = {"B": obs(4900, 4800, "passed", True)}
    row = dict(state_id="high_probe_000", stage="high_probe", objects=objects)
    assert not audit.groups([row], RULE)["high_probe", "B"][0]["reasons"]
    pilot = dict(min_high_clean_per_car=3)
    hits = [dict(azimuth=a, elevation=e) for a, e in [(0, 75), (60, 55), (120, 54)]]
    assert not audit.coverage(hits, "high_probe", 8, RULE, pilot)
    assert not audit.coverage(hits, "orbit", 3, RULE, pilot)
    assert audit.coverage(hits, "descent", 4, RULE, pilot)
    assert audit.coverage(hits, "cross_ref", 9, RULE, pilot)


def test_rgb_comparison_replays_stored_controls_in_capture_order(tmp_path, capsys):
    mask = np.zeros((64, 64), bool)
    mask[12:52, 12:52] = True
    empty = np.zeros((*mask.shape, 3), dtype=np.uint8)
    full = empty.copy()
    full[mask] = 80
    restored = full.copy()
    restored[mask] += 22
    cfg = dict(
        min_background_pixels=30,
        max_control_p95=15,
        delta_floor=10,
        max_unconfirmed_fraction=0.2,
        noise_filter="box3_on_unstable_controls",
    )
    assets = {}
    for k, a in (
        ("raw_mask", mask.astype("uint8") * 255),
        ("full", full),
        ("restored", restored),
        ("empty", empty),
    ):
        path = tmp_path / (k + ".png")
        Image.fromarray(a).save(path)
        assets[k] = dict(path=path.name, sha256=audit.sha256(path))
    _, qa = audit.visibility(full, empty, restored, empty, mask, cfg)
    assert qa["status"] == "inconclusive"
    qa["restore_iou"] = 1.0
    item = dict(
        raw_mask=assets["raw_mask"],
        visibility=qa,
        comparison=dict(
            empty=assets["empty"], restored=assets["restored"], empty_repeat=assets["empty"]
        ),
    )
    row = dict(
        state_id="station",
        median=assets["full"],
        objects=dict(B=dict(item, control_frames=[[32]]), A=dict(item, control_frames=[[11]])),
    )
    audit.rgb_comparisons(tmp_path, [row], ["station"], cfg)
    result = capsys.readouterr().out.splitlines()
    assert result[-2].endswith("inconclusive") and result[-1].endswith("passed")
    assert result[-1].startswith("station B 22.00 0.00 22.00")
    prior = dict(row["objects"]["A"]["visibility"])
    row["objects"]["A"]["visibility"] = dict(
        prior, reason="removal or restore did not reproduce the mask and pose"
    )
    controls = list(audit.station_controls(tmp_path, row))
    assert np.array_equal(controls[-1][3], full)
    row["objects"]["A"]["visibility"] = prior

    # Use the canonical image that will actually be encoded to check a partly
    # hidden foreground. The newer occupied frame alone would certify those pixels.
    source = full.copy()
    source[12:32] = 0
    Image.fromarray(source).save(tmp_path / "source.png")
    row.update(
        stage="cross_ref", image_path="source.png", rgb_sha256=audit.sha256(tmp_path / "source.png")
    )
    for o in row["objects"].values():
        o.update(
            azimuth=0,
            elevation=30,
            quality=dict(eligible=False),
            raw_quality=dict(
                visible_pixels=int(mask.sum()),
                touches_boundary=False,
                projected_in_frame_ratio=1,
                mask_fill_ratio=0.75,
            ),
        )
    cfg_all = dict(
        v2=dict(visibility=cfg), base=dict(quality=RULE), pilot=dict(min_high_clean_per_car=3)
    )
    path = audit.replay_adjacent(tmp_path, [row], cfg_all)
    data = audit.read_json(path / "replay.json")
    a, b = data["observations"]
    assert a["visibility"]["status"] == "inconclusive"
    assert b["visibility"]["status"] == "rejected"
    assert b["confirmed_px"] == mask.sum() // 2 and not b["clean"]
    assert all(not s["meets_coverage"] for s in data["summary"])

    row["visibility_protocol"] = "adjacent_restore_v1"
    row["objects"]["A"]["occupied_control"] = assets["full"]
    row["objects"]["B"]["occupied_control"] = assets["full"]
    with pytest.raises(ValueError, match="asset mismatch"):
        list(audit.station_controls(tmp_path, row))
