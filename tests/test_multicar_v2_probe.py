import json
from unittest.mock import patch

import numpy as np
import pytest

import capture_multicar_v2 as cli
from dinoexp.v2_probe import component_trials, session
from dinoexp.v2_queries import check_query, outcome
from dinoexp.v2_render_checks import paint_response, visibility

CONFIG = json.loads(cli.CONFIG.read_text(encoding="utf-8"))


def test_partial_occluder_and_clear_car():
    shape = (120, 150, 3)
    full = np.full(shape, 160, np.uint8)
    empty = full.copy()
    mask = np.zeros(shape[:2], bool)
    mask[40:80, 40:80] = True
    empty[mask] = 40
    retained, info = visibility(full, empty, full, empty, mask, CONFIG["visibility"])
    assert info["status"] == "passed" and np.array_equal(retained, mask)
    empty[40:65, 40:80] = full[40:65, 40:80]
    retained, info = visibility(full, empty, full, empty, mask, CONFIG["visibility"])
    assert info["status"] == "rejected" and not retained[40:65, 40:80].any()
    retained, info = visibility(full, empty, full - 30, empty, mask, CONFIG["visibility"])
    assert info["status"] == "inconclusive" and not retained.any()


def test_empty_or_drifting_background_cannot_certify():
    a = np.zeros((64, 64, 3), np.uint8)
    for mask in (np.zeros((64, 64), bool), np.ones((64, 64), bool)):
        assert visibility(a, a, a, a, mask, CONFIG["visibility"])[1]["status"] == "inconclusive"
    mask[0:40] = False
    assert (
        visibility(a, a + 90, a, a + 90, mask, CONFIG["visibility"])[1]["status"] == "inconclusive"
    )


def test_two_colors_white_control_and_geometric_alignment():
    white = np.full((80, 90, 3), 200, np.uint8)
    mask = np.zeros((80, 90), bool)
    mask[5:65, 5:65] = True
    red, blue = white.copy(), white.copy()
    red[mask] = [210, 35, 35]
    blue[mask] = [36, 42, 200]

    def score(r, b, w=white, m=mask):
        return paint_response(
            dict(white=(white, mask), white_repeat=(w, mask), red=(r, m), blue=(b, m)),
            CONFIG["resource_probe"],
        )["status"]

    assert score(red, blue) == "verified"
    assert score(white, white) == "no_measured_response"
    assert score(red, white) == "unverified"
    assert score(red, blue, red) == "unverified"
    assert score(red, blue, m=np.roll(mask, 8, axis=1)) == "unverified"


def test_failed_sensor_start_restores_session(tmp_path):
    from unittest.mock import MagicMock

    world = MagicMock()
    cfg = {"fixed_delta": 0.05, "weather": {}}
    with (
        patch("dinoexp.v2_probe.spawn_sensors", side_effect=ValueError("camera")),
        pytest.raises(ValueError, match="camera"),
    ):
        with session(None, world, cfg, tmp_path):
            pytest.fail("capture should not run")
    assert world.apply_settings.call_count == 2 and world.set_weather.call_count == 2
    assert json.loads((tmp_path / "cleanup.json").read_text())["cleanup_errors"] == []


def test_plan_gate_and_no_full_cli():
    assert [s["cars"] for s in cli.plan(CONFIG)["pilot"]] == [4, 6]
    with pytest.raises(SystemExit):
        cli.main(["--stage", "capture"])


def test_pair_sheet_skips_unrelated_models(tmp_path):
    rows = cli.family_comparisons(
        tmp_path,
        {
            "blueprints": [
                dict(id=id)
                for id in (
                    "vehicle.dodge.charger",
                    "vehicle.dodgecop.charger",
                    "vehicle.mini.cooper",
                )
            ]
        },
        CONFIG["resource_probe"],
    )
    assert len(rows) == 1 and rows[0]["comparison"] is None
    assert rows[0]["status"] == "pending_visual_review"
    assert component_trials(
        {"decal": dict(modifiable=True, choices=["x", "y"], value="x")}, ["decal"]
    ) == {"decal": ["y"]}


def test_presence_ambiguity_and_abstention():
    bank = list("ABCD")
    q = dict(
        kind="cross_ref",
        reference_instance_uid="A",
        presence_truth="present",
        identifiability="unique",
    )
    assert outcome(q, bank, "INSUFFICIENT") == "deferred"
    assert outcome(q, bank, "ABSENT") == "false_absent"
    assert outcome(q, bank, "A") == "correct_identity"
    absent = dict(q, kind="target_absent", reference_instance_uid="X", presence_truth="absent")
    assert outcome(absent, bank, "A") == "false_accept"
    assert outcome(absent, bank, "ABSENT") == "correct_rejection"
    ambiguous = dict(
        absent,
        identifiability="ambiguous",
        plausible_answers=["A", "ABSENT"],
        review_reason="same visible tail",
    )
    assert outcome(ambiguous, bank, "ABSENT") == "unsupported_decision"
    assert outcome(ambiguous, bank, "INSUFFICIENT") == "justified_abstention"
    assert outcome(dict(q, identifiability="pending_review"), bank, "A") == "unscored"
    with pytest.raises(ValueError):
        check_query(dict(absent, reference_instance_uid="B"), bank)


def test_inventory_uses_only_read_calls(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    client, world = MagicMock(), MagicMock()
    client.get_available_maps.return_value = ["/Game/Maps/Town10HD_Opt", "/Game/Maps/Other"]
    world.get_map.return_value.name = "Town10HD_Opt"
    world.get_blueprint_library.return_value.filter.return_value = [
        SimpleNamespace(id="vehicle.test")
    ]
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace())
    monkeypatch.setattr("capture.connect", lambda *_: (client, world, ["0.10.0", "0.10.0"]))
    folder = tmp_path / "inventory"
    cli.main(["--stage", "inventory", "--output", str(folder)])
    assert len(json.loads((folder / "inventory.json").read_text())["maps"]) == 2
    assert not world.tick.called and not world.spawn_actor.called and not client.load_world.called


def test_live_probe_fail_closed_on_busy_world(monkeypatch, tmp_path):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    client, world = MagicMock(), MagicMock()
    client.get_available_maps.return_value = ["Town10HD_Opt"]
    world.get_map.return_value.name = "Town10HD_Opt"
    world.get_settings.return_value.synchronous_mode = True
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace())
    monkeypatch.setattr("capture.connect", lambda *_: (client, world, ["0.10.0", "0.10.0"]))
    monkeypatch.setattr(cli, "capture_lock", lambda *_: nullcontext())
    folder = tmp_path / "busy"
    with pytest.raises(RuntimeError, match="idle session"):
        cli.main(["--stage", "probe", "--output", str(folder)])
    assert not world.apply_settings.called and not world.try_spawn_actor.called
    assert json.loads((folder / "resources.json").read_text())["status"] == "incomplete"
