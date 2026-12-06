import csv
import gzip
from dataclasses import asdict

import pytest

from dinoexp.evidence_world_report import build_report, prefix_audit, summarize
from dinoexp.online_stopping_rules import Gate

GATE = Gate("C", 0.85, 0, 60, 0.55, 45)


def episodes():
    a, b, audit = [], [], []
    for method in ("geometry_cross", "wm_2step"):
        for gallery in ("present3", "absent3", "present4"):
            for layout in range(24):
                row = dict(
                    scene="scene_01",
                    query="012B",
                    gallery=gallery,
                    layout=layout,
                    method=method,
                    meters=45.0,
                    crosses=0,
                )
                if gallery == "absent3":
                    a.append(dict(row, kind="shortlist", outcome="pending_absent"))
                    b.append(dict(row, kind="absent", outcome="correct_absent"))
                elif layout == 0:
                    a.append(dict(row, kind="shortlist", outcome="wrong_shortlist"))
                    b.append(dict(row, kind="absent", outcome="false_absent"))
                    prefix = [[0], [0, 4], [0]] + ([[0]] if gallery == "present4" else [])
                    audit.append(
                        dict(
                            row,
                            prefix=prefix,
                            scores=[0.3] * len(prefix),
                            gaps=[28.0] * len(prefix),
                            replay_decision="absent",
                        )
                    )
                elif layout == 1:
                    a.append(dict(row, kind="continue", outcome="continue", meters=300.0))
                    b.append(dict(row, kind="continue", outcome="continue", meters=300.0))
                else:
                    a.append(dict(row, kind="shortlist", outcome="correct_deliver"))
                    b.append(dict(row, kind="confirm", outcome="correct_deliver"))
    return a, b, audit


def test_all_episode_denominators_and_paired_layouts():
    a, b, _ = episodes()
    mini, old = {"012B"}, {("scene_01", "012B")}
    rows = summarize(a, "A", mini, old)
    present = next(r for r in rows if r["group"] == "Mini35" and r["gallery"] == "present3")
    assert present["correct_rate"] == 22 / 24
    assert present["retention"] == 22 / 23
    assert present["nonempty_rate"] == 23 / 24
    assert present["capped_m"] == (22 * 45 + 2 * 300) / 24
    assert present["actual_m"] == (23 * 45 + 300) / 24
    assert present["correct_confirm_n"] == 0
    absent = next(r for r in rows if r["gallery"] == "absent3")
    assert absent["retention"] is None
    assert absent["false_confirm_rate"] == 0
    assert absent["pending_absent_n"] == 24
    b_rows = summarize(b, "B", mini, old)
    unique = next(r for r in b_rows if r["group"] == "old14" and r["gallery"] == "present4")
    assert unique["correct_confirm_rate"] == 22 / 24 and unique["false_absent_rate"] == 1 / 24
    with pytest.raises(ValueError, match="different evaluation cases"):
        summarize(a[:-1], "A", mini, old)
    with pytest.raises(ValueError, match="duplicate episode"):
        summarize([*a, a[0]], "A", mini, old)
    with pytest.raises(ValueError, match="terminal"):
        summarize(a, "B", mini, old)


def test_audit_checks_every_false_absence_and_recomputes_gate():
    _, b, audit = episodes()
    _, result = prefix_audit(b, audit, GATE)
    assert all(r["matched_methods"] == 2 and r["arrivals_n"] == 1 for r in result)
    assert len(result) == 4
    with pytest.raises(ValueError, match="do not match"):
        prefix_audit(b, audit[:-1], GATE)
    with pytest.raises(ValueError, match="different evidence"):
        prefix_audit(b, [dict(audit[0], scores=[0.4] * 3), *audit[1:]], GATE)
    # Fully consistent evidence across methods can still disagree with C.
    with pytest.raises(ValueError, match="disagrees with frozen rule"):
        prefix_audit(b, [dict(r, gaps=[90.0] * len(r["gaps"])) for r in audit], GATE)


def test_report_writes_auditable_tables_and_empty_audit_header(tmp_path):
    a, b, _ = episodes()
    b = [
        dict(r, kind="continue", outcome="continue") if r["outcome"] == "false_absent" else r
        for r in b
    ]
    build_report(tmp_path, a, b, [], [], {"012B"}, {("scene_01", "012B")}, {"gate": asdict(GATE)})
    expected = {
        "episodes_task_a.tsv.gz",
        "episodes_task_b.tsv.gz",
        "report.md",
        "summary_task_a.tsv",
        "summary_task_b.tsv",
        "false_absent_prefix_audit.tsv",
    }
    assert {p.name for p in tmp_path.iterdir()} == expected
    with gzip.open(tmp_path / "episodes_task_b.tsv.gz", "rt", encoding="utf8") as f:
        assert len(list(csv.DictReader(f, delimiter="\t"))) == len(b)
    assert (
        (tmp_path / "false_absent_prefix_audit.tsv")
        .read_text()
        .splitlines()[0]
        .startswith("mode\t")
    )
    report = (tmp_path / "report.md").read_text(encoding="utf8")
    assert all(text in report for text in ("Mini35", "old14", "84.47", "196.21", "0 次误报"))
