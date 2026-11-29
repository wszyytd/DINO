import importlib.util
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("requires PyTorch")

import torch

from dinoexp.evidence_memory import EvidenceMatcher
from dinoexp.multiscene_heading_replay import METHODS, compare_route, route_inputs, summarize_scores
from dinoexp.region_ab_data import sha, write_json
from run_experiment8_multiscene_heading import SCENES, VARIANT, experiment7_plan, verify_experiment7


def route_fixture():
    samples = {}
    for uid in ("A", "B"):
        for kind, angle, boundary in (
            ("first", 0., False), ("second", 175., uid == "B"),
            ("front", 4., False), ("rear", 179., False),
        ):
            key = f"{uid}_{kind}"
            samples[key] = dict(identity=uid, boundary=boundary, azimuth=angle, rgb_sha256=kind)
    def observations(kind, probe):
        return {uid: dict(sample=f"{uid}_{kind}", independent=f"{uid}_{probe}") for uid in ("A", "B")}
    return dict(id="test", scene="test", identities=["A", "B"], samples=samples, steps=[
        dict(step=0, frame="0", writes=observations("first", "front")),
        dict(step=1, frame="1", writes=observations("second", "rear")),
        dict(step=2, frame="0", writes={}),
    ])


class MultisceneHeadingTests(unittest.TestCase):
    def test_same_queries_with_skip_and_without_coverage_for_recursive_slots(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        route = route_fixture()
        write_keys, probes = route_inputs(route)
        self.assertEqual(probes, ["A_front", "B_front", "A_rear", "B_rear"])
        model = EvidenceMatcher(dim=12, heads=3).eval()
        observations = {key: (torch.randn(4, 12), torch.ones(4, dtype=torch.bool)) for key in write_keys}
        queries = {key: (torch.randn(6, 12), torch.ones(6, dtype=torch.bool)) for key in probes}
        angles = {key: s["azimuth"] for key, s in route["samples"].items()}
        rows, events = compare_route(model, route, (observations, queries), angles)
        self.assertEqual(len(rows), 12)
        self.assertEqual(list(rows[0]["scores"]["all"]), list(METHODS))
        late = next(r for r in rows if r["step"] == 2 and r["query"] == "B_rear")
        self.assertEqual(late["scores"]["all"]["keep_older"]["bank_gaps"], [4., 4.])
        self.assertEqual(late["scores"]["skip_boundary"]["keep_older"]["bank_gaps"], [4., 179.])
        recursive = late["scores"]["skip_boundary"]["recurrent"]
        self.assertIsNone(recursive["bank_gaps"])
        self.assertEqual(recursive["history_gaps"], [4., 179.])
        self.assertEqual(events[-1]["admitted"]["all"], [])
        self.assertEqual(events[-1]["banks"], events[-2]["banks"])
        stat = summarize_scores(rows)
        self.assertEqual(stat["all"]["keep_older"]["final"]["both_have_near"], 4)
        self.assertEqual(stat["skip_boundary"]["keep_older"]["final"]["both_have_near"], 2)
        self.assertIsNone(stat["all"]["recurrent"]["final"]["both_have_near"])

    def test_probe_is_from_a_different_rgb(self):
        route = route_fixture()
        route["samples"]["A_front"]["rgb_sha256"] = "first"
        with self.assertRaisesRegex(ValueError, "overlap"):
            route_inputs(route)

    def test_training_plan_requires_the_recorded_hash(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            copy, original = folder / "plan.json", folder / "original.json"
            write_json(copy, {"kind": "test"})
            original.write_text('{"kind":"test"}', encoding="utf-8")
            self.assertEqual(experiment7_plan(folder, sha(original), original), {"kind": "test"})
            write_json(copy, {"kind": "another"})
            with self.assertRaisesRegex(ValueError, "differs"):
                experiment7_plan(folder, sha(original), original)
            with self.assertRaisesRegex(ValueError, "recorded"):
                experiment7_plan(folder, "wrong", original)

    def test_checkpoint_provenance_rejects_changed_capture_split(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            plan, summary = folder / "plan.json", folder / "summary.json"
            capture = {key: ("train", "train_background") for key in (f"train_{i}" for i in range(8))}
            capture.update({key: ("val", "val_background") for key in SCENES})
            routes = []
            for scene, (split, group) in capture.items():
                route = route_fixture()
                route.update(id=scene, scene=scene, split=split, group=group)
                for sample in route["samples"].values():
                    sample["rgb_sha256"] += f"/{scene}"
                routes.append(route)
            write_json(plan, dict(kind="memory_retention_plan_v1", dataset_sha256="dataset", routes=routes))
            write_json(summary, dict(kind="memory_replay_training_v1", status="complete", crop_mode="foreground",
                                     dataset_sha256="dataset", plan_sha256=sha(plan), results={VARIANT: {}},
                                     source_checkpoints={"7": "source"}))
            (folder / VARIANT).mkdir()
            (folder / VARIANT / "last.pt").write_text("test artifact", encoding="utf-8")
            self.assertEqual(verify_experiment7(folder, plan, "dataset", capture)["status"], "complete")
            capture[sorted(SCENES)[0]] = ("val", "changed_background")
            with self.assertRaisesRegex(ValueError, "original eight"):
                verify_experiment7(folder, plan, "dataset", capture)

    def test_paired_true_angle_readout_keeps_the_formal_control(self):
        from dinoexp.multiscene_pose_readout import plan_selections, score_route
        from dinoexp.multiscene_pose_report import report, summarize

        route = route_fixture()
        writes, queries = route_inputs(route)
        torch.set_num_threads(1)
        torch.manual_seed(9)
        features = tuple({k: (torch.randn(4, 12), torch.ones(4, dtype=torch.bool)) for k in keys}
                         for keys in (writes, queries))
        pred = {k: s["azimuth"] for k, s in route["samples"].items()}
        pred["B_second"] = 1.  # A rear observation misclassified as a duplicate of the front.
        headings = [dict(sample=k, predicted_azimuth=v, role="write" if k in writes else "query",
                         **route["samples"][k]) for k, v in pred.items()]
        results = {}
        for w in ("experiment7", "epoch100"):
            model = EvidenceMatcher(dim=12, heads=3).eval()
            baseline, events = compare_route(model, route, features, pred)
            design = plan_selections(route, headings, events)
            picks = design[1][-1]["policies"]["all"]["picks"]
            i = queries.index("B_rear")
            self.assertEqual([p["sample"] for p in picks["four_pt"][i]], ["A_second", "B_first"])
            self.assertEqual([p["sample"] for p in picks["four_tt"][i]], ["A_second", "B_second"])
            rows, diff = score_route(model, route, features, design, baseline)
            self.assertLess(diff, 1e-5)
            results[w] = rows
            for row in rows[-4:]:
                self.assertEqual(row["scores"]["all"]["full_true"]["logits"],
                                 row["scores"]["all"]["four_tt"]["logits"])
        summary = summarize(results)
        stats = summary["pooled"]["all"]["four_tt"]["experiment7"]
        self.assertEqual(stats["newly_near"]["n"], 2)
        self.assertEqual(stats["first_to_final"]["n"], 4)
        self.assertEqual(summary["pooled"]["skip_boundary"]["four_tt"]["epoch100"]["near"]["n"], 2)
        self.assertIn("平衡准确率", report(summary))

    def test_balanced_accuracy_and_paired_errors(self):
        from dinoexp.multiscene_pose_report import paired

        yes = dict(decision="target", margin=1.)
        no = dict(decision="other", margin=-1.)
        reject = dict(decision="null", margin=None)
        s = paired([("A", yes, yes), ("A", no, yes), ("B", yes, reject)])
        self.assertEqual((s["gained"], s["lost"], s["net"]), (1, 1, 0))
        self.assertEqual((s["balanced_before"], s["balanced_after"]), (.75, .5))
        self.assertEqual((s["wrong_car"], s["no_match"], s["margin_delta_n"]), (0, 1, 2))
        self.assertIsNone(paired([("B", yes, yes)])["balanced_after"])

    def test_fixed_writer_crossed_readout_matches_manual_candidate_scores(self):
        from dinoexp.identity_pair_report import report
        from dinoexp.identity_pairs import CONDITIONS, add_crossed, describe, fixed_gallery_pairs, stats

        route = route_fixture()
        writes, probes = route_inputs(route)
        torch.manual_seed(17)
        torch.set_num_threads(1)
        features = tuple({k: (torch.randn(4, 12), torch.ones(4, dtype=torch.bool)) for k in keys}
                         for keys in (writes, probes))
        models = {w: EvidenceMatcher(dim=12, heads=3).eval() for w in ("experiment7", "epoch100")}
        angles = {k: s["azimuth"] for k, s in route["samples"].items()}
        rows = [dict(scene="test", query=q, car=q[0], conditions={}) for q in probes]
        for label, model in zip(("7", "100"), models.values(), strict=True):
            base, _ = compare_route(model, route, features, angles)
            final = [r for r in base if r["step"] == 2]
            for row, saved in zip(rows, final, strict=True):
                for name, (policy, _) in CONDITIONS.items():
                    s = saved["scores"][policy]["unlimited"]
                    gallery = [dict(p, gap=p["angle_gap"], boundary=route["samples"][p["sample"]]["boundary"])
                               for p in s["selected"]]
                    c = row["conditions"].setdefault(name, dict(gallery=gallery, scores={}))
                    c["scores"][f"{label}/{label}"] = describe(s["logits"])
        err = add_crossed(models, route, features, rows)
        self.assertLess(max(err.values()), 1e-5)
        w, r = models.values()
        for row in rows:
            c = row["conditions"]["clean"]
            o, mask = [torch.stack(t)[None] for t in zip(*(features[0][p["sample"]] for p in c["gallery"]), strict=True)]
            q, valid = features[1][row["query"]]
            direct = r.score(q[None], valid[None], w.update(o, mask))[0]
            expected = c["scores"]["7/100"]
            torch.testing.assert_close(direct, torch.tensor([expected[k] for k in ("A", "B", "null")]))
        self.assertEqual(len(fixed_gallery_pairs(rows)), 2)
        for row in rows:
            row.update(clean17=True, new12=True)
        groups = {g: {c: {w: stats(rows, c, w) for w in rows[0]["conditions"][c]["scores"]}}
                  for g, c in (("干净17", "clean"), ("新增12", "true"))}
        summary = dict(groups=groups, fixed_clean_pairs=fixed_gallery_pairs(rows), transitions={})
        self.assertIn("固定同一批槽", report(rows, summary, {}))
