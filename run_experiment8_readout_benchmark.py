"""Compare native Readers, frozen DINOv2 and OpenVINO vehicle Re-ID on fixed GT galleries."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from urllib.request import urlopen
import shutil

from dinoexp.readout_benchmark import (
    READERS,
    evaluate,
    make_plan,
    street_asset_audit,
    verify_assets,
)
from dinoexp.readout_scorers import OSNET_SHA256, load_osnet, score_group
from dinoexp.region_ab_data import digest_json, sha, write_json

MODEL_FILE = "osnet_ain_x1_0_vehicle_reid.onnx"
MODEL_URL = (
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/vehicle-reid-0001/"
    + MODEL_FILE
)


def prepare_model(path, download):
    if path.is_file():
        if sha(path) != OSNET_SHA256:
            raise ValueError(f"unexpected vehicle-reid-0001 SHA-256 at {path}")
        return
    if not download:
        raise FileNotFoundError(f"{path} is missing; supply --download-osnet or --osnet")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with urlopen(MODEL_URL, timeout=90) as response, staged.open("wb") as f:
            shutil.copyfileobj(response, f)
        if sha(staged) != OSNET_SHA256:
            raise ValueError("downloaded model differs from official ONNX")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def report(summary):
    lines = [
        "# 固定真值近角度原型的身份读出对照",
        "",
        "主表只在车辆中选择。另表允许原配 Reader 选择 Null。所有查询均有已知身份。",
        "改对 / 改错分别表示对应 Reader 答错后改对、答对后改错的题数。逐题 ID 见 summary.json。",
    ]
    if "scene07" in summary:
        lines.append("scene_07 的每个查询从每辆车的完整 clean 写入流中各选一张。")
    if "street17" in summary:
        lines.append("旧街景单独统计，使用 skip_boundary 的归档原型和原配 Reader 得分。")
    for cohort, modes in summary.items():
        for mode, methods in modes.items():
            lines.extend(
                [
                    "",
                    f"## {cohort} · {mode}",
                    "",
                    "| 打分器 | 逐车答对 / 题数 | 总答对 | Macro recall | 相对实验七 改对/改错 | 相对第100轮 改对/改错 |",
                    "|---|---|---:|---:|---:|---:|",
                ]
            )
            for name, r in methods.items():
                cars = "，".join(f"{car} {v['correct']}/{v['n']}" for car, v in r["by_car"].items())
                flips = [
                    f"{len(r['vs_reader'][s]['corrected'])}/{len(r['vs_reader'][s]['broken'])}"
                    for s in READERS
                ]
                lines.append(
                    f"| {name} | {cars} | {r['correct']} | {r['macro_recall']:.2%} | {flips[0]} | {flips[1]} |"
                )
            if cohort == "scene07":
                lines.extend(
                    [
                        "",
                        "| 打分器 | 警车 A 误判为普通 Charger C | 普通 Charger C 误判为警车 A |",
                        "|---|---:|---:|",
                    ]
                )
                for name, r in methods.items():
                    matrix, by_car = r["confusion"], r["by_car"]
                    lines.append(
                        f"| {name} | {matrix['A']['C']}/{by_car['A']['n']} | "
                        f"{matrix['C']['A']}/{by_car['C']['n']} |"
                    )
            columns = list(methods["experiment7"]["by_car"])
            if mode == "with_null":
                columns.append("Null")
            lines.extend(
                [
                    "",
                    "行是真实身份，列是预测身份。",
                    "",
                    "| 打分器 | 真实 | " + " | ".join(columns) + " |",
                    "|---|---|" + "---:|" * len(columns),
                ]
            )
            for name, r in methods.items():
                for car, row in r["confusion"].items():
                    lines.append(
                        f"| {name} | {car} | " + " | ".join(str(row[c]) for c in columns) + " |"
                    )
    return "\n".join(lines) + "\n"


def add_model_args(parser):
    parser.add_argument(
        "--source-run", type=Path, default=Path("out/region_sequence_mask_20261112_152736")
    )
    parser.add_argument(
        "--teacher", type=Path, default=Path("out/teacher_grid_fit_e20_retry/last.pt")
    )
    parser.add_argument("--model-repo")
    parser.add_argument("--backbone")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--osnet", type=Path, default=Path("models/vehicle-reid-0001") / MODEL_FILE)
    parser.add_argument(
        "--download-osnet",
        action="store_true",
        help="fetch and verify the official ONNX if missing",
    )


def frozen_scorers(args, reference):
    import torch
    import openvino
    from dinoexp.memory_retention_eval import frozen_runtime

    prepare_model(args.osnet, args.download_osnet)
    embed = load_osnet(args.osnet)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    runtime, source, backbone = frozen_runtime(args)
    if (source["teacher_sha256"], backbone) != (
        reference["teacher_sha256"],
        reference["backbone_sha256"],
    ):
        raise ValueError("encoder differs from archived benchmark")
    versions = dict(
        teacher_sha256=source["teacher_sha256"],
        backbone_sha256=backbone,
        osnet_sha256=OSNET_SHA256,
        openvino_version=openvino.__version__,
        torch_version=str(torch.__version__),
        reader_device=str(runtime.device),
        osnet_device="CPU",
    )
    return runtime, embed, versions


def output_folder(path, prefix):
    if path:
        path.mkdir(parents=True, exist_ok=False)
        return path
    Path("out").mkdir(exist_ok=True)
    return Path(mkdtemp(prefix=prefix, dir="out"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("both", "scene07", "street17"), default="both")
    parser.add_argument(
        "--pairs", type=Path, default=Path("out/experiment8_identity_pairs_4y_n1y28")
    )
    parser.add_argument("--street-data", type=Path)
    parser.add_argument(
        "--multicar-data", type=Path, default=Path("data/multicar_descent_orbit_v1")
    )
    parser.add_argument(
        "--audit-street-assets",
        action="store_true",
        help="save a street17 file inventory and archived Reader results; exit 2 if incomplete",
    )
    add_model_args(parser)
    parser.add_argument(
        "--plan-only", action="store_true", help="audit the fixed galleries without running models"
    )
    parser.add_argument(
        "--verify-assets",
        action="store_true",
        help="verify every selected RGB and vehicle mask in plan-only mode (always required for scoring)",
    )
    parser.add_argument("--output", type=Path, help="new directory for results or the offline plan")
    args = parser.parse_args(argv)
    if args.audit_street_assets and (
        args.cohort != "street17" or args.plan_only or args.verify_assets
    ):
        parser.error("--audit-street-assets is a separate offline mode for --cohort street17")
    groups, roots, old = make_plan(args)
    plan = dict(
        protocol="gt_identity_readout_v1",
        roots={k: v.as_posix() for k, v in roots.items()},
        cohort_sha256=digest_json(groups),
        groups=groups,
    )
    if args.audit_street_assets:
        g = groups["street17"]
        audit = street_asset_audit(roots["street17"], g)
        folder = output_folder(args.output, "experiment8_street17_audit_")
        rows = [dict(query=q["query"], scores=q["archived_readers"]) for q in g["questions"]]
        archived = {"street17": evaluate(g, rows)}
        write_json(folder / "asset_audit.json", audit)
        write_json(folder / "summary.json", archived)
        (folder / "archived_readers.md").write_text(report(archived), encoding="utf8")
        print(
            f"street17: {audit['total'] - len(audit['incomplete'])}/{audit['total']} questions have verified files. Audit: {folder}",
            flush=True,
        )
        if audit["incomplete"]:
            raise SystemExit(2)
        verify_assets(roots["street17"], g)
        return
    for k, g in groups.items():
        print(
            f"{k}: {len(g['questions'])} queries, {len(g['labels'])} candidates, {len(g['samples'])} unique vehicle photos",
            flush=True,
        )
        if not args.plan_only or args.verify_assets:
            verify_assets(roots[k], g)
    print(f"Cohort SHA-256: {plan['cohort_sha256']}", flush=True)
    if args.plan_only and not args.output:
        return
    folder = output_folder(args.output, "experiment8_readout_benchmark_")
    write_json(folder / "plan.json", plan)
    print(f"Output: {folder}", flush=True)
    if args.plan_only:
        return
    info = dict(
        status="running",
        plan_sha256=sha(folder / "plan.json"),
        reader_checkpoints=old["checkpoints"],
        cohorts=list(groups),
        dataset_sha256={k: sha(v / "dataset_manifest.json") for k, v in roots.items()},
        osnet_sha256=OSNET_SHA256,
        osnet_path=str(args.osnet),
        osnet_source=MODEL_URL,
        implementation_sha256={
            f: sha(Path(__file__).resolve().parent / f)
            for f in (
                "run_experiment8_readout_benchmark.py",
                "dinoexp/readout_benchmark.py",
                "dinoexp/readout_scorers.py",
            )
        },
    )
    if "street17" in groups:
        info.update(
            native_street_source=str(args.pairs / "pairs.json"),
            pairs_sha256=sha(args.pairs / "pairs.json"),
        )
    write_json(folder / "run.json", info)
    try:
        import torch
        from run_experiment8_pose_readout import load_identities

        runtime, embed, versions = frozen_scorers(args, old)
        info.update(versions)
        models = (
            load_identities(old, runtime.device, versions["backbone_sha256"])
            if "scene07" in groups
            else None
        )
        summary = {}
        with torch.inference_mode():
            for k, g in groups.items():
                print(f"Scoring {k}", flush=True)
                rows = score_group(g, roots[k], runtime, models, embed)
                summary[k] = evaluate(g, rows)
                write_json(folder / f"{k}_questions.json", rows)
        write_json(folder / "summary.json", summary)
        (folder / "report.md").write_text(report(summary), encoding="utf8")
    except Exception as exc:
        write_json(folder / "run.json", dict(info, status="failed", error=str(exc)))
        raise
    write_json(folder / "run.json", dict(info, status="complete"))
    print(f"Report: {folder / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
