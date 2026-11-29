"""Train a foreground view-heading head and evaluate it on held-out CARLA scenes."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp

from dinoexp.region_ab_data import sha, write_json
from dinoexp.view_heading_data import ensure_images_available, grid_samples, location64_samples


def _records(split, samples, grid, model, batch_size):
    from dinoexp.memory_retention import angular_gap
    from dinoexp.view_heading import predict_angles

    rows = []
    for sample, predicted in zip(samples, predict_angles(model, grid, batch_size), strict=True):
        rows.append(dict(split=split, scene=sample["scene"], identity=sample["identity"],
                         frame=sample["frame"], image=sample["image"],
                         vehicle_model=sample.get("vehicle_model", sample.get("blueprint")),
                         camera_index=sample.get("camera_index"), azimuth=sample["azimuth"],
                         predicted_azimuth=predicted, error_deg=angular_gap(sample["azimuth"], predicted)))
    return rows


def _summarize(records):
    from dinoexp.view_heading import angle_metrics

    groups = defaultdict(list)
    for row in records:
        split = row["split"]
        groups[f"{split} / 全部"].append(row)
        groups[f"{split} / {row['scene']}"].append(row)
        if split == "地点 64":
            groups[f"{split} / {row['vehicle_model']}"].append(row)
    return {key: angle_metrics([r["azimuth"] for r in rows], [r["predicted_azimuth"] for r in rows])
            for key, rows in groups.items()}


def _report(run, metrics, rear):
    lines = ["# 实验八 · 单图有方向视角预测", "",
             "冻结 DINOv2 ViT-B/14，从第 12 层提取 4×4 前景网格。只训练输出 (sin θ, cos θ) 的小头。",
             f"训练 {run['epochs']} 轮，共 {run['training_examples']} 个输入（含增广）。"
             f"训练水平翻转{'已启用' if run['hflip'] else '未启用'}。使用末轮权重验收。",
             "", "## 数据覆盖", "", "| 划分 | 场景 | 网格帧 | 合格裁图 |",
             "| --- | --- | ---: | ---: |"]
    for row in run["multiscene"]:
        if "excluded" not in row:
            lines.append(f"| {row['split']} | {row['scene']} | {row['frames']} | {row['eligible']} |")
    for row in run["multiscene"]:
        if "excluded" in row:
            lines.extend(["", f"跳过验证场景 {row['scene']}（{row['excluded']}）。"])
    lines.extend(["", "## 末轮方位误差", "",
                  "| 数据 | 裁图数 | 平均误差 | 中位误差 | ≤25° | ≥135° |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for group, stats in metrics.items():
        lines.append(f"| {group} | {stats['n']} | {stats['mae_deg']:.2f}° | {stats['median_deg']:.2f}° "
                     f"| {stats['within_25']}/{stats['n']} | {stats['opposite_135']}/{stats['n']} |")
    lines.extend(["", "## 地点 64 · B/11 车尾查询", "",
                  "查询图按预测方位分别与两台车库里的 10 张图比角差。角差越小，原型排序越靠前。",
                  "", "| 组 | 候选车 | 对 12 | 对 22 | 对 23 | 12 胜过两个反面 | 全库首选 |",
                  "| --- | --- | ---: | ---: | ---: | --- | ---: |"])
    for row in rear:
        gap = row["gaps_deg"]
        car = row["candidate"].rsplit(":", 1)[-1]
        lines.append(f"| {row['scene']} | {car} | {gap[12]:.2f}° | {gap[22]:.2f}° | {gap[23]:.2f}° "
                     f"| {'是' if row['rear_beats_opposites'] else '否'} | {row['nearest_write']:02d} |")
    lines.extend(["", "predictions.json 保留每张图的真值、预测和圆周角差。"
                  "train.json 记录各轮训练损失和多场景验证结果。", ""])
    return "\n".join(lines)


def run(args):
    if min(args.epochs, args.batch_size, args.encode_batch) < 1 or args.lr <= 0:
        raise ValueError("epochs, batch sizes and learning rate must be positive")
    splits, coverage = grid_samples(args.data, args.min_pixels, allow_incomplete_val=args.allow_incomplete_val)
    location64 = location64_samples(args.location64)
    ensure_images_available(args.location64, location64)
    train_hashes = {s["rgb_sha256"] for s in splits["train"]}
    if any(s["rgb_sha256"] in train_hashes for s in splits["val"] + location64):
        raise ValueError("an RGB file is shared by training and held-out samples")
    info = dict(multiscene=coverage, train_crops=len(splits["train"]), val_crops=len(splits["val"]),
                location64_crops=len(location64), min_visible_pixels=args.min_pixels,
                multiscene_manifest_sha256=sha(args.data / "dataset_manifest.json"),
                location64_plan_sha256=sha(args.location64 / "plan.json"))
    print(f"Usable crops: train {info['train_crops']}, multiscene val {info['val_crops']}, "
          f"location 64 {info['location64_crops']}", flush=True)
    for row in coverage:
        if "excluded" in row:
            print(f"Excluded validation scene {row['scene']}: {row['excluded']}", flush=True)
    if args.audit_only:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    import torch

    from dinoexp.memory_retention_eval import frozen_runtime
    from dinoexp.view_heading import ViewHeading, angle_metrics, encode_grids, fit_heading, predict_angles, rear_rankings

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    runtime, source, backbone = frozen_runtime(args)
    runtime.view_batch = args.encode_batch
    if args.output is None:
        Path("out").mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="experiment8_view_heading_", dir="out"))
    else:
        output = args.output
        output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {output}", flush=True)
    info.update(status="encoding", seed=args.seed, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                encode_batch=args.encode_batch, hflip=args.hflip, data=str(args.data),
                location64=str(args.location64), backbone_sha256=backbone, feature_config=runtime.cfg,
                source_teacher_sha256=source["teacher_sha256"], feature_layer=12, grid_size=4)
    write_json(output / "run.json", info)
    train, train_angles = encode_grids(runtime, args.data, splits["train"], args.encode_batch, hflip=args.hflip)
    print(f"Encoded {len(train)} training inputs", flush=True)
    validation = encode_grids(runtime, args.data, splits["val"], args.encode_batch)
    print(f"Encoded {len(validation[0])} multiscene validation inputs", flush=True)
    held_out, _ = encode_grids(runtime, args.location64, location64, args.encode_batch)
    print(f"Encoded {len(held_out)} location 64 inputs", flush=True)
    device = runtime.device
    del runtime

    model = ViewHeading(input_dim=train.shape[-1]).to(device)
    info.update(status="training", training_examples=len(train),
                trainable_parameters=sum(p.numel() for p in model.parameters()))
    write_json(output / "run.json", info)
    history = fit_heading(model, train, train_angles, validation, epochs=args.epochs,
                          batch_size=args.batch_size, lr=args.lr, seed=args.seed)
    predictions = _records("多场景验证", splits["val"], validation[0], model, args.batch_size)
    held_out_predictions = _records("地点 64", location64, held_out, model, args.batch_size)
    predictions.extend(held_out_predictions)
    original_step = 2 if args.hflip else 1
    fitted = angle_metrics(train_angles[::original_step], predict_angles(model, train[::original_step], args.batch_size))
    metrics = {"训练原图": fitted, **_summarize(predictions)}
    rear = rear_rankings(held_out_predictions)
    write_json(output / "train.json", history)
    write_json(output / "predictions.json", predictions)
    write_json(output / "summary.json", dict(metrics=metrics, rear_rankings=rear))
    torch.save(dict(kind="experiment8_view_heading_v1", epoch=args.epochs,
                    model_config=dict(input_dim=model.input_dim), backbone_sha256=backbone,
                    feature_config=info["feature_config"], grid_size=info["grid_size"],
                    feature_layer=info["feature_layer"],
                    model_state={k: v.detach().cpu() for k, v in model.state_dict().items()}),
               output / "last.pt")
    (output / "report.md").write_text(_report(info, metrics, rear), encoding="utf-8")
    info["status"] = "complete"
    write_json(output / "run.json", info)
    print(f"Report: {output / 'report.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multiscene_roundtrip_20261116_v1"))
    parser.add_argument("--location64", type=Path, default=Path("out/experiment8_cutouts_20261127_084108_Cmx6Mi/data"))
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--audit-only", action="store_true", help="check data availability without loading models")
    parser.add_argument("--allow-incomplete-val", action="store_true", help="report and skip unavailable multiscene validation scenes")
    parser.add_argument("--hflip", action="store_true", help="add horizontally mirrored training crops and mirrored labels")
    parser.add_argument("--min-pixels", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encode-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--source-run", type=Path, default=Path("out/region_sequence_mask_20261112_152736"))
    parser.add_argument("--teacher", type=Path, default=Path("out/teacher_grid_fit_e20_retry/last.pt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-repo")
    parser.add_argument("--backbone")
    run(parser.parse_args())
