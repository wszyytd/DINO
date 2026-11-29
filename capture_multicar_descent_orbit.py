"""Collect independent multicar descent, orbit and probe scenes in an idle CARLA session."""

import argparse
import json
from pathlib import Path

from dinoexp.multicar_descent_orbit import dry_plan
from dinoexp.multiscene_capture import read_json

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs/multicar_descent_orbit_v1.json"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=("dry-run", "preflight", "capture", "validate", "preview"),
        default="dry-run",
    )
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument(
        "--output", type=Path, help="dataset root; pilot and full have separate defaults"
    )
    p.add_argument(
        "--pilot", action="store_true", help="first training and first validation background"
    )
    p.add_argument(
        "--resume", action="store_true", help="continue only an existing matching capture"
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="audit or preview accepted scenes in a sealed incomplete collection",
    )
    args = p.parse_args(argv)
    if args.allow_partial and args.stage not in ("validate", "preview"):
        p.error("--allow-partial requires validate or preview")
    if args.resume and args.stage != "capture":
        p.error("--resume requires --stage capture")
    root = args.output or ROOT / "data" / (
        "multicar_descent_orbit_v1_pilot" if args.pilot else "multicar_descent_orbit_v1"
    )
    if args.stage == "validate":
        from dinoexp.multicar_collection import validate

        print(
            json.dumps(
                validate(root, allow_partial=args.allow_partial), ensure_ascii=False, indent=2
            )
        )
        return
    if args.stage == "preview":
        from dinoexp.multicar_preview import preview

        print(preview(root, allow_partial=args.allow_partial))
        return
    c = read_json(args.config)
    plan = dry_plan(c, args.pilot)
    if args.stage == "dry-run":
        print(json.dumps(dict(output=str(root), **plan), ensure_ascii=False, indent=2))
        return
    import carla
    from capture import connect
    from dinoexp.multicar_capture import inspect_world

    _, world, versions = connect(carla, c["capture"])
    state, boxes = inspect_world(carla, world, versions, c, args.pilot)
    print(json.dumps(state, ensure_ascii=False, indent=2), flush=True)
    if args.stage == "capture":
        from dinoexp.multicar_collection import collect

        result = collect(root, c, args.pilot, state, boxes, carla, world, args.resume)
        print(
            f"{root}: {result['accepted']}/{result['requested']} backgrounds accepted", flush=True
        )
        if not result["complete"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
