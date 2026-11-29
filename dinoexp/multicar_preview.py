"""Static offline reviewer. The browser only loads ordinary images and inline metadata."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .core import checked_path
from .multicar_collection import validate
from .multiscene_capture import read_json
from .search_episodes import json_rows


COLORS = [(34, 175, 126), (235, 141, 38), (68, 140, 230), (180, 108, 210)]
TAG = {
    "clean": "clean",
    "truncated": "EDGE",
    "occluded_or_weak": "OCCLUDED / WEAK",
    "absent": "ABSENT",
}


def preview(root, *, allow_partial=False):
    root = Path(root).resolve()
    report = validate(root, allow_partial=allow_partial)
    if not report["accepted"]:
        raise ValueError("no accepted scenes to preview")
    manifest = read_json(root / "dataset_manifest.json")
    dest = root / ("preview" if report["complete"] else "preview_partial")
    assets = dest / "assets"
    assets.mkdir(exist_ok=True, parents=True)
    scenes = []
    for case in manifest["cases"]:
        frames = []
        vehicles = {car["identity"]: car for car in case["candidates"]}
        for row in json_rows(checked_path(root, case["path"]) / "frames.jsonl"):
            stem = f"{case['scene_id']}_{row['state_id']}"
            with Image.open(checked_path(root, row["image_path"])) as im:
                pixels = np.array(im.convert("RGB"))
            cards = []
            rectangles = []
            for (uid, obj), color in zip(row["objects"].items(), COLORS, strict=False):
                with Image.open(checked_path(root, obj["mask"]["path"])) as im:
                    mask = np.asarray(im) != 0
                pixels[mask] = 0.65 * pixels[mask] + 0.35 * np.asarray(color)
                q = obj["quality"]
                identity = uid.split(":")[-1]
                cards.append(
                    dict(
                        car=identity,
                        blueprint=vehicles[identity]["blueprint"],
                        color=vehicles[identity]["color"],
                        tier=TAG[q["quality_tier"]],
                        angle=round(obj["azimuth"], 1),
                        pixels=q["visible_pixels"],
                        fill=round(q["mask_fill_ratio"], 2),
                        crop=None,
                    )
                )
                rectangles.append(q["bbox_xyxy"])
            overlay = Image.fromarray(pixels)
            draw = ImageDraw.Draw(overlay)
            for card, box, color in zip(cards, rectangles, COLORS, strict=False):
                if box:
                    x0, y0, x1, y1 = box
                    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=2)
                    draw.text(
                        (x0 + 3, y0 + 1),
                        card["car"],
                        fill=color,
                        stroke_width=1,
                        stroke_fill="black",
                    )
                    crop = overlay.crop(box)
                    crop.thumbnail((240, 150))
                    name = f"{stem}_{card['car']}.jpg"
                    crop.save(assets / name, quality=89)
                    card["crop"] = "assets/" + name
            overlay.thumbnail((960, 720))
            overlay.save(assets / (stem + ".jpg"), quality=89)
            frames.append(
                dict(
                    stage=row["stage"],
                    sid=row["state_id"],
                    overlay=f"assets/{stem}.jpg",
                    rgb="../" + row["image_path"],
                    cars=cards,
                )
            )
        scenes.append(
            dict(
                name=case["scene_id"] + " · " + case["split"] + " · " + case["mixture"],
                frames=frames,
            )
        )
    page = HTML.replace("__SCENES__", json.dumps(scenes, ensure_ascii=True).replace("<", "\\u003c"))
    if not report["complete"]:
        page = page.replace(
            "<h1>多车采集复核</h1>",
            f"<h1>部分采集 · 已通过 {report['accepted']} / {report['requested']} 场</h1>",
        )
    path = dest / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


HTML = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>多车下降与环绕复核</title><style>
*{box-sizing:border-box}body{font:16px 'IBM Plex Sans',system-ui,sans-serif;background:#f5f5f1;color:#202722;margin:24px auto;max-width:1220px;padding:0 18px}
header,.controls{display:flex;align-items:center;gap:.7rem;flex-wrap:wrap}h1{font-size:1.6rem}select,button,input{font:inherit}
button,select{padding:.4rem .7rem}main{display:grid;grid-template-columns:minmax(0,3fr) minmax(210px,1fr);gap:18px;margin-top:14px}
#view{width:100%;background:#202622}#slider{width:100%}article{background:white;padding:8px;margin-bottom:8px;border:1px solid #d9dfda}
article img{display:block;max-width:100%;height:78px;object-fit:contain}small{color:#48554b;display:block}
article[data-tier="EDGE"] strong{color:#984200}article[data-tier^="OCCLUDED"] strong,article[data-tier="ABSENT"] strong{color:#922a38}
@media(max-width:720px){main{display:block}#cars{display:grid;grid-template-columns:1fr 1fr;gap:6px}}</style>
<header><h1>多车采集复核</h1><select id="scene" aria-label="场景"></select></header>
<div class="controls"><button id="play">播放主路径</button><button id="probe">查看独立查询</button>
<button id="prev">上一帧</button><button id="next">下一帧</button><label><input type="checkbox" id="overlay" checked>掩膜叠图</label></div>
<main><section><p id="status" aria-live="polite"></p><img id="view" alt="当前相机画面"><input id="slider" type="range" min="0" aria-label="逐帧查看"></section><aside id="cars"></aside></main>
<script>
const scenes = __SCENES__;
const el = id => document.getElementById(id);
const frames = () => scenes[el('scene').selectedIndex].frames;
const firstProbe = () => frames().findIndex(frame => frame.stage === 'probe');
let index = 0;
let timer = null;
for (const scene of scenes) el('scene').add(new Option(scene.name));

function stop() {
  clearInterval(timer);
  timer = null;
  el('play').textContent = '播放主路径';
}

function vehicleCard(car) {
  const box = document.createElement('article');
  const label = document.createElement('strong');
  label.textContent = car.car + ' · ' + car.tier + ' · ' + car.angle + '°';
  box.dataset.tier = car.tier;
  box.append(label);
  if (car.crop) {
    const img = new Image();
    img.src = car.crop;
    img.alt = car.car + ' 车辆裁剪与掩膜';
    box.append(img);
  }
  const detail = document.createElement('small');
  detail.textContent = car.blueprint + ' · RGB ' + car.color + ' · ' + car.pixels + ' px · 填充率 ' + car.fill;
  box.append(detail);
  return box;
}

function render() {
  const sequence = frames();
  const frame = sequence[index];
  el('slider').max = sequence.length - 1;
  el('slider').value = index;
  el('status').textContent = frame.sid + ' · ' + (index + 1) + ' / ' + sequence.length;
  el('view').src = el('overlay').checked ? frame.overlay : frame.rgb;
  el('cars').replaceChildren(...frame.cars.map(vehicleCard));
}

function jump(next) {
  stop();
  index = Math.min(frames().length - 1, Math.max(0, next));
  render();
}

el('scene').onchange = () => jump(0);
el('prev').onclick = () => jump(index - 1);
el('next').onclick = () => jump(index + 1);
el('slider').oninput = event => jump(Number(event.target.value));
el('overlay').onchange = render;
el('probe').onclick = () => jump(firstProbe());
el('play').onclick = () => {
  if (timer !== null) {
    stop();
    return;
  }
  const end = firstProbe() - 1;
  if (index >= end) index = 0;
  render();
  el('play').textContent = '暂停';
  timer = setInterval(() => {
    if (index >= end) {
      stop();
      return;
    }
    index++;
    render();
  }, 500);
};
render();
</script></html>"""
