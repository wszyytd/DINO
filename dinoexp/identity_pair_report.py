"""Report fixed galleries, candidate scores, and the exact foreground crops used."""

from collections import Counter

from PIL import Image, ImageDraw

from .identity_pairs import NATIVE
from .memory_retention import open_crop


def camera(key):
    return key.split("/")[0]


def picked(gallery):
    return " / ".join(f"{camera(p['sample'])}{'*' if p['boundary'] else ''} ({p['gap']:.1f}°)" for p in gallery)


def values(s):
    return f"{s['A']:.2f} / {s['B']:.2f} ({s['A-B']:+.2f})"


def write_sheet(path, rows, cases, dataset, samples):
    ready, unavailable = [], set()
    for row in rows:
        keys = [row["query"]] + [p["sample"] for case in cases for p in row["conditions"][case]["gallery"]]
        missing = {k for k in keys for f in (samples[k]["image"], samples[k]["mask"]["path"])
                   if not (dataset / f).is_file() or (dataset / f).stat().st_size == 0}
        if missing:
            unavailable.update(missing)
        else:
            ready.append(row)
    audit = dict(total=len(rows), rendered=len(ready), unavailable=sorted(unavailable))
    if not ready:
        return audit
    rows = ready
    columns = ["query"] + [f"{case} {car}" for case in cases for car in "AB"]
    w, h = 157, 100
    sheet = Image.new("RGB", (w*len(columns), 26+h*len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(columns):
        draw.text((w*i+4, 5), name, fill="black")
    for i, row in enumerate(rows):
        keys = [row["query"]] + [p["sample"] for case in cases for p in row["conditions"][case]["gallery"]]
        for j, key in enumerate(keys):
            s = samples[key]
            crop = open_crop(dataset, s, foreground=True)
            crop.thumbnail((w-8, h-22), Image.Resampling.LANCZOS)
            y = 26+h*i
            sheet.paste(crop, (j*w+(w-crop.width)//2, y+(h-20-crop.height)//2))
            suffix = " EDGE" if s["boundary"] else ""
            draw.text((w*j+4, y+h-18), f"{camera(key)} {key[-1]}{suffix}", fill="black")
    sheet.save(path)
    return audit


def report(rows, summary, sheets):
    clean = [r for r in rows if r["clean17"]]
    new = [r for r in rows if r["new12"]]
    lines = ["# 同角度身份配对诊断", "",
             "取三条路线的最后一步。A 为普通白车，B 为白色警车。双近图要求两辆候选的实际原型与查询的真实角差都 ≤25°。"
             "clean 使用跳过截边后的全存真值选图。true 和 pred 分别使用全部写入后的全存真值和预测选图。",
             "", f"干净双近图 {len(clean)} 题，全部写入后由真值选图新增双近图 {len(new)} 题，"
             f"两组重叠 {sum(r['new12'] for r in clean)} 题。"
             "干净指查询与两份原型的车身掩膜都未触碰画面边界，场景内遮挡仍可能存在。",
             "", "## 按车和权重比较", "",
             "权重记为 Writer / 读出。读出使用该检查点的交叉注意力、身份打分头和无匹配分数。"
             "交叉组合衡量在给定槽上的换读出效应，也会受到两模块在训练中彼此适配的影响。"
             "表中分差统一为普通车分数减警车分数。正数偏向普通车。", "",
             "| 题组 | 选图 | 权重 | A 答对 | B 答对 | 平衡准确率 | A 查询分差中位 | B 查询分差中位 |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for group, cases in summary["groups"].items():
        for case, models in cases.items():
            for model, s in models.items():
                a, b = s["cars"].values()
                lines.append(f"| {group} | {case} | {model} | {a['correct']}/{a['n']} | {b['correct']}/{b['n']} "
                             f"| {s['balanced']:.2%} | {a['median_A_minus_B']:+.2f} | {b['median_A_minus_B']:+.2f} |")
    if "7/100" in clean[0]["conditions"]["clean"]["scores"]:
        lines.extend(["", "### 固定同一批槽，读出由实验七切为第 100 轮", "",
                      "| 题组 | 固定 Writer | A 改对/改错 | B 改对/改错 | 平衡准确率 前→后 |",
                      "|---|---|---:|---:|---|"])
        for group, subset, case in (("干净17", clean, "clean"), ("新增12", new, "true")):
            for writer in ("7", "100"):
                keys = [f"{writer}/{reader}" for reader in ("7", "100")]
                cells = []
                for car in "AB":
                    outcomes = [[r["conditions"][case]["scores"][k]["prediction"] == car for k in keys]
                                for r in subset if r["car"] == car]
                    cells.append(f"{outcomes.count([False, True])}/{outcomes.count([True, False])}")
                ba = [summary["groups"][group][case][k]["balanced"] for k in keys]
                lines.append(f"| {group} | {writer} | {' | '.join(cells)} | {ba[0]:.2%} → {ba[1]:.2%} |")
    lines.extend(["", "## 干净的 17 道题", "",
                  "每格依次为 A 分数 / B 分数（A−B）。两套权重使用相同的查询和原型照片。",
                  "", "| 场景 | 查询 | 真车 | A / B 原型与真实角差 | 七/七 | 百/百 |", "|---|---|---|---|---|---|"])
    for r in clean:
        c = r["conditions"]["clean"]
        lines.append(f"| {r['scene']} | {camera(r['query'])} | {r['car']} | {picked(c['gallery'])} | "
                     + " | ".join(values(c["scores"][w]) for w in NATIVE) + " |")
    lines.extend(["", "### 固定两份原型，只换查询车", "",
                  "同一行的两张查询共用完全相同的 A、B 原型。若 A 查询的 A−B 高于 B 查询，"
                  "这一对的排序方向正确。两张能否同时认对，还取决于各自分数和无匹配分数。", "",
                  "| 场景 | 原型 A / B | 查询 A / B | 权重 | A 查询 A−B | B 查询 A−B | 排序方向 |",
                  "|---|---|---|---|---:|---:|---|"])
    for p in summary["fixed_clean_pairs"]:
        for w, (ma, mb) in p["margins"].items():
            rank = "正确" if ma > mb else "相同" if ma == mb else "反向"
            lines.append(f"| {p['scene']} | {' / '.join(map(camera, p['gallery']))} | "
                         f"{camera(p['query_A'])} / {camera(p['query_B'])} | {w} | {ma:+.2f} | {mb:+.2f} | {rank} |")
    lines.extend(["", "## 自然截边原型与同题替换", "",
                  "在 17 道干净题上保持真实角度选图，比较全存全部写入与跳过截边。"
                  "两侧都选到近图，允许的照片发生变化。实际换图时，可见车身、角度、尺度或遮挡均可能同时改变。",
                  "", "| 题组与比较 | 权重 | A 改对/改错 | B 改对/改错 | 两侧不换 / 只换 A / 只换 B / 两侧都换 |",
                  "|---|---|---:|---:|---|"])
    for k, comps in summary["transitions"].items():
        for model, items in comps.items():
            flips = []
            for car in "AB":
                own = [t for t in items if t["car"] == car]
                flips.append(f"{sum(t['before'] != car == t['after'] for t in own)}/"
                             f"{sum(t['before'] == car != t['after'] for t in own)}")
            freq = Counter(tuple(t["switched"]) for t in items)
            counts = " / ".join(str(freq[x]) for x in [(False, False), (True, False), (False, True), (True, True)])
            lines.append(f"| {k} | {model} | {' | '.join(flips)} | {counts} |")
    lines.extend(["", "### 新增 12 题的原型与分数", "",
                  "星号表示该车原型触边。pred 和 true 可能都选中触边图。"
                  "真实角差更小只保证方向更近。", "",
                  "| 场景 | 查询（真车） | 选图 | A / B 原型与真实角差 | 七/七 A / B（分差） | 百/百 A / B（分差） |",
                  "|---|---|---|---|---|---|"])
    for r in new:
        for name in ("pred", "true"):
            c = r["conditions"][name]
            lines.append(f"| {r['scene']} | {camera(r['query'])} ({r['car']}) | {name} | {picked(c['gallery'])} | "
                         + " | ".join(values(c["scores"][w]) for w in NATIVE) + " |")
    lines.extend(["", "## 查询与原型裁图", "", "使用正式回放的真值掩膜与裁剪框。每行左侧为查询，"
                  "其后按 A、B 排列。EDGE 表示车身触边。"])
    for name, audit in sheets.items():
        lines.extend(["", f"{name} 有 {audit['rendered']}/{audit['total']} 行具备完整的本地 RGB 和掩膜。"])
        if audit["rendered"]:
            lines.extend(["", f"![{name}]({name})"])
    lines.extend(["", "逐题原始分数、无匹配分数、原型机位、角差和截边标记见 pairs.json。"
                  "summary.json 保存每组按车统计和两侧分数的变化。"])
    return "\n".join(lines) + "\n"
