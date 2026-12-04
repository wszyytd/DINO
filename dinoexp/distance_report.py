"""Distance-censored first-decision statistics; never condition travel on success."""

from statistics import median

from .online_stopping_report import ERRORS, tsv
from .online_stopping_replay import CORE


TEST = ("scene_07", "scene_01")
NEW = ("distance_one", "distance_beam")
METHODS = (*CORE, *NEW)
BUDGETS = (28, 40, 60, 80, 100, None)
GROUPS = {
    "all": "全部回合",
    "present": "四车在库",
    "lead": "真车首位",
    "recover": "其他车首位",
    "twin_first": "双胞胎替身首位",
    "absent": "三车缺席",
    "abs_twin": "双胞胎目标缺席",
}
CORRECT = {"true_commit", "true_absent"}


def cohorts(row):
    if row["gallery"] == "absent":
        return ["all", "absent"] + (["abs_twin"] if row["twin"] else [])
    return ["all", "present", "lead" if row["leader"] == row["truth"] else "recover"] + (
        ["twin_first"] if row["twin_first"] else []
    )


def compare_roots(rows):
    def keyset(method):
        return {
            (r["scene"], r["query"], r["gallery"]): (r["truth"], r["leader"])
            for r in rows
            if r["method"] == method
        }

    reference = keyset(METHODS[0])
    if (
        len(reference) != 274
        or len(rows) != 274 * len(METHODS)
        or any(keyset(m) != reference for m in METHODS[1:])
    ):
        raise ValueError("evaluation cohorts or first-frame ranks differ from the archive")
    base = [cohorts(r) for r in rows if r["method"] == METHODS[0]]
    if [sum(k in c for c in base) for k in ("present", "absent", "recover", "twin_first")] != [
        137,
        137,
        95,
        28,
    ]:
        raise ValueError("unexpected distance-audit denominators")


def checkpoint(rows, budget):
    reached = [r for r in rows if budget is None or r["meters"] <= budget]
    correct = [r for r in reached if r["outcome"] in CORRECT]
    wrong = sum(r["outcome"] in ERRORS for r in reached)
    return dict(
        n=len(rows),
        correct=len(correct),
        wrong=wrong,
        undecided=len(rows) - len(correct) - wrong,
        median_correct_step=median(r["step"] for r in correct) if correct else None,
        median_correct_m=median(r["meters"] for r in correct) if correct else None,
    )


def travel(rows):
    segments = sum(r["step"] - 1 for r in rows)
    meters = sum(r["meters"] for r in rows)
    return dict(
        n=len(rows),
        segments=segments,
        mean_segment_m=meters / segments if segments else 0.0,
        mean_total_m=meters / len(rows),
    )


def render(folder, rows, lock):
    compare_roots(rows)
    curves, moves = [], []
    lines = [
        "# 离散机位上的多步距离规划",
        "",
        "07、01 冻结测试，方向为 pred/pred。各格为正确 / 误判 / 未决。高空首帧为第 1 步、0 米。"
        "按每条实际路线的首次停机累计距离截取各档，尚未决定的回合计入该档未决。"
        "末列放宽距离到第 25 步。里程为相邻机位的三维直线距离之和。",
        "",
        "两条新策略共享当前外观权重及角度收益，虚拟写入使用已访问槽估计的典型质量。"
        "每次以终点最近槽角度的净缩小量（度）减去累计距离代价打分，实际只执行首个机位。",
        "",
    ]
    for method, selected in lock.items():
        p = selected["plan"]
        status = "训练误判达标" if selected["eligible"] else "训练误判超限，仅供诊断"
        lines.append(
            f"- {method}，距离系数 {p['degrees_per_meter']} 度/米，前瞻 {p['horizon']}，"
            f"束宽 {p['width']}。{status}（{selected['wrong']}/{selected['n']}）。"
        )
    display = {
        m: m + "（训练超限，仅诊断）" if m in lock and not lock[m]["eligible"] else m
        for m in METHODS
    }
    lines += [
        "",
        "## 高空首帧排错的 95 道在库题",
        "",
        "双胞胎替身首位的 28 题包含在这 95 题中。里程包括截至第 25 步仍未决的回合。",
        "",
        "|策略|60 m 找回|80 m 找回|100 m 找回|最终误判|每段平均 m|每题平均总 m|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in METHODS:
        recover = [r for r in rows if r["method"] == m and "recover" in cohorts(r)]
        costs = travel(recover)
        cells = [str(checkpoint(recover, b)["correct"]) for b in (60, 80, 100)]
        lines.append(
            f"|{display[m]}|{'|'.join(cells)}|{checkpoint(recover, None)['wrong']}|"
            f"{costs['mean_segment_m']:.2f}|{costs['mean_total_m']:.2f}|"
        )
    for scene in ("pooled", *TEST):
        lines += [
            "",
            "## " + scene,
            "",
            "|分组|策略|回合数|28 m|40 m|60 m|80 m|100 m|第 25 步|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for group, label in GROUPS.items():
            for method in METHODS:
                sub = [
                    r
                    for r in rows
                    if (scene == "pooled" or r["scene"] == scene)
                    and r["method"] == method
                    and group in cohorts(r)
                ]
                ident = dict(scene=scene, method=method, cohort=group)
                moves.append(dict(**ident, **travel(sub)))
                cells = []
                for budget in BUDGETS:
                    record = checkpoint(sub, budget)
                    curves.append(dict(**ident, budget=budget if budget else "step25", **record))
                    cells.append("{correct}/{wrong}/{undecided}".format(**record))
                lines.append("|" + "|".join([label, display[method], str(len(sub)), *cells]) + "|")
        lines += [
            "",
            "### 实际移动",
            "",
            "均程包括未决回合。每段均值为总里程除以实际移动段数。",
            "",
            "|分组|策略|每段平均 m|每回合平均总 m|",
            "|---|---|---:|---:|",
        ]
        for r in moves:
            if r["scene"] == scene:
                lines.append(
                    f"|{GROUPS[r['cohort']]}|{display[r['method']]}|{r['mean_segment_m']:.2f}|{r['mean_total_m']:.2f}|"
                )
    lines += [
        "",
        "## 01 场四道 B 题",
        "",
        "|题目|策略|首次决定|步数|累计 m|",
        "|---|---|---|---:|---:|",
    ]
    focus = []
    for q in ("007", "012", "014", "016"):
        for method in METHODS:
            (r,) = [
                r
                for r in rows
                if r["query"] == f"probe_{q}/scene_01:B"
                and r["method"] == method
                and r["gallery"] == "present"
            ]
            focus.append(r)
            lines.append(f"|{q}B|{display[method]}|{r['answer']}|{r['step']}|{r['meters']:.2f}|")
    tsv(folder / "curves.tsv", curves)
    tsv(folder / "travel.tsv", moves)
    tsv(folder / "focus.tsv", focus)
    tsv(folder / "episodes.tsv", rows)
    lines += [
        "",
        "[逐回合路线与累计距离](episodes.tsv) · [预算曲线与成功题中位步数及米数](curves.tsv) · "
        "[各组里程](travel.tsv) · [四道 B 题](focus.tsv) · [训练定参记录](calibration.json)",
        "",
    ]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf8")
