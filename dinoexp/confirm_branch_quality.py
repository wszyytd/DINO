"""Task B: branch mass and imagined quality ablations with the frozen q-ratio scorer."""

from collections import defaultdict
from copy import copy
from statistics import mean

import torch

from .confirm_utility_oof import FourPlanner, GALLERIES
from .confirm_validation import Q
from .confirm_validation_report import cohorts, md_table, paired_query, pct
from .dispersed_report import table
from .evidence_world_model import WorldModel
from .evidence_world_report import GROUPS, summarize

# Locked before this repeat. Median of obs[0].quality over 8,462 valid one-action
# exploration samples from scenes 03/04/05, with the same multiplicity as training.
FIXED_QUALITY = 88.96338320734289
TOP = Q + "_top1"
FIXED = Q + "_fixed"
BOTH = Q + "_top1_fixed"
# (strongest valid only, fixed imagined quality)
METHODS = {Q: (False, False), TOP: (True, False), FIXED: (False, True), BOTH: (True, True)}
LABEL = {Q: "三支·预测", TOP: "最强·预测", FIXED: "三支·固定", BOTH: "最强·固定"}
CONTRASTS = ((TOP, Q), (BOTH, FIXED), (FIXED, Q), (BOTH, TOP), (BOTH, Q))


class ImaginedWorld:
    """Change only the imaginary measurement, before the original virtual writer."""

    def __init__(self, frozen, strongest, fixed):
        if frozen.branches != 4:
            raise ValueError("expected one missing and three valid branches")
        self.frozen = frozen
        self.strongest = strongest
        self.fixed = fixed

    def branches_for(self, state, actions):
        w, rays, quality, cosines = self.frozen.branches_for(state, actions)
        if self.strongest:
            # One argmax per parent AND action, including depth two. Keep branch
            # zero intact. Ties select the first valid index, never use identity.
            valid = w[:, 1:]
            idx = valid.argmax(1)
            rows = torch.arange(len(w), device=w.device)
            w = torch.stack((w[:, 0], valid.sum(1)), dim=1)
            rays, quality, cosines = (v[rows, idx].unsqueeze(1) for v in (rays, quality, cosines))
        if self.fixed:
            quality = torch.full_like(quality, FIXED_QUALITY)
        return w, rays, quality, cosines

    def step(self, state, actions):
        # transition uses branches_for and the same missing/no-write mask,
        # direction correction, Gram update and fusion as the frozen network.
        return WorldModel.transition(self, state, actions)[:2]


class FactorialPlanner:
    """One instance per reference/gallery. Do not share predictions across cells."""

    def __init__(self, models, cal, gate, threshold, r):
        self.gate, self.threshold = gate, threshold
        self.planners = {}
        for method, (strongest, fixed) in METHODS.items():
            variant = copy(models)
            if method != Q:
                variant.world = ImaginedWorld(models.world, strongest, fixed)
            self.planners[method] = FourPlanner(variant, cal, gate, threshold, r)

    def pick(self, method, task, menu, pub, state, paths):
        if task != "B" or method not in METHODS:
            raise ValueError("expected a registered task B method")
        return self.planners[method].pick("q_ratio", task, menu, pub, state, paths)


def check_control(observed, archived):
    """Both arguments have already been normalized by confirm_validation.index_rows."""
    if observed.keys() != archived.keys():
        raise ValueError("unmatched control episode keys")
    for key, row in observed.items():
        original = archived[key]
        for field, value in row.items():
            if field == "meters":
                match = abs(value - original[field]) <= 1e-6
            else:
                match = value == original[field]
            if not match:
                raise ValueError(f"control drift {key} {field}: {value} vs {original[field]}")


def paired_results(index, mini, old14):
    per_query, differences = [], []
    for method, baseline in CONTRASTS:
        left, right = index[method], index[baseline]
        rows = paired_query("B", method, baseline, left, right)
        grouped = defaultdict(list)
        for row in rows:
            s, q, g = row["scene"], row["query"], row["gallery"]
            pairs = [(left[s, q, g, i], right[s, q, g, i]) for i in range(row["n_episodes"])]
            row["route_changed"] = sum(a["route"] != b["route"] for a, b in pairs)
            for event in ("wrong_confirm", "false_absent", "false_confirm"):
                row[event + "_net"] = sum(
                    (a["outcome"] == event) - (b["outcome"] == event) for a, b in pairs
                )
            for group in cohorts(s, q, mini, old14):
                grouped[group, g].append(row)
        per_query.extend(rows)
        for (group, gallery), part in grouped.items():
            diff = dict(
                task="B",
                group=group,
                gallery=gallery,
                method=method,
                baseline=baseline,
                n_queries=len(part),
            )
            for field in (
                "n_episodes",
                "gained",
                "lost",
                "correct_net",
                "route_changed",
                "wrong_confirm_net",
                "false_absent_net",
                "false_confirm_net",
            ):
                diff[field] = sum(r[field] for r in part)
            for field in ("saved_actual_m", "saved_capped_m"):
                diff[field] = mean(r[field] for r in part)
            differences.append(diff)
    return per_query, differences


def interactions(pairs):
    """Effect of keeping the strongest branch under fixed vs predicted quality."""
    reference = {
        (p["group"], p["gallery"]): p for p in pairs if p["method"] == TOP and p["baseline"] == Q
    }
    for p in pairs:
        if (p["method"], p["baseline"]) != (BOTH, FIXED):
            continue
        ref = reference[p["group"], p["gallery"]]
        yield dict(
            task="B",
            group=p["group"],
            gallery=p["gallery"],
            n_queries=p["n_queries"],
            n_episodes=p["n_episodes"],
            **{
                k: p[k] - ref[k]
                for k in (
                    "correct_net",
                    "wrong_confirm_net",
                    "false_absent_net",
                    "false_confirm_net",
                    "saved_capped_m",
                    "saved_actual_m",
                )
            },
        )


def write_results(folder, index, mini, old14):
    rows = [row for method in METHODS for row in index[method].values()]
    stats = summarize(rows, "B", mini, old14)
    queries, pairs = paired_results(index, mini, old14)
    interaction = list(interactions(pairs))
    table(folder / "interaction_task_b.tsv", interaction)
    table(folder / "summary_task_b.tsv", stats)
    table(folder / "paired_task_b.tsv", pairs)
    table(folder / "paired_by_query_task_b.tsv.gz", queries)
    lookup = {(r["group"], r["gallery"], r["method"]): r for r in stats}
    lines = [
        "# 任务 B 唯一确认 · 有效分支 × 想象质量",
        "",
        "07/01 已使用验证场冻结复测（非盲测），pred/pred，全 24 摆位。"
        "四组均独立闭环回放。三支·预测逐回合与 g2tpk530 的 wm_2step_q_ratio 核对通过。",
        "",
        "两步都保留无观测概率与方向修正。最强组每次从当前父状态的三个有效分支中取概率最高者，"
        "给它全部有效概率。固定组仅把想象写槽的质量设为训练场 03/04/05 有效单步中位数"
        f" {FIXED_QUALITY:.6f}（8,462 条）。到站后四组一律写入真实观测。",
        "",
        "按 q/(计划米数+10) 选路，只执行首步，再用冻结规则 C 判断是否停机。"
        "正确指在库唯一认对或缺席正确拒识。误判分为在库错认、在库误报缺席、缺席误确认。"
        "未决和误判均按 300 米封顶。每题先平均 24 个摆位，再按题平均。"
        "计数单位为回合，24 个摆位共享参考题和照片。距离为离散回放模拟米数。",
        "",
        "配对表中，增、失分别表示从失败变成功和从成功变失败的回合。"
        "净增与各类误判变化均为左组减右组，省米为右组减左组。改路统计已到达机位序列变化。",
        "",
    ]
    for group in GROUPS:
        if (group, "present3", Q) not in lookup:
            continue
        n = lookup[group, "present3", Q]
        lines += [f"## {group} · {n['n_queries']} 题，每库每组 {n['n_episodes']} 回合"]
        data = []
        for gallery in GALLERIES:
            for method in METHODS:
                v = lookup[group, gallery, method]
                safety = v["false_confirm_le_2"]
                data.append(
                    [
                        gallery,
                        LABEL[method],
                        v["correct_n"],
                        pct(v["correct_rate"]),
                        v["wrong_confirm_n"],
                        v["false_absent_n"],
                        v["false_confirm_n"],
                        pct(v["false_confirm_rate"]),
                        "—" if safety is None else ("是" if safety else "否"),
                        v["continue_n"],
                        f"{v['actual_m']:.2f}",
                        f"{v['capped_m']:.2f}",
                    ]
                )
        md_table(
            lines,
            [
                "库型",
                "配置",
                "正确",
                "正确率",
                "错认",
                "误缺席",
                "缺席误确认",
                "缺席误确认率",
                "≤2%",
                "未决",
                "实走米",
                "封顶米",
            ],
            data,
        )
        md_table(
            lines,
            [
                "库型",
                "左组 − 右组",
                "改路",
                "增",
                "失",
                "净增正确",
                "Δ错认",
                "Δ误缺席",
                "Δ缺席误确认",
                "封顶省米",
                "实走省米",
            ],
            [
                [
                    d["gallery"],
                    LABEL[d["method"]] + " − " + LABEL[d["baseline"]],
                    d["route_changed"],
                    d["gained"],
                    d["lost"],
                    d["correct_net"],
                    d["wrong_confirm_net"],
                    d["false_absent_net"],
                    d["false_confirm_net"],
                    f"{d['saved_capped_m']:+.3f}",
                    f"{d['saved_actual_m']:+.3f}",
                ]
                for g in GALLERIES
                for d in pairs
                if d["group"] == group and d["gallery"] == g
            ],
        )
    lines += [
        "## 分支与质量的交互",
        "",
        "下表比较只保留最强分支的效果在两种质量下相差多少。"
        "各列均按（最强·固定 − 三支·固定）与（最强·预测 − 三支·预测）的配对结果做差。"
        "正确数为正表示固定质量时精简分支带来的正确数增量更大，省米为正表示固定质量时省得更多。"
        "这是描述性差值。",
    ]
    md_table(
        lines,
        ["分组", "库型", "净增正确差", "错认差", "误缺席差", "缺席误确认差", "封顶省米差"],
        [
            [
                d["group"],
                d["gallery"],
                d["correct_net"],
                d["wrong_confirm_net"],
                d["false_absent_net"],
                d["false_confirm_net"],
                f"{d['saved_capped_m']:+.3f}",
            ]
            for group in GROUPS
            for g in GALLERIES
            for d in interaction
            if d["group"] == group and d["gallery"] == g
        ],
    )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
