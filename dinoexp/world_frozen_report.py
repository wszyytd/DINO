"""Paired distance and diagnostic denominators for the two frozen audits."""

from collections import defaultdict
from statistics import mean, median

from .dispersed_report import table


def summary_a(rows, mini):
    groups = defaultdict(list)
    for r in rows:
        for group in ("all", r["scene"]):
            groups[group, r["gallery"]].append(r)
        if r["scene"] == "scene_01" and r["query"] in mini:
            groups["Mini35", r["gallery"]].append(r)
    output = []
    for (group, gallery), part in sorted(groups.items()):
        n = len(part)
        line = dict(
            group=group,
            gallery=gallery,
            n=n,
            queries=len({(r["scene"], r["query"]) for r in part}),
            changed_first=sum(r["replayed"] for r in part),
        )
        for tag in ("old", "near", "direct"):
            nonempty = sum(r[tag + "_nonempty"] for r in part)
            good = sum(r[tag + "_good"] for r in part)
            false = sum(r[tag + "_outcome"] == "false_confirm" for r in part)
            line.update(
                {
                    tag + "_" + k: v
                    for k, v in dict(
                        correct=good,
                        correct_query_equiv=good / 24,
                        nonempty_rate=nonempty / n,
                        retention=good / nonempty if gallery != "absent3" and nonempty else None,
                        false_confirm_n=false if gallery == "absent3" else None,
                        false_confirm_rate=false / n if gallery == "absent3" else None,
                    ).items()
                }
            )
            for k in ("first_m", "actual_m", "post_m", "capped_m"):
                line[tag + "_" + k] = mean(r[tag + "_" + k] for r in part)
        for k in ("first_m", "post_m", "actual_m", "capped_m"):
            line["saved_" + k] = line["old_" + k] - line["near_" + k]
            line["old_minus_direct_" + k] = line["old_" + k] - line["direct_" + k]
        line["gained"] = sum(r["near_good"] and not r["old_good"] for r in part)
        line["lost"] = sum(r["old_good"] and not r["near_good"] for r in part)
        output.append(line)
    return output


def summary_b(rows):
    groups = defaultdict(list)
    for r in rows:
        for group in ("all", r["scene"]):
            for gallery in ("all", r["gallery"]):
                groups[group, gallery].append(r)
    result = []
    for (group, gallery), part in sorted(groups.items()):
        for subset in ("within_two", "requires_second"):
            opp = [
                r
                for r in part
                if r["success"] and (subset == "within_two" or not r["success_singles"])
            ]
            n = len(opp)
            line = dict(
                group=group,
                gallery=gallery,
                subset=subset,
                live_prefixes=len(part),
                opportunity=n,
                opportunity_rate=n / len(part),
            )
            for field in (
                "success_all_zero",
                "menu_all_zero",
                "first_has_success",
                "chosen_route_success",
            ):
                count = sum(r[field] for r in opp)
                line[field + "_n"] = count
                line[field + "_rate"] = count / n if n else None
            for field in (
                "best_joint_rank",
                "best_joint_rank_hi",
                "best_probability_rank",
                "best_probability_rank_hi",
                "best_policy_rank",
            ):
                vals = [r[field] for r in opp if r[field] is not None]
                line["median_" + field] = median(vals) if vals else None
            line["prefixes_with_eligible_success_branch"] = sum(
                r["best_joint_rank"] is not None for r in opp
            )
            zero = [r for r in opp if r["success_all_zero"]]
            for field in (
                "best_success_score",
                "best_success_gap",
                "best_joint_rank",
                "best_joint_rank_hi",
                "chosen_joint_score",
                "chosen_joint_gap",
            ):
                vals = [r[field] for r in zero if r[field] is not None]
                line["zero_median_" + field] = median(vals) if vals else None
            line["zero_eligible_success_n"] = sum(r["best_joint_rank"] is not None for r in zero)
            result.append(line)
    return result


def show(v, percent=False):
    if v is None:
        return "—"
    return f"{v:.2%}" if percent else f"{v:.2f}"


def pair(row, field, pct=False):
    return " → ".join(show(row[k + "_" + field], pct) for k in ("old", "near"))


def report(folder, a, b, mini):
    lines = [
        "# 冻结复核：首站距离与两步确认机会",
        "",
        "沿用 626syhml 的世界模型、信念头、距离系数和真实规则 C（2% 档）。距离是离散回放的模拟米数。",
    ]
    if a:
        sa = summary_a(a, mini)
        table(folder / "summary_a.tsv", sa)
        lines += [
            "",
            "## A · 07/01 首站近侧干预",
            "",
            "每题 24 种布局配对。只限制首站所在车区，后续按原策略闭环重规划。行内箭头为原 wm_2step → 首站近侧版。正的节省米数表示近侧版更短。",
            "",
            "|组|题型|回合|改首站|首段均米|省首段|实走均米|省全程|首站后省米|300 m 封顶省米|原相对 direct 首段 / 全程多走|",
            "|---|---|---:|---:|---|---:|---|---:|---:|---:|---|",
        ]
        for r in sa:
            lines.append(
                f"|{r['group']}|{r['gallery']}|{r['n']}|{r['changed_first']}|{pair(r, 'first_m')}|{r['saved_first_m']:.2f}|{pair(r, 'actual_m')}|{r['saved_actual_m']:.2f}|{r['saved_post_m']:.2f}|{r['saved_capped_m']:.2f}|{r['old_minus_direct_first_m']:.2f} / {r['old_minus_direct_actual_m']:.2f}|"
            )
        lines += [
            "",
            "|组|题型|正确回合 原→近|新增 / 失去|在库真车保留率|非空交付率|缺席误确认次数 / 比率 原→近|",
            "|---|---|---|---|---|---|---|",
        ]
        for r in sa:
            false = (
                "—"
                if r["gallery"] != "absent3"
                else f"{r['old_false_confirm_n']} / {show(r['old_false_confirm_rate'], True)} → {r['near_false_confirm_n']} / {show(r['near_false_confirm_rate'], True)}"
            )
            lines.append(
                f"|{r['group']}|{r['gallery']}|{r['old_correct']} → {r['near_correct']}|{r['gained']} / {r['lost']}|{pair(r, 'retention', True)}|{pair(r, 'nonempty_rate', True)}|{false}|"
            )
        lines += [
            "",
            "在库正确指唯一确认或含真车的短名单；保留率的分母是所有非空交付。缺席只把正式 ABSENT 算正确，待核实名单单列为非空交付。封顶均程将错误、待核实和未交付记 300 m。pairs_a.tsv.gz 给出每次配对的路线、候选与结局；正确回合数除以 24 得到等效题数。",
        ]
    if b:
        sb = summary_b(b)
        table(folder / "summary_b.tsv", sb)
        lines += [
            "",
            "## B · 03/04/05 训练场诊断",
            "",
            "使用已在三场拟合的最终权重。每个参考题使用原训练布局 q % 24，分别回放 present3 和 present4。沿实际 wm_2step 的每个可决策前缀枚举剩余预算内全部合法一至两步。先固定策略选择，再用缓存揭晓；真实和预测分支都在首次 CONFIRM 或 ABSENT 吸收。",
            "",
            "按前缀等权。机会数是至少有一条路线真实确认真车的前缀数，也是后四列的分母。requires_second 只计一步路线都无法正确确认的前缀。整菜单全零指所有路线对真车的预测确认概率均为零。实际首步可行容许在共享首步后改选第二步。",
            "",
            "|场景|题型|机会口径|可决策前缀|有机会|成功路线全零|整菜单全零|实际首步可行|原选整条成功|",
            "|---|---|---|---:|---:|---|---|---|---|",
        ]
        for r in sb:
            cells = [
                f"{r[k + '_n']} ({show(r[k + '_rate'], True)})"
                for k in (
                    "success_all_zero",
                    "menu_all_zero",
                    "first_has_success",
                    "chosen_route_success",
                )
            ]
            lines.append(
                "|"
                + "|".join(
                    map(
                        str,
                        [
                            r["group"],
                            r["gallery"],
                            r["subset"],
                            r["live_prefixes"],
                            r["opportunity"],
                            *cells,
                        ],
                    )
                )
                + "|"
            )
        lines += [
            "",
            "|场景（两种在库合计）|有机会|成功路线有满足角度和领先条件的分支|成功路线最佳门前名次，中位区间端点|门后概率名次，中位区间端点|最终效用名次中位数|",
            "|---|---:|---:|---|---|---:|",
        ]
        for r in sb:
            if r["gallery"] == "all" and r["subset"] == "within_two":
                lines.append(
                    f"|{r['group']}|{r['opportunity']}|{r['prefixes_with_eligible_success_branch']}|{show(r['median_best_joint_rank'])}–{show(r['median_best_joint_rank_hi'])}|{show(r['median_best_probability_rank'])}–{show(r['median_best_probability_rank_hi'])}|{show(r['median_best_policy_rank'])}|"
                )
        lines += [
            "",
            "门前按同一正质量分支上满足胜者、分差、角度条件的最高真车分数排名，仅放开 0.85 分数线；无合格分支记空。门后按通过完整规则的真车分支质量之和排名。两者都给并列区间；例如全零时为 1 至菜单长度。策略实际排名沿用信念、错误代价、熵进展、路程和原排序规则。",
            "",
            "prefixes_b.tsv.gz 含全部可决策前缀。routes_b.tsv.gz 保留机会前缀的全部真实成功路线、原选路线和一条门前并列最优路线。peak、closest、joint 分别给最高分分支、最小缺口分支、门前合格最高分分支，各自的分数、缺口、分差、概率质量都来自同一条分支。真车身份只用于事后打分。",
        ]
        lines += [
            "",
            "### 真实成功路线全部被标零的前缀",
            "",
            "每个前缀选一条真实成功且门前合格分数最高的路线，再取其同分支的分数与缺口。下表分别给出这些分数、角度及名次的中位数。无门前合格分支不进入中位数，逐条对应关系见明细。",
            "",
            "|场景|全零前缀|其中有门前合格成功分支|成功路线分数 / 缺口|成功路线门前并列名次|原选路线分数 / 缺口（有合格分支时）|",
            "|---|---:|---:|---|---|---|",
        ]
        for r in sb:
            if r["gallery"] == "all" and r["subset"] == "within_two":
                lines.append(
                    f"|{r['group']}|{r['success_all_zero_n']}|{r['zero_eligible_success_n']}|{show(r['zero_median_best_success_score'])} / {show(r['zero_median_best_success_gap'])}°|{show(r['zero_median_best_joint_rank'])}–{show(r['zero_median_best_joint_rank_hi'])}|{show(r['zero_median_chosen_joint_score'])} / {show(r['zero_median_chosen_joint_gap'])}°|"
                )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
