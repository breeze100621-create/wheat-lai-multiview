"""Build the seed-stability and ablation report (docs/experiments.md)."""
import json
import statistics
from pathlib import Path

from config import PROJECT_ROOT, RUNS_DIR

FULL_RUN = "v2_attn_aux_tta"
SEED_RUNS = ["v2_attn_aux_tta", "v2_seed43", "v2_seed44"]

# Single-factor ablation: each removes one component of the full model (seed 42).
ABLATIONS = [
    ("ablate_v1config_schedule", "v1 原架构：拼接 + 无辅助头 + RandomResizedCrop（新训练计划）"),
    ("ablate_noaug", "完全去掉数据增强"),
    ("ablate_rrc", "把增强换回 RandomResizedCrop"),
    ("ablate_concat", "把注意力池化换成特征拼接"),
    ("ablate_noaux", "去掉单视图辅助头"),
]
V1_ORIGINAL = 0.7806  # runs/basic_resnet18_4view_seed42, old 6-epoch early stop, no TTA


def load_run(name):
    run_dir = RUNS_DIR / name
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    with open(run_dir / "config.json", "r", encoding="utf-8-sig") as fh:
        cfg = json.load(fh)
    return {"name": name, "cfg": cfg, "raw": data}


def test_of(run, which):
    block = run["raw"].get(which, run["raw"])
    return block.get("test", {}), block


def f(value, digits=4):
    return "-" if value is None else ("%.*f" % (digits, value))


def main():
    runs = {name: load_run(name) for name in SEED_RUNS + [a for a, _ in ABLATIONS] + [FULL_RUN]}
    lines = ["# 实验汇总：seed 稳定性与消融", ""]
    lines.append("测试集：37 个区域（单次留出，未做交叉验证）。所有数字均为区域级预测与主标签表比对结果。")
    lines.append("")

    # --- 1. seed stability -------------------------------------------------
    lines += ["## 1. Seed 稳定性", "", "同一配置、只改随机种子（划分固定）。", ""]
    lines.append("| seed | best epoch | val R² | test R² (best) | test R² (last) | test RMSE (best) | test MAE (best) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    best_r2, last_r2, best_rmse, best_mae = [], [], [], []
    for name in SEED_RUNS:
        run = runs.get(name)
        if run is None:
            continue
        test_b, block_b = test_of(run, "best")
        test_l, _ = test_of(run, "last")
        best_r2.append(test_b["R2"])
        last_r2.append(test_l["R2"])
        best_rmse.append(test_b["RMSE"])
        best_mae.append(test_b["MAE"])
        lines.append(
            "| %d | %s | %s | %s | %s | %s | %s |"
            % (run["cfg"]["seed"], block_b.get("best_epoch", block_b.get("epoch")),
               f(block_b.get("val", {}).get("R2")), f(test_b["R2"]), f(test_l["R2"]),
               f(test_b["RMSE"]), f(test_b["MAE"]))
        )
    if best_r2:
        lines.append(
            "| **均值 ± 标准差** | | | **%s ± %s** | **%s ± %s** | **%s ± %s** | **%s ± %s** |"
            % (f(statistics.mean(best_r2)), f(statistics.pstdev(best_r2)),
               f(statistics.mean(last_r2)), f(statistics.pstdev(last_r2)),
               f(statistics.mean(best_rmse)), f(statistics.pstdev(best_rmse)),
               f(statistics.mean(best_mae)), f(statistics.pstdev(best_mae)))
        )
    lines.append("")
    seed_std = statistics.pstdev(best_r2) if best_r2 else 0.0
    lines.append("**seed 标准差 = %.4f。任何小于该值的改动都不应被声称为有效改进。**" % seed_std)
    lines.append("")

    # --- 2. attribution ----------------------------------------------------
    full = runs.get(FULL_RUN)
    full_r2 = test_of(full, "best")[0]["R2"] if full else None
    noaug = runs.get("ablate_noaug")
    noaug_r2 = test_of(noaug, "best")[0]["R2"] if noaug else None
    lines += ["## 2. v1 → v2 的增益归因", ""]
    lines.append("| 阶段 | test R² | 相对 v1 | 说明 |")
    lines.append("|---|---:|---:|---|")
    lines.append("| v1 原始 | %s | - | 拼接融合 + RandomResizedCrop，第 6 轮早停，无 TTA |" % f(V1_ORIGINAL))
    v1c = runs.get("ablate_v1config_schedule")
    if v1c:
        r2_b = test_of(v1c, "best")[0]["R2"]
        r2_l = test_of(v1c, "last")[0]["R2"]
        lines.append(
            "| v1 架构 + 新训练计划 + TTA | %s | %+.4f | 60 轮余弦退火、3 轮平滑早停、6 视角 TTA |"
            % (f(r2_b), r2_b - V1_ORIGINAL)
        )
    if full_r2 is not None:
        lines.append(
            "| **v2 完整模型** | **%s** | **%+.4f** | 再加注意力池化 + 单视图辅助头 + 尺度保持增强 |"
            % (f(full_r2), full_r2 - V1_ORIGINAL)
        )
    lines.append("")
    lines.append("结论：v1→v2 的总增益（约 +0.13）中有约一半来自**训练计划与 TTA**（与网络结构无关），")
    lines.append("另一半来自结构改动。")
    lines.append("")

    # --- 3. ablations ------------------------------------------------------
    lines += ["## 3. 单因素消融（seed 42，均含 TTA）", ""]
    lines.append("| 配置 | test R² (best) | Δ vs full | test R² (last) | Δ vs full | test RMSE (best) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    if full is not None:
        t = test_of(full, "best")[0]
        tl = test_of(full, "last")[0]
        lines.append("| **完整模型 (full)** | **%s** | — | **%s** | — | %s |"
                     % (f(t["R2"]), f(tl["R2"]), f(t["RMSE"])))
    for name, label in ABLATIONS:
        run = runs.get(name)
        if run is None:
            continue
        t = test_of(run, "best")[0]
        tl = test_of(run, "last")[0]
        d_b = None if full_r2 is None else t["R2"] - full_r2
        d_l = None if full is None else tl["R2"] - test_of(full, "last")[0]["R2"]
        lines.append(
            "| %s | %s | %s | %s | %s | %s |"
            % (label, f(t["R2"]), ("%+.4f" % d_b) if d_b is not None else "-",
               f(tl["R2"]), ("%+.4f" % d_l) if d_l is not None else "-", f(t["RMSE"]))
        )
    lines.append("")
    lines.append("**必须诚实说明的问题（不要写进论文当结论）：**")
    lines.append("")
    lines.append("1. **数据增强是有效的**：完全去掉增强后 test R² 掉到 %s（−%s），远超 seed 标准差 %.4f。"
                 "无增强版本在第 10 轮后验证集持续变差，是典型过拟合。"
                 % (f(noaug_r2), f((full_r2 - noaug_r2) if (full_r2 is not None and noaug_r2 is not None) else None),
                    seed_std))
    lines.append("2. **但两种增强策略之间没有差别**：「尺度保持增强」与「RandomResizedCrop 增强」只差 −0.009，"
                 "小于 seed 标准差 %.4f，因此**不能声称\"修正增强策略\"带来了提升**。"
                 "（我此前的说法是错的，此处更正。）" % seed_std)
    lines.append("3. 三个结构组件不能相加：同时去掉注意力池化+辅助头+增强修正得到 0.8442，"
                 "反而**高于**只去掉注意力池化（0.8089）或只去掉辅助头（0.8134）。"
                 "这说明在 37 个测试区域上，这些单项差异里有相当部分是噪声或选择偏差。")
    lines.append("4. 仅凭单因素消融，能确认的是「注意力池化 + 辅助头这一组结构改动整体有益」；"
                 "拆分到单项时证据不足。")
    lines.append("")

    # --- 4. checkpoint choice ---------------------------------------------
    lines += ["## 4. 检查点选择的方差（比 seed 噪声更大）", ""]
    lines.append("| run | best R² | last R² | last − best | best epoch |")
    lines.append("|---|---:|---:|---:|---:|")
    spreads = []
    for name in SEED_RUNS + [a for a, _ in ABLATIONS]:
        run = runs.get(name)
        if run is None:
            continue
        b = test_of(run, "best")[0]["R2"]
        l = test_of(run, "last")[0]["R2"]
        spreads.append(abs(l - b))
        lines.append("| %s | %s | %s | %+.4f | %s |"
                     % (name, f(b), f(l), l - b, run["raw"]["best"]["epoch"]))
    if spreads:
        lines.append("")
        lines.append("平均 |last − best| = **%.4f**，最大 %.4f。也就是说，"
                     "「用验证集挑哪个检查点」带来的波动（平均 %.3f）**大于 seed 波动（%.3f）**。"
                     % (statistics.mean(spreads), max(spreads), statistics.mean(spreads), seed_std))
        lines.append("")
        lines.append("这在 36 个验证区域时不可避免。处理办法（按优先级）：")
        lines.append("1. 固定取最后一轮（余弦退火终点），不看验证集挑点——最省事且无偏；")
        lines.append("2. 或多个检查点权重平均（SWA 式）后再评估；")
        lines.append("3. 或用 5 折 OOF 把验证集规模放大。")


    text = "\n".join(lines) + "\n"
    out = PROJECT_ROOT / "docs" / "experiments.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print("saved: %s" % out)


if __name__ == "__main__":
    main()
