# TABLEV-NEW: expert part-response experiment, isolated from original project scripts.
"""Render the ordered expert-response matrix as an annotated figure and Markdown table."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tableV_mplconfig")
import matplotlib
matplotlib.use("Agg")
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import numpy as np


PARTS_EN = ["torso_upperwear", "arm_hand_approx", "leg_lowerwear", "footwear", "accessories"]
PARTS_ZH = ["躯干/上身服装", "手臂/手（近似）", "腿/下身", "鞋袜", "配件"]
PARTS_ZH_SHORT = ["躯干/\n上身服装", "手臂/手\n（近似）", "腿/\n下身", "鞋袜", "配件"]


def main() -> None:
    out = Path(__file__).resolve().parent / "outputs"
    csv_path = out / "tableV_processed.csv"
    summary_path = out / "summary.json"
    if not csv_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Run extract_tableV.py before rendering the table.")
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    values = np.array([[float(row[part]) for part in PARTS_EN] for row in rows], dtype=np.float64)
    experts = [row["expert"] for row in rows]
    counts = summary["valid_image_counts_by_part"]
    strata = summary["sample_strata"]
    if values.shape != (10, 5):
        raise ValueError(f"Expected a 10x5 table, got {values.shape}.")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Table contains negative or non-finite values.")

    cjk_font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    cjk_font = FontProperties(fname=str(cjk_font_path)) if cjk_font_path.is_file() else FontProperties(family="sans-serif")
    plt.rcParams["font.family"] = cjk_font.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10.8, 6.8))
    image = ax.imshow(values, cmap="YlOrRd", vmin=0, vmax=max(35, float(values.max())))
    ax.set_xticks(range(5), [f"{name}\n(n={counts[part]})" for name, part in zip(PARTS_ZH_SHORT, PARTS_EN)], fontsize=9)
    ax.set_yticks(range(10), experts, fontsize=9)
    ax.set_xlabel("人体部位区域；括号内为有效图片数", fontsize=9, fontproperties=cjk_font)
    ax.set_ylabel("原始专家编号（按最大响应列排序）", fontsize=10, fontproperties=cjk_font)
    ax.set_title("TABLE V · 专家对人体部位的归一化空间响应（%）", fontsize=13, pad=14, fontproperties=cjk_font)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="minor", bottom=False, left=False)
    threshold = values.max() * 0.55
    for r in range(10):
        for c in range(5):
            color = "white" if values[r, c] > threshold else "#222222"
            ax.text(c, r, f"{values[r, c]:.1f}", ha="center", va="center", color=color, fontsize=9)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    colorbar.set_label("该专家五类区域响应占比（%）", rotation=90, labelpad=12, fontproperties=cjk_font)
    fig.text(0.5, 0.025, "区域按来源解析标签粗略划分；手臂/手由 skin 标签和垂直位置近似。行内数值和为 100%。", ha="center", fontsize=8, fontproperties=cjk_font)
    fig.tight_layout(rect=[0.02, 0.06, 1, 0.98])
    fig.savefig(out / "tableV.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    markdown = [
        "# TABLE V · 专家对人体部位的归一化空间响应（%）",
        "",
        f"- 汇总图片数：{summary['samples_processed']}（随机 {strata.get('random', 0)} 张，配件正样本 {strata.get('accessory_positive', 0)} 张）。",
        "- 每行按专家内部五类区域平均响应归一化为 100%；仅含该部位的图片参与该列平均。",
        "- 手臂/手是由 DeepFashion 的 `skin` 标签和相对人体位置近似得到。专家编号对应 035 权重中的原始编号。",
        "",
        "| 专家 | " + " | ".join(f"{name} (n={counts[part]})" for name, part in zip(PARTS_ZH, PARTS_EN)) + " |",
        "|---|" + "|".join(["---:"] * 5) + "|",
    ]
    for row, vals in zip(rows, values):
        markdown.append("| " + row["expert"] + " | " + " | ".join(f"{x:.1f}" for x in vals) + " |")
    markdown += ["", "此表展示所选图片集上的相对响应分布，不能解释为部位解析准确率或专家对最终图像的因果贡献。", ""]
    (out / "tableV.md").write_text("\n".join(markdown), encoding="utf-8")
    print(f"Rendered {values.shape[0]}x{values.shape[1]} table to {out / 'tableV.png'}")


if __name__ == "__main__":
    main()
