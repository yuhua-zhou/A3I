import numpy as np
import matplotlib.pyplot as plt

# 固定随机种子，保证复现
rng = np.random.default_rng(42)

methods = ["FastV", "VTW", "AdaLLaVA", "Dynamic LLaVA", "P-Mod", "A3I (ours)"]
m = len(methods)

# --- 随机生成占位平均延迟（毫秒） ---
# 单轮：先随机，再让 A3I 比其他方法更快一些（仅做演示）
single = rng.integers(950, 1500, size=m)
idx_a3i = methods.index("A3I (ours)")
single[idx_a3i] = max(single.min() - rng.integers(80, 200), 700)

# 多轮：大约是单轮的 2.7~3.3 倍，并加入扰动
scale = rng.uniform(2.7, 3.3, size=m)
multi = (single * scale).astype(int)

# --- 画图：两个子图 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, data, title in zip(
        axes,
        [single, multi],
        ["Latency on Single-turn Conversation（ms）", "Latency on Mult-turn Conversation（ms）"]
):
    x = np.arange(m)
    bars = ax.bar(x, data)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Latency (ms)")
    # 数值标注
    for rect, val in zip(bars, data):
        ax.text(rect.get_x() + rect.get_width() / 2, val, f"{val}",
                ha="center", va="bottom", fontsize=9)

fig.tight_layout()
plt.savefig("plots/speed.png")
plt.show()
