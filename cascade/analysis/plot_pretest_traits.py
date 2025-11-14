import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# === 1. Load measured traits ===
with open("./pretest_output/traits_measured.json", "r") as f:
    data = json.load(f)

# Persuasion (q) and Agreeableness (alpha)
q = {int(k): v for k, v in data["q"].items()}
alpha = {int(k): v for k, v in data["alpha"].items()}
persuasion_levels = data["trait_assign"]["persuasion_levels"]
agreeableness_levels = data["trait_assign"]["agreeableness_levels"]

df_q = pd.DataFrame({
    "agent": list(q.keys()),
    "score": list(q.values()),
    "level": persuasion_levels
})
df_a = pd.DataFrame({
    "agent": list(alpha.keys()),
    "score": list(alpha.values()),
    "level": agreeableness_levels
})

# === 2. Compute means and SE per group ===
def group_stats(df):
    grouped = df.groupby("level")["score"]
    means = grouped.mean()
    stds = grouped.std()
    counts = grouped.count()
    se = stds / np.sqrt(counts)
    return means, se

means_q, se_q = group_stats(df_q)
means_a, se_a = group_stats(df_a)

# === 3. Function to add significance bars ===
def add_significance_bar(ax, x1, x2, y, text, h=0.01):
    """Add a horizontal bar with significance stars between two bars."""
    # Draw vertical lines
    ax.plot([x1, x1], [y, y+h], lw=1.2, c='black')
    ax.plot([x2, x2], [y, y+h], lw=1.2, c='black')
    # Draw horizontal line
    ax.plot([x1, x2], [y+h, y+h], lw=1.2, c='black')
    # Add text above the horizontal line
    ax.text((x1+x2)/2, y+h+0.01, text, ha='center', va='bottom', fontsize=11, fontweight='bold')

# === 4. Plot styling ===
plt.rcParams.update({
    "font.size": 14,
    "axes.spines.top": False,
    "axes.spines.right": False
})

order = ["low", "medium", "high"]
y_max = 1.15  # increased to fit significance bars

# === 5. Plot persuasion ===
fig, ax = plt.subplots(figsize=(5, 5))
bars = ax.bar(order, [means_q[l] for l in order],
              yerr=[se_q[l] for l in order],
              capsize=6, color="#1f77b4")

ax.set_title("Persuasiveness (q)")
ax.set_xlabel("Trait Level")
ax.set_ylabel("Mean Belief Shift")
ax.set_ylim(0, y_max)
ax.grid(axis="y", linestyle="--", alpha=0.6)

# Add significance bars for persuasion
# All comparisons: p < 0.001 (***), so we use ***
max_height = max([means_q[l] + se_q[l] for l in order])
y_base = max_height + 0.02

# low vs medium: p < 1e-6 (***)
add_significance_bar(ax, 0, 0.95, y_base, '***')

# medium vs high: p = 3.186e-06 (***)
add_significance_bar(ax, 1.05, 2, y_base, '***')

# low vs high: p < 1e-6 (***)
add_significance_bar(ax, 0, 2, y_base + 0.062, '***')

plt.tight_layout()
plt.savefig("./pretest_output/persuasiveness_bar.pdf", dpi=300)
plt.close()

# === 6. Plot agreeableness ===
fig, ax = plt.subplots(figsize=(5, 5))
bars = ax.bar(order, [means_a[l] for l in order],
              yerr=[se_a[l] for l in order],
              capsize=6, color="#ff7f0e")

ax.set_title("Agreeableness (α)")
ax.set_xlabel("Trait Level")
ax.set_ylabel("Mean Belief Shift")
ax.set_ylim(0, y_max)
ax.grid(axis="y", linestyle="--", alpha=0.6)

# Add significance bars for agreeableness
# All comparisons: p < 0.001 (***), so we use ***
max_height = max([means_a[l] + se_a[l] for l in order])
y_base = max_height + 0.02

# low vs medium: p = 2.303e-04 (***)
add_significance_bar(ax, 0, 0.95, y_base, '***')

# medium vs high: p < 1e-6 (***)
add_significance_bar(ax, 1.05, 2, y_base, '***')

# low vs high: p = 4.617e-06 (Holm corrected) (***)
add_significance_bar(ax, 0, 2, y_base + 0.062, '***')

plt.tight_layout()
plt.savefig("./pretest_output/agreeableness_bar.pdf", dpi=300)
plt.close()
