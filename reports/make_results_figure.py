"""Draw the thesis' headline result (Table 4) so the README shows it at a glance."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Station MAE (mm) per day, from Table 4 of the thesis; p-values of the paired t-test.
days = ["11 Sep", "12 Sep", "13 Sep"]
mae_exp001 = [16.97, 38.34, 36.19]  # standard SST (baseline)
mae_exp002 = [17.34, 36.50, 31.30]  # 5 km SST
p_values = ["p = 0.045", "p = 0.002", "p < 0.001"]

x = np.arange(len(days))
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(x - 0.18, mae_exp001, 0.36, label="EXP_001 standard SST (baseline)", color="0.65")
ax.bar(x + 0.18, mae_exp002, 0.36, label="EXP_002 5 km SST", color="tab:blue")
for i in range(len(days)):
    change = 100 * (mae_exp002[i] - mae_exp001[i]) / mae_exp001[i]
    top = max(mae_exp001[i], mae_exp002[i])
    ax.text(x[i], top + 1.2, f"{change:+.1f}%\n{p_values[i]}", ha="center", fontsize=9)
ax.set(
    xticks=x,
    xticklabels=days,
    ylabel="Mean absolute error (mm)",
    ylim=(0, 48),
    title="Rainfall error at AEMET stations, September 2019 DANA",
)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
out = Path(__file__).parent / "figures" / "mae_by_day.png"
fig.savefig(out, dpi=140)
print(out)
