"""Plot damage_map.csv -> damage_map.png (max relative error per bit, per site).

Usage:  python3 plot_damage_map.py
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("damage_map.csv")))
FLOOR, CEIL = 1e-9, 1e24            # where "no change" and NaN/Inf are drawn
COLORS = {"sign": "#7F77DD", "exponent": "#D85A30", "mantissa": "#1D9E75"}
TITLES = {"a": "A input (bf16)", "b": "B input (bf16)", "c": "C result (f32)"}

fig, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True)
for ax, site in zip(axes, ("a", "b", "c")):
    sel = [x for x in rows if x["site"] == site]
    nbits = 32 if site == "c" else 16
    for x in sel:
        bit, rel = int(x["bit"]), float(x["max_rel"])
        y = CEIL if rel == float("inf") else (FLOOR if rel == 0 else rel)
        marker = "x" if rel == float("inf") else ("o" if x["orig_bit"] == "0" else "s")
        ax.scatter(bit, y, color=COLORS[x["field"]], marker=marker, s=40,
                   facecolors="none" if marker == "s" else None)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 3, CEIL * 100)
    ax.set_xlim(nbits - 0.5, -0.5)           # MSB on the left, like the bit layout
    ax.set_xticks(range(nbits))
    ax.axhline(CEIL, color="#888", lw=0.5, ls=":")
    ax.axhline(FLOOR, color="#888", lw=0.5, ls=":")
    ax.text(nbits - 0.4, CEIL * 2, "NaN / Inf", fontsize=8, color="#666")
    ax.text(nbits - 0.4, FLOOR * 1.6, "no change", fontsize=8, color="#666")
    ax.set_title(TITLES[site], loc="left")
    ax.set_ylabel("max relative error")
    ax.grid(axis="y", lw=0.3, alpha=0.5)
axes[-1].set_xlabel("bit position (MSB left)")

handles = [plt.Line2D([], [], color=c, marker="o", ls="", label=f) for f, c in COLORS.items()]
handles += [plt.Line2D([], [], color="#444", marker="o", ls="", label="bit was 0"),
            plt.Line2D([], [], color="#444", marker="s", mfc="none", ls="", label="bit was 1"),
            plt.Line2D([], [], color="#444", marker="x", ls="", label="NaN/Inf (top line)")]
fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=9)
fig.suptitle("Damage map: one bit flip per run, 3 locations per bit "
             "(bottom line = no change)", x=0.01, ha="left")
fig.savefig("damage_map.png", dpi=150)
print("wrote damage_map.png")