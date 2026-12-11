import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.family"] = "Times New Roman"
FILL, EDGE, WARM, INK, SUB = "#eef2fb", "#3a5f95", "#fbeee8", "#1a1a1a", "#666666"
W, H = 3.0, 1.45
X = [0.6, 4.1, 7.6]; Y = [5.2, 2.6, 0.0]          # bottom of each row
fig, ax = plt.subplots(figsize=(10.6 / 1.45, 7.55 / 1.45))
ax.set_xlim(-0.1, 10.75); ax.set_ylim(-0.12, 7.4); ax.axis("off")

def box(c, r, title, sub, fc=FILL, dashed=False):
    x, y = X[c], Y[r]
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.14", fc=fc, ec=EDGE, lw=1.6,
                                ls=(0, (4, 2)) if dashed else "-"))
    ax.text(x + W / 2, y + H * 0.66, title, ha="center", va="center", fontsize=11.2, weight="bold", color=INK)
    ax.text(x + W / 2, y + H * 0.3, sub, ha="center", va="center", fontsize=9.6, color=SUB, linespacing=1.15)

def arr(x1, y1, x2, y2, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, ls=ls, mutation_scale=13, shrinkA=0, shrinkB=0))

box(0, 0, "Daily SMART records", "212 features, past data only")
box(1, 0, "LightGBM ensemble", "5 seeds, failure within 14 d")
box(2, 0, "Risk tier", "HIGH / MEDIUM / LOW")
box(0, 1, "Fleet urgency", "XGBoost AFT ranking")
box(1, 1, "Root cause", "TreeSHAP + action table")
box(0, 2, "Drift monitor", "alert volume, PSI\n(no labels needed)", dashed=True)
box(1, 2, "Agent drafts ticket", "tools, server guard rails")
box(2, 2, "Human approval", "work order;\naction taken logged", fc=WARM)

g = 0.08
arr(X[0] + W + g, Y[0] + H / 2, X[1] - g, Y[0] + H / 2)
arr(X[1] + W + g, Y[0] + H / 2, X[2] - g, Y[0] + H / 2)
arr(X[0] + W / 2, Y[0] - g, X[0] + W / 2, Y[1] + H + g)
arr(X[1] + W / 2, Y[0] - g, X[1] + W / 2, Y[1] + H + g)
arr(X[1] + W / 2, Y[1] - g, X[1] + W / 2, Y[2] + H + g)
arr(X[0] + W * 0.75, Y[1] - g, X[1] - g, Y[2] + H * 0.8)
arr(X[2] + W * 0.5, Y[0] - g, X[1] + W + g, Y[2] + H * 0.72)
arr(X[1] + W + g, Y[2] + H / 2, X[2] - g, Y[2] + H / 2)
# gate label on tier -> agent arrow
ax.text(X[2] + 1.05, Y[1] + H * 0.5, "HIGH / MEDIUM\ndrives only", ha="left", va="center", fontsize=9.6,
        style="italic", color=INK, rotation=0)
# retraining loop: drift (left side) -> left margin -> above row 1 -> LightGBM top
lx, ty = 0.18, Y[0] + H + 0.42
ax.plot([X[0] - g, lx, lx, X[1] + W / 2], [Y[2] + H / 2, Y[2] + H / 2, ty, ty], color=INK, lw=1.4, ls=(0, (4, 2)))
arr(X[1] + W / 2, ty, X[1] + W / 2, Y[0] + H + g, ls=(0, (4, 2)))
ax.text((X[0] + X[1] + W / 2) / 2 + 0.4, ty + 0.2, "gated retraining, approved by a person", ha="center", va="center",
        fontsize=9.6, style="italic", color=INK)
fig.savefig(sys.argv[1], dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
