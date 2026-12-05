"""Charts (from result files) and design diagrams for the capstone report."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse
import pandas as pd

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY, DARK, RED, GREEN = "#2a6fdb", "#e8833a", "#9aa5b1", "#1f2933", "#d64545", "#3f9142"
LIGHT = "#e8f0fc"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(name):
    plt.savefig(OUT / name, facecolor="white")
    plt.close()


# ---------------------------------------------------------------- charts
# tiers
fig, ax = plt.subplots(figsize=(6.4, 3.0))
tiers = ["HIGH", "MEDIUM", "LOW"]
share_fleet = [4841 / 363405 * 100, 57075 / 363405 * 100, 301489 / 363405 * 100]
share_fail = [67.3, 16.9, 15.8]
x = range(3)
ax.bar([i - 0.2 for i in x], share_fleet, 0.38, color=GREY, label="Share of fleet (%)")
ax.bar([i + 0.2 for i in x], share_fail, 0.38, color=BLUE, label="Share of failing drives caught (%)")
for i in x:
    ax.text(i - 0.2, share_fleet[i] + 1.5, f"{share_fleet[i]:.1f}", ha="center", fontsize=9)
    ax.text(i + 0.2, share_fail[i] + 1.5, f"{share_fail[i]:.1f}", ha="center", fontsize=9)
ax.set_xticks(list(x), tiers)
ax.set_ylabel("Percent")
ax.set_ylim(0, 95)
ax.legend(frameon=False, fontsize=9)
save("chart_tiers.png")

# lead time
lt = pd.read_csv(REPO / "results_model2/leadtime.csv").sort_values("horizon_days", ascending=False)
fig, ax = plt.subplots(figsize=(6.0, 2.8))
ax.plot(lt["horizon_days"], lt["share_flagged_high"] * 100, "o-", color=BLUE)
for h, s in zip(lt["horizon_days"], lt["share_flagged_high"] * 100):
    ax.text(h, s + 1.5, f"{s:.1f}%", ha="center", fontsize=9)
ax.set_xlabel("Days before failure")
ax.set_ylabel("Failing drives at or above\nthe alert threshold (%)")
ax.invert_xaxis()
ax.set_ylim(25, 62)
save("chart_leadtime.png")

# SHAP
sh = pd.read_csv(REPO / "results_model2/shap_top_features.csv").head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.0, 3.2))
ax.barh(sh["feature"], sh["mean_abs_shap"], color=BLUE)
ax.set_xlabel("Mean |SHAP value|")
save("chart_shap.png")

# shortcuts
sc = pd.read_csv(REPO / "results_shortcuts/shortcuts.csv")
rows = [("R0", "Honest protocol (ours)"), ("S2", "Never-failing drives as negatives"),
        ("S5", "Same-day detection label"), ("S4", "Failure day counted as positive"),
        ("S6c", "Split by drive (control)"), ("S6", "Random row split"),
        ("S1:1:100", "Test undersampled 1:100"), ("S1:1:1", "Test undersampled 1:1"),
        ("S-all", "Four shortcuts stacked")]
vals = []
for key, label in rows:
    if key.startswith("S1:"):
        r = sc[(sc["id"] == "S1") & (sc["protocol"].str.endswith(key[3:]))]
    else:
        r = sc[sc["id"] == key]
    vals.append((label, float(r["auprc"].iloc[0])))
fig, ax = plt.subplots(figsize=(6.4, 3.3))
labels, v = zip(*vals[::-1])
colors = [BLUE if l.startswith("Honest") else ORANGE for l in labels]
ax.barh(labels, v, color=colors)
for i, val in enumerate(v):
    ax.text(val + 0.01, i, f"{val:.3f}", va="center", fontsize=9)
ax.set_xlabel("AUPRC of the same model")
ax.set_xlim(0, 1.12)
save("chart_shortcuts.png")

# alert budget curve (from deployment.json)
dep = json.loads((REPO / "results_deploy2026/deployment.json").read_text())
bc = pd.DataFrame(dep["alert_policy"]["budget_curve_2026"])
fig, ax = plt.subplots(figsize=(6.0, 2.9))
ax.plot(bc["k"], bc["catch_rate"] * 100, "o-", color=ORANGE, label="Failing drives caught (%)")
ax.plot(bc["k"], bc["row_precision"] * 100, "o-", color=BLUE, label="Alerted drive-days that precede a failure (%)")
ax.set_xscale("log")
ax.axvline(2074, color=GREY, ls="--", lw=1)
ax.text(2074, 72, " adopted\n 2,074/day", fontsize=8, color=DARK)
ax.set_xlabel("Daily alert budget (drives, log scale)")
ax.set_ylabel("Percent")
ax.legend(frameon=False, fontsize=8, loc="center left")
save("chart_budget.png")

# enforcement study
fig, ax = plt.subplots(figsize=(6.0, 2.8))
models = ["GPT-OSS-120B", "GPT-OSS-20B"]
E, P = [0, 1], [0, 8]
ax.bar([0 - 0.2, 1 - 0.2], E, 0.38, color=BLUE, label="Code-enforced (E)")
ax.bar([0 + 0.2, 1 + 0.2], P, 0.38, color=ORANGE, label="Prompt-only (P)")
for i in range(2):
    ax.text(i - 0.2, E[i] + 0.2, f"{E[i]}/62", ha="center", fontsize=9)
    ax.text(i + 0.2, P[i] + 0.2, f"{P[i]}/62", ha="center", fontsize=9)
ax.set_xticks([0, 1], models)
ax.set_ylabel("Runs with a rule violation")
ax.set_ylim(0, 10)
ax.legend(frameon=False, fontsize=9)
save("chart_enforcement.png")

# urgency
u = json.loads((REPO / "results_model2/urgency.json").read_text())["mean_urgency_by_tier"]
fig, ax = plt.subplots(figsize=(5.0, 2.6))
ax.bar(tiers, [u[t] for t in tiers], color=[RED, ORANGE, GREEN])
for i, t in enumerate(tiers):
    ax.text(i, u[t] + 2, f"{u[t]:.1f}", ha="center", fontsize=9)
ax.set_ylabel("Mean fleet urgency (%)")
ax.set_ylim(0, 112)
save("chart_urgency.png")


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, fc=LIGHT, ec=BLUE, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, text="", fs=8, color=DARK, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, ls=ls))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=fs, color=DARK)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w * 2)
    ax.set_ylim(0, h * 2)
    ax.axis("off")
    return fig, ax


# Level-0 context diagram
fig, ax = canvas(7, 3.2)
box(ax, 5.0, 2.4, 4.0, 1.6, "Hard-drive failure\nmanagement system", fc="#d9e6fb", bold=True, fs=11)
box(ax, 0.2, 4.6, 3.2, 1.0, "Backblaze daily\nSMART snapshots")
box(ax, 0.2, 0.6, 3.2, 1.0, "LLM provider\n(Groq API)")
box(ax, 10.6, 4.6, 3.2, 1.0, "Operator /\nmaintenance engineer")
box(ax, 10.6, 0.6, 3.2, 1.0, "Simulated inventory,\nrostering, ticketing")
arrow(ax, 3.4, 5.1, 5.0, 3.6, "drive-day records")
arrow(ax, 3.4, 1.1, 5.0, 2.7, "tool calls / replies")
arrow(ax, 5.0, 2.9, 3.4, 1.4)
arrow(ax, 9.0, 3.6, 10.6, 5.0)
ax.text(9.0, 5.25, "tiers, queue, tickets", fontsize=8)
arrow(ax, 10.6, 4.7, 9.0, 3.3, ls="--")
ax.text(10.0, 3.55, "approve / reject", fontsize=8)
arrow(ax, 9.0, 2.7, 10.6, 1.1, "parts, slot, draft")
save("dfd_level0.png")

# Level-1 DFD / pipeline
fig, ax = canvas(7.6, 4.4)
y1, y2, y3 = 6.6, 4.0, 1.2
box(ax, 0.2, y1, 2.6, 1.2, "1. Acquire &\nclean data")
box(ax, 3.3, y1, 2.6, 1.2, "2. Labels &\n212 features")
box(ax, 6.4, y1, 2.6, 1.2, "3. Time split &\nundersampling")
box(ax, 9.5, y1, 2.6, 1.2, "4. LightGBM\n5-seed ensemble")
box(ax, 12.5, y1, 2.6, 1.2, "5. Threshold &\ntiers (validation)")
for a, b in [(2.8, 3.3), (5.9, 6.4), (9.0, 9.5), (12.1, 12.5)]:
    arrow(ax, a, y1 + 0.6, b, y1 + 0.6)
box(ax, 0.2, y2, 2.9, 1.2, "6. Daily scoring\n& alert queue (top-k)")
box(ax, 3.6, y2, 2.9, 1.2, "7. Urgency ranking\n(XGBoost AFT)")
box(ax, 7.0, y2, 2.9, 1.2, "8. TreeSHAP root\ncause & action")
box(ax, 10.4, y2, 2.9, 1.2, "9. Serving DB\n(DuckDB)")
arrow(ax, 13.8, y1, 1.6, y2 + 1.2)
for a, b in [(3.1, 3.6), (6.5, 7.0), (9.9, 10.4)]:
    arrow(ax, a, y2 + 0.6, b, y2 + 0.6)
box(ax, 1.0, y3, 3.2, 1.2, "10. Dashboard\n(Streamlit)")
box(ax, 5.2, y3, 3.2, 1.2, "11. Guarded agent\n(drafts tickets)")
box(ax, 9.4, y3, 3.0, 1.2, "12. Human approval", fc="#fde8d8", ec=ORANGE)
box(ax, 12.8, y3, 2.4, 1.2, "13. Drift\nmonitor")
arrow(ax, 11.8, y2, 2.6, y3 + 1.2)
arrow(ax, 4.2, y3 + 0.6, 5.2, y3 + 0.6)
arrow(ax, 8.4, y3 + 0.6, 9.4, y3 + 0.6)
arrow(ax, 12.8, y3 + 1.2, 12.0, y2)
save("dfd_level1.png")

# deployment / layered architecture
fig, ax = canvas(7, 4.2)
layers = [("Presentation layer", "Streamlit dashboard: Fleet overview · Drive explorer · Agent workspace", 6.6),
          ("Application layer", "Agent runtime (server guards, tools, fallback) · Drift monitor · Alert queue", 4.9),
          ("Model layer", "LightGBM ensemble · XGBoost AFT urgency · TreeSHAP · root causes", 3.2),
          ("Data layer", "Parquet feature store · DuckDB serving tables · result files (JSON/CSV)", 1.5)]
for name, desc, y in layers:
    box(ax, 0.2, y, 2.8, 1.2, name, fc="#d9e6fb", bold=True)
    box(ax, 3.3, y, 10.4, 1.2, desc, fs=9)
for y in (6.6, 4.9, 3.2):
    arrow(ax, 8.5, y, 8.5, y - 0.5)
save("architecture_layers.png")

# agent sequence diagram
fig, ax = canvas(7.4, 4.8)
actors = ["Operator", "Dashboard", "Agent server", "LLM", "Tools"]
xs = [1.2, 4.2, 7.2, 10.2, 13.2]
for a, xx in zip(actors, xs):
    box(ax, xx - 1.1, 8.4, 2.2, 0.8, a, fc="#d9e6fb", bold=True)
    ax.plot([xx, xx], [0.3, 8.4], color=GREY, lw=0.8, ls="--")
msgs = [(0, 1, "select drive, Run agent"), (1, 2, "frozen prediction + root cause"),
        (2, 3, "prompt + evidence (LOW drives stop here)"), (3, 2, "tool call: parts / slot"),
        (2, 4, "validated call (model locked, MEDIUM → routine)"), (4, 2, "simulated result"),
        (3, 2, "draft_maintenance_ticket(action)"), (2, 2, "attach serial, model, tier, root cause"),
        (2, 1, "DRAFT ticket + tool trace"), (1, 0, "review: approve or reject")]
y = 7.8
for s, t, label in msgs:
    if s == t:
        ax.annotate("", xy=(xs[s] + 0.05, y - 0.3), xytext=(xs[s] + 0.05, y),
                    arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-1.5", color=DARK))
        ax.text(xs[s] + 0.7, y - 0.15, label, fontsize=7.5)
    else:
        arrow(ax, xs[s], y, xs[t], y)
        ax.text((xs[s] + xs[t]) / 2, y + 0.14, label, ha="center", fontsize=7.5, bbox=dict(fc='white', ec='none', pad=0.5))
    y -= 0.75
save("sequence_agent.png")

# use-case diagram
fig, ax = canvas(7, 4.2)
ax.add_patch(FancyBboxPatch((3.0, 0.3), 8.6, 7.8, boxstyle="round,pad=0.02", fc="white", ec=DARK, lw=1))
ax.text(7.3, 7.75, "Failure management system", ha="center", fontsize=10, fontweight="bold")
cases = ["View fleet tiers and alert queue", "Adjust daily alert budget", "Inspect a drive's prediction",
         "See root cause and action", "Run agent / draft ticket", "Approve or reject a ticket",
         "Check drift status"]
ys = [6.9, 6.0, 5.1, 4.2, 3.3, 2.4, 1.5]
for c, yy in zip(cases, ys):
    ax.add_patch(Ellipse((7.3, yy), 6.4, 0.7, fc=LIGHT, ec=BLUE))
    ax.text(7.3, yy, c, ha="center", va="center", fontsize=8.5)


def stick(x, y, name):
    ax.add_patch(plt.Circle((x, y + 0.9), 0.25, fc="white", ec=DARK))
    ax.plot([x, x], [y + 0.65, y - 0.1], color=DARK)
    ax.plot([x - 0.4, x + 0.4], [y + 0.35, y + 0.35], color=DARK)
    ax.plot([x, x - 0.35], [y - 0.1, y - 0.6], color=DARK)
    ax.plot([x, x + 0.35], [y - 0.1, y - 0.6], color=DARK)
    ax.text(x, y - 0.95, name, ha="center", fontsize=9)


stick(1.2, 4.2, "Operator")
stick(13.2, 4.2, "LLM agent")
for yy in ys:
    ax.plot([1.6, 4.1], [4.6, yy], color=GREY, lw=0.7)
ax.plot([12.8, 10.5], [4.6, 3.3], color=GREY, lw=0.7)
save("usecase.png")

# temporal split timeline
fig, ax = plt.subplots(figsize=(6.6, 1.5))
ax.barh(0, 12.2, left=2013.27, color=BLUE, height=0.5)
ax.barh(0, 0.46, left=2025.50, color=ORANGE, height=0.5)
ax.barh(0, 0.46, left=2026.0, color=GREEN, height=0.5)
ax.text(2019.3, 0, "Train 2013-04-10 → 2025-06-16 (616.4 M drive-days)", ha="center", va="center",
        color="white", fontsize=9)
ax.text(2025.73, 0.42, "Validation", ha="center", fontsize=8)
ax.text(2026.23, -0.5, "Test", ha="center", fontsize=8)
ax.set_yticks([])
ax.set_xlim(2013, 2026.7)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Year (14-day gaps between splits)")
save("timeline_split.png")

print(sorted(p.name for p in OUT.iterdir()))
