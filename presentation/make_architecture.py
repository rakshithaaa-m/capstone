"""System architecture diagram for the Review 3 slides (orange PES theme)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).with_name("system_architecture.png")
BROWN, DARK, EDGE = "#7a3a12", "#3b2414", "#b5541c"
PANEL, PILL, BOX = "#fdf3ea", "#f7d6b6", "#ffffff"
plt.rcParams["font.family"] = "Segoe UI"

fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")


def rbox(x, y, w, h, fc, ec=EDGE, lw=1.6, r=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))


def node(x, y, w, h, title, sub="", fc=BOX, ec=EDGE, tc=DARK, ts=12.5, ss=10.5):
    rbox(x, y, w, h, fc, ec)
    cy = y + h / 2
    if sub:
        ax.text(x + w / 2, cy + 0.17, title, ha="center", va="center", fontsize=ts, weight="bold", color=tc)
        ax.text(x + w / 2, cy - 0.2, sub, ha="center", va="center", fontsize=ss, color=DARK)
    else:
        ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=ts, weight="bold", color=tc)


def arrow(x1, y1, x2, y2, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=BROWN, lw=2, ls=ls, mutation_scale=16))


def line(xs, ys):
    ax.plot(xs, ys, color=BROWN, lw=2, solid_capstyle="round")


def panel(x, y, w, h, title, fs=14):
    rbox(x, y, w, h, PANEL, r=0.2)
    tw = min(w - 0.1, 0.13 * len(title) * fs / 14 + 0.6)
    rbox(x + (w - tw) / 2, y + h - 0.32, tw, 0.62, PILL, r=0.12)
    ax.text(x + w / 2, y + h - 0.01, title, ha="center", va="center", fontsize=fs, weight="bold", color=DARK)


# title banner
rbox(4.9, 8.15, 6.2, 0.7, BROWN, ec=BROWN, r=0.12)
ax.text(8.0, 8.5, "System Architecture", ha="center", va="center", fontsize=21, weight="bold", color="white")

# ---------------------------------------------------------------- panel 1: data preparation
panel(0.2, 1.85, 3.3, 5.75, "Data Preparation")
node(0.45, 5.75, 2.8, 0.95, "Backblaze Dataset", "HDD SMART data, 2013–2026")
node(0.45, 4.25, 2.8, 0.95, "Data Cleaning", "& Preprocessing")
node(0.45, 2.55, 2.8, 1.15, "Feature Engineering", "212 features, 14-day label")
arrow(1.85, 5.75, 1.85, 5.2)
arrow(1.85, 4.25, 1.85, 3.7)

# ---------------------------------------------------------------- panel 2: model development
panel(3.8, 1.85, 3.5, 5.75, "Model Development (Offline)", fs=12)
node(4.05, 5.6, 3.0, 1.1, "Temporal Split", "Train / Val / Test\n1:10 undersampling (train)", ss=9.8)
node(4.05, 4.2, 3.0, 0.95, "LightGBM Training", "Optuna + 5 seeds")
node(4.05, 2.4, 3.0, 1.3, "Threshold & Risk\nCalibration", "", ts=12)
ax.text(5.55, 2.62, "Alert 0.73 · HIGH ≥ 0.721 · MED ≥ 0.033", ha="center", fontsize=9.3, color=DARK)
arrow(5.55, 5.6, 5.55, 5.15)
arrow(5.55, 4.2, 5.55, 3.7)
arrow(3.5, 4.7, 3.8, 4.7)

# ---------------------------------------------------------------- panel 3: daily prediction
panel(7.6, 1.85, 8.2, 5.75, "Daily Prediction & Decision Support (Online)")
arrow(7.3, 4.7, 7.6, 4.7)
node(7.85, 6.0, 2.2, 0.9, "Daily SMART Data", "latest records", ts=11.5)
node(10.45, 6.0, 2.3, 0.9, "Failure Prediction", "LightGBM ensemble", ts=11.5)
node(13.2, 6.0, 2.35, 0.9, "Risk Classification", "", ts=11.5)
arrow(10.05, 6.45, 10.45, 6.45)
arrow(12.75, 6.45, 13.2, 6.45)

# tiers
node(12.05, 4.75, 1.15, 0.8, "HIGH", "≥ 0.721", fc="#f9d4d4", ec="#c23b3b", tc="#b02020", ts=11.5, ss=10)
node(13.32, 4.75, 1.25, 0.8, "MEDIUM", "0.033–0.721", fc="#fdf0b8", ec="#c99a12", tc="#8a6500", ts=11.5, ss=9.5)
node(14.7, 4.75, 0.95, 0.8, "LOW", "< 0.033", fc="#d8f0d0", ec="#3f9142", tc="#2c6e2f", ts=11.5, ss=10)
line([14.37, 14.37], [6.0, 5.75]); line([12.62, 15.17], [5.75, 5.75])
for x in (12.62, 13.95, 15.17):
    arrow(x, 5.75, x, 5.55)
node(14.62, 3.7, 1.1, 0.6, "No Action", "", ts=10.5)
arrow(15.17, 4.75, 15.17, 4.3)

# alert queue branches straight from the prediction
node(7.85, 4.55, 3.4, 1.0, "Daily Alert Queue", "top 2,074 drives by risk score", ts=11.5, ss=10)
line([11.0, 11.0], [6.0, 5.85]); line([11.0, 9.55], [5.85, 5.85])
arrow(9.55, 5.85, 9.55, 5.55)
ax.text(9.55, 4.35, "reviewed by the operator in the dashboard", ha="center", fontsize=9, style="italic", color=DARK)

# at-risk path: HIGH and MEDIUM -> urgency + explanation -> agent -> human
line([12.62, 12.62], [4.75, 3.95]); line([13.95, 13.95], [4.75, 3.95]); line([9.15, 13.95], [3.95, 3.95])
arrow(9.15, 3.95, 9.15, 3.3)
ax.text(11.4, 4.05, "HIGH & MEDIUM drives", ha="center", fontsize=9.3, style="italic", color=DARK)
node(7.85, 2.2, 2.6, 1.1, "Urgency + Explanation", "XGBoost AFT + TreeSHAP", ts=11, ss=10)
node(10.85, 2.2, 2.6, 1.1, "Maintenance Agent", "draft ticket\nserver guard rails", ts=11, ss=9.8)
node(13.85, 2.2, 1.8, 1.1, "Human", "Approval", fc="#e6dcf7", ec="#6b4fb0", tc="#4b3290", ts=12, ss=12)
ax.texts[-1].set_weight("bold"); ax.texts[-1].set_color("#4b3290")
arrow(10.45, 2.75, 10.85, 2.75)
arrow(13.45, 2.75, 13.85, 2.75)

# ---------------------------------------------------------------- supporting modules
rbox(0.2, 0.3, 15.6, 1.2, PANEL, r=0.2)
rbox(0.5, 0.55, 2.6, 0.7, BROWN, ec=BROWN, r=0.12)
ax.text(1.8, 0.9, "Supporting Modules", ha="center", va="center", fontsize=13, weight="bold", color="white")
mods = [(4.2, "Dashboard", "Streamlit: fleet, drive explorer, agent"),
        (8.0, "Serving Database", "DuckDB"),
        (11.0, "Drift Monitor", "alert volume, PSI, AUPRC → Warn / Retrain")]
for x, t, s in mods:
    ax.text(x, 1.05, t, fontsize=12, weight="bold", color=DARK, va="center")
    ax.text(x, 0.72, s, fontsize=10.2, color=DARK, va="center")
ax.plot([3.6, 3.6], [0.5, 1.3], color=EDGE, lw=1)

fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
print(OUT)
