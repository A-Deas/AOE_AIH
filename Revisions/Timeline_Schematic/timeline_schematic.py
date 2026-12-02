
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ---------------------------------------------------------------------
# Figure settings
# ---------------------------------------------------------------------

OBS_COLOR = "#9673B9"      
BLACKOUT_COLOR = "#222222"  # Near-black

FIG_WIDTH = 11
FIG_HEIGHT = 3.2

# Illustrative timeline coordinates (not actual durations)
INDEX = 0
PREDICTION = 8
OUTCOME = 10

# ---------------------------------------------------------------------
# Create figure
# ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

bar_y = 0.8
bar_height = 0.38

# Observation window
ax.add_patch(
    Rectangle(
        (INDEX, bar_y),
        PREDICTION - INDEX,
        bar_height,
        facecolor=OBS_COLOR,
        edgecolor="none"
    )
)

# 30-day blackout window
ax.add_patch(
    Rectangle(
        (PREDICTION, bar_y),
        OUTCOME - PREDICTION,
        bar_height,
        facecolor=BLACKOUT_COLOR,
        edgecolor="none"
    )
)

# Window labels
ax.text(
    (INDEX + PREDICTION) / 2,
    bar_y + bar_height / 2,
    "Observation window",
    ha="center",
    va="center",
    fontsize=12,
    color="white",
    fontweight="bold"
)

ax.text(
    (PREDICTION + OUTCOME) / 2,
    bar_y + bar_height / 2,
    "30-day blackout\nwindow",
    ha="center",
    va="center",
    fontsize=12,
    color="white",
    fontweight="bold"
)

# Timeline markers and labels
markers = [
    (INDEX, "Index date"),
    (PREDICTION, "Prediction date"),
    (OUTCOME, "Outcome date")
]

for x, label in markers:
    ax.plot(
        [x, x],
        [bar_y - 0.10, bar_y + bar_height + 0.10],
        color="black",
        linewidth=1.5
    )

    ax.text(
        x,
        bar_y - 0.18,
        label,
        ha="center",
        va="top",
        fontsize=11
    )

# Direction of time
# arrow_y = 0.30

# ax.annotate(
#     "",
#     xy=(OUTCOME, arrow_y),
#     xytext=(INDEX, arrow_y),
#     arrowprops=dict(arrowstyle="->", color="black", lw=1.2)
# )

# ---------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------

ax.set_xlim(-0.5, 10.5)
ax.set_ylim(-0.15, 1.65)
ax.axis("off")

plt.tight_layout()

# Save for manuscript
fig.savefig(
    "/Users/p5d/Documents/Python/ML_Opioid_Study_Blackout/Revisions/Timeline_Schematic/aoe_prediction_timeline.pdf",
    bbox_inches="tight"
)

fig.savefig(
    "/Users/p5d/Documents/Python/ML_Opioid_Study_Blackout/Revisions/Timeline_Schematic/aoe_prediction_timeline.png",
    dpi=300,
    bbox_inches="tight"
)

# plt.show()
