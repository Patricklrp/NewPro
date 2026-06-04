from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA = [
    (100, 23.8, 8.065, 61.72, 54.42),
    (300, 22.4, 7.819, 61.15, 54.34),
    (500, 21.2, 8.040, 56.18, 53.21),
    (700, 22.6, 7.430, 62.23, 54.27),
    (800, 19.0, 6.540, 59.62, 54.26),
    (850, 19.6, 7.400, 60.64, 54.48),
    (900, 20.2, 6.958, 61.401, 54.360),
    (950, 19.6, 7.250, 61.21, 54.24),
    (999, 23.8, 8.065, 61.72, 54.42),
]


def main() -> None:
    ts = [x[0] for x in DATA]
    chairs = [x[1] for x in DATA]
    out_dir = Path("plots")
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "single_step_denoise_t_chairs.png"

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=180)

    ax.plot(ts, chairs, marker="o", linewidth=2.4, label="Single-step denoising")
    ax.axhline(26.2, linestyle="--", linewidth=1.8, color="#7f7f7f", label="regular 26.2")
    ax.axhline(18.4, linestyle="--", linewidth=1.8, color="#2ca02c", label="DeGF 18.4")

    best_idx = chairs.index(min(chairs))
    ax.scatter([ts[best_idx]], [chairs[best_idx]], s=95, zorder=5, color="#d62728")
    ax.annotate(
        "best CHAIRs: t=800",
        xy=(ts[best_idx], chairs[best_idx]),
        xytext=(ts[best_idx] + 25, chairs[best_idx] + 5),
        arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#555"},
        fontsize=10,
    )

    ax.set_title("CHAIRs by Single-step Denoising Timestep")
    ax.set_xlabel("Denoising timestep t")
    ax.set_ylabel("CHAIRs (%)")
    ax.set_xticks(ts)
    ax.set_ylim(17.5, 27.2)
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    print(out.resolve())


if __name__ == "__main__":
    main()
