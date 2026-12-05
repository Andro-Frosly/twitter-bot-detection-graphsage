import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def generate_ontology_diagram():
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Two simple node circles: User (u) and User (v)
    c1 = Circle((1.8, 2.6), 0.85, facecolor="#f5f5f5", edgecolor="#222222", linewidth=1.6, zorder=3)
    c2 = Circle((8.2, 2.6), 0.85, facecolor="#f5f5f5", edgecolor="#222222", linewidth=1.6, zorder=3)
    ax.add_patch(c1)
    ax.add_patch(c2)

    ax.text(1.8, 2.72, "User (u)", ha="center", va="center", fontsize=11, fontweight="bold", color="#111111", zorder=4)
    ax.text(1.8, 2.38, "806 fitur", ha="center", va="center", fontsize=8.5, color="#444444", zorder=4)

    ax.text(8.2, 2.72, "User (v)", ha="center", va="center", fontsize=11, fontweight="bold", color="#111111", zorder=4)
    ax.text(8.2, 2.38, "Bot / Human", ha="center", va="center", fontsize=8.5, color="#444444", zorder=4)

    # 5 directed relations (solid straight/gentle arrows aligned with labels)
    directed = [
        (3.45, "Followers (berarah)"),
        (3.12, "Friends / Following (berarah)"),
        (2.80, "Mention (berarah)"),
        (2.48, "Reply (berarah)"),
        (2.16, "Quoted (berarah)"),
    ]
    for y, lbl in directed:
        y_end = 2.6 + (y - 2.8) * 0.65
        arr = FancyArrowPatch(
            (2.68, y_end),
            (7.32, y_end),
            connectionstyle="arc3,rad=0.0",
            arrowstyle="-|>", mutation_scale=12, linewidth=1.3, color="#222222", zorder=2
        )
        ax.add_patch(arr)
        ax.text(
            5.0, y_end, lbl,
            ha="center", va="center", fontsize=8.6, color="#111111",
            bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none"),
            zorder=5
        )

    # 2 undirected weighted relations (dashed double arrows)
    undirected = [
        (0.18, 1.77, "Co-URL (tak berarah, berbobot)"),
        (0.35, 1.33, "Co-Hashtag (tak berarah, berbobot)"),
    ]
    for rad, ly, lbl in undirected:
        arr = FancyArrowPatch(
            (2.60, 2.20), (7.40, 2.20),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="<|-|>", mutation_scale=12, linewidth=1.3, linestyle="--", color="#555555", zorder=2
        )
        ax.add_patch(arr)
        ax.text(
            5.0, ly, lbl,
            ha="center", va="center", fontsize=8.8, color="#333333",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="none"),
            zorder=5
        )

    ax.text(
        5.0, 4.95,
        "Ontologi Graf Multi-Relasi MGTAB (1 Jenis Simpul, 7 Jenis Busur)",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#111111"
    )

    out_path = os.path.join(OUT_DIR, "gambar1_ontologi_mgtab.png")
    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_architecture_diagram():
    fig, ax = plt.subplots(figsize=(11.0, 3.6), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        5.5, 3.3,
        "Arsitektur GraphSAGE dengan Pengayaan Fitur Struktural",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#000000"
    )

    blocks = [
        (0.3, 1.1, 1.7, 1.4, "Input Fitur\n\n20 Profil\n+ 18 Struktural\n= 38 Fitur", "#ffffff"),
        (2.4, 1.1, 1.8, 1.4, "Pre-process\n\nLinear (38→64)\nBatchNorm + ReLU\nDropout (0,3)", "#ffffff"),
        (4.6, 1.1, 2.0, 1.4, "Message Passing\n\n2× SAGEConv (64→64)\nMean + Skip-Sum\nBN + ReLU + Drop (0,3)", "#ffffff"),
        (7.0, 1.1, 1.8, 1.4, "Post-process\n\nLinear (64→32)\nReLU + Dropout (0,3)\nLinear (32→2)", "#ffffff"),
        (9.2, 1.25, 1.5, 1.1, "Output\n\nSoftmax\nHuman (0) / Bot (1)", "#ffffff"),
    ]

    for x, y, w, h, txt, fc in blocks:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.06",
            facecolor=fc, edgecolor="#000000", linewidth=1.2, zorder=3
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.4, color="#000000", zorder=4)

    # Arrows between blocks
    arrows = [(2.05, 2.35), (4.25, 4.55), (6.65, 6.95), (8.85, 9.15)]
    for x1, x2 in arrows:
        arr = FancyArrowPatch(
            (x1, 1.8), (x2, 1.8),
            arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color="#000000", zorder=2
        )
        ax.add_patch(arr)

    # Graph input arrow into Message Passing
    arr_g = FancyArrowPatch(
        (5.6, 0.55), (5.6, 1.05),
        arrowstyle="-|>", mutation_scale=11, linewidth=1.1, linestyle="--", color="#000000", zorder=2
    )
    ax.add_patch(arr_g)
    ax.text(5.6, 0.35, "Graf Gabungan (7 Relasi)", ha="center", va="center", fontsize=8.3, color="#000000")

    out_path = os.path.join(OUT_DIR, "gambar2_arsitektur_graphsage.png")
    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = generate_ontology_diagram()
    p2 = generate_architecture_diagram()
    print("Generated:", p1)
    print("Generated:", p2)
