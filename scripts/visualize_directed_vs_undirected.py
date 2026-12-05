import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_node(ax, x, y, label, sublabel=None, fc="#f8fafc", ec="#1e293b"):
    c = Circle((x, y), 0.46, facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=4)
    ax.add_patch(c)
    if sublabel:
        ax.text(x, y + 0.09, label, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0f172a", zorder=5)
        ax.text(x, y - 0.16, sublabel, ha="center", va="center", fontsize=6.9, color="#475569", zorder=5)
    else:
        ax.text(x, y, label, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0f172a", zorder=5)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # =====================================================
    # PANEL KIRI: GRAF BERARAH (DIRECTED)
    # =====================================================
    ax = axes[0]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    panel_l = FancyBboxPatch(
        (0.15, 0.15), 5.7, 5.2,
        boxstyle="round,pad=0.05,rounding_size=0.15",
        facecolor="#f8fafc", edgecolor="#2563eb", linewidth=1.6, zorder=1
    )
    ax.add_patch(panel_l)

    ax.text(3.0, 4.98, "1. Graf Berarah (Directed)", ha="center", va="center", fontsize=12, fontweight="bold", color="#1d4ed8")
    ax.text(3.0, 4.62, "Relasi: Followers, Following, Mention, Reply, Quoted", ha="center", va="center", fontsize=8.6, color="#334155")

    draw_node(ax, 1.3, 3.1, "Akun A", "out=1, in=0", fc="#eff6ff", ec="#2563eb")
    draw_node(ax, 4.7, 3.1, "Akun B", "out=1, in=2", fc="#eff6ff", ec="#2563eb")
    draw_node(ax, 3.0, 1.65, "Akun C", "out=1, in=1", fc="#eff6ff", ec="#2563eb")

    # A -> B (satu arah)
    arr_ab = FancyArrowPatch((1.75, 3.1), (4.25, 3.1), arrowstyle="-|>", mutation_scale=15, linewidth=1.8, color="#2563eb", zorder=3)
    ax.add_patch(arr_ab)
    ax.text(3.0, 3.38, "A me-mention B\n(hanya 1 arah)", ha="center", va="bottom", fontsize=8.3, color="#1e3a8a",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#bfdbfe", lw=0.8), zorder=5)

    # B -> C dan C -> B (dua panah terpisah)
    arr_bc = FancyArrowPatch((4.42, 2.75), (3.32, 1.98), connectionstyle="arc3,rad=0.18",
                             arrowstyle="-|>", mutation_scale=14, linewidth=1.6, color="#0284c7", zorder=3)
    arr_cb = FancyArrowPatch((3.12, 2.08), (4.22, 2.85), connectionstyle="arc3,rad=0.18",
                             arrowstyle="-|>", mutation_scale=14, linewidth=1.6, color="#0d9488", zorder=3)
    ax.add_patch(arr_bc)
    ax.add_patch(arr_cb)
    ax.text(4.55, 2.02, "B → C dan C → B\ndihitung terpisah", ha="center", va="center", fontsize=7.8, color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#99f6e4", lw=0.8), zorder=5)

    # Catatan bawah panel kiri
    note_l = FancyBboxPatch(
        (0.4, 0.35), 5.2, 0.72,
        boxstyle="round,pad=0.04,rounding_size=0.1",
        facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1.0, zorder=2
    )
    ax.add_patch(note_l)
    ax.text(3.0, 0.71, "Inti: Urutan (u → v) bermakna beda dengan (v → u).\nArah dipecah menjadi out-degree (aksi) & in-degree (diterima).",
            ha="center", va="center", fontsize=8.3, color="#1e3a8a", zorder=4)

    # =====================================================
    # PANEL KANAN: GRAF TAK BERARAH (UNDIRECTED)
    # =====================================================
    ax = axes[1]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    panel_r = FancyBboxPatch(
        (0.15, 0.15), 5.7, 5.2,
        boxstyle="round,pad=0.05,rounding_size=0.15",
        facecolor="#f8fafc", edgecolor="#d97706", linewidth=1.6, zorder=1
    )
    ax.add_patch(panel_r)

    ax.text(3.0, 4.98, "2. Graf Tak Berarah (Undirected)", ha="center", va="center", fontsize=12, fontweight="bold", color="#b45309")
    ax.text(3.0, 4.62, "Relasi: Co-URL dan Co-Hashtag (Berbobot PMI)", ha="center", va="center", fontsize=8.6, color="#334155")

    draw_node(ax, 1.3, 3.1, "Akun A", "deg=2, sum=1,07", fc="#fffbeb", ec="#d97706")
    draw_node(ax, 4.7, 3.1, "Akun B", "deg=1, sum=0,65", fc="#fffbeb", ec="#d97706")
    draw_node(ax, 3.0, 1.65, "Akun C", "deg=1, sum=0,42", fc="#fffbeb", ec="#d97706")

    # A -- B (garis tak berarah)
    line_ab = FancyArrowPatch((1.75, 3.1), (4.25, 3.1), arrowstyle="<|-|>", mutation_scale=13,
                              linewidth=1.8, linestyle="--", color="#d97706", zorder=3)
    ax.add_patch(line_ab)
    ax.text(3.0, 3.38, "Sama-sama pakai #Timnas\n(timbal balik, w = 0,65)", ha="center", va="bottom", fontsize=8.3, color="#92400e",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#fde68a", lw=0.8), zorder=5)

    # A -- C (garis tak berarah)
    line_ac = FancyArrowPatch((1.58, 2.75), (2.70, 1.98), arrowstyle="<|-|>", mutation_scale=13,
                              linewidth=1.8, linestyle="--", color="#b45309", zorder=3)
    ax.add_patch(line_ac)
    ax.text(1.45, 1.95, "Sama-sama\nbagikan URL\n(w = 0,42)", ha="center", va="center", fontsize=7.8, color="#92400e",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#fde68a", lw=0.8), zorder=5)

    # Catatan bawah panel kanan
    note_r = FancyBboxPatch(
        (0.4, 0.35), 5.2, 0.72,
        boxstyle="round,pad=0.04,rounding_size=0.1",
        facecolor="#fffbeb", edgecolor="#fcd34d", linewidth=1.0, zorder=2
    )
    ax.add_patch(note_r)
    ax.text(3.0, 0.71, "Inti: Hubungan (u ↔ v) setara dengan (v ↔ u).\nDiukur dengan degree, total bobot (strength), & rata-rata bobot.",
            ha="center", va="center", fontsize=8.3, color="#92400e", zorder=4)

    plt.tight_layout(pad=0.4)
    out_path = os.path.join(OUT_DIR, "5_berarah_vs_tak_berarah.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
