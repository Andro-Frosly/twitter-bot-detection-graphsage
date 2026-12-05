import os
import torch
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "MGTAB")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

edge_index = torch.load(os.path.join(DATA_DIR, "edge_index.pt"), map_location="cpu", weights_only=False)
edge_type = torch.load(os.path.join(DATA_DIR, "edge_type.pt"), map_location="cpu", weights_only=False)
edge_weight = torch.load(os.path.join(DATA_DIR, "edge_weight.pt"), map_location="cpu", weights_only=False)
labels_bot = torch.load(os.path.join(DATA_DIR, "labels_bot.pt"), map_location="cpu", weights_only=False)

# Bersihkan self-loop
non_loop = edge_index[0] != edge_index[1]
src = edge_index[0, non_loop]
dst = edge_index[1, non_loop]
et = edge_type[non_loop]
ew = edge_weight[non_loop]

# Pilih seed node Bot yang terhubung dengan relasi berarah (0-4) dan tak berarah (5-6)
dir_mask = et <= 4
undir_mask = et >= 5
deg_dir = torch.bincount(src[dir_mask], minlength=len(labels_bot))
deg_undir = torch.bincount(torch.cat([src[undir_mask], dst[undir_mask]]), minlength=len(labels_bot))

candidates = torch.where((labels_bot == 1) & (deg_dir >= 4) & (deg_dir <= 10) & (deg_undir >= 3) & (deg_undir <= 10))[0]
seed = int(candidates[0].item())

# Ambil tetangga 1-hop dari seed (maks 25 node total agar visualisasi rapi & terbaca)
m_seed = (src == seed) | (dst == seed)
neigh = torch.unique(torch.cat([src[m_seed], dst[m_seed]])).tolist()
sub_nodes = [seed] + [n for n in neigh if n != seed][:23]
sub_set = set(sub_nodes)

# Bangun MultiDiGraph untuk membedakan relasi berarah dan tak berarah
G_dir = nx.DiGraph()
G_undir = nx.Graph()
for n in sub_nodes:
    lbl = int(labels_bot[n].item())
    G_dir.add_node(n, label=lbl)
    G_undir.add_node(n, label=lbl)

# Deduplikasi per pasangan agar panah bersih
for s, d, t, w in zip(src.tolist(), dst.tolist(), et.tolist(), ew.tolist()):
    if s in sub_set and d in sub_set:
        if t <= 4:
            # Kelompokkan 5 relasi berarah
            G_dir.add_edge(s, d, rel=t)
        else:
            # 2 relasi tak berarah berbobot (Co-URL / Co-Hashtag)
            G_undir.add_edge(s, d, rel=t, weight=w)

fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
fig.patch.set_facecolor("white")

# Gunakan gabungan graf untuk tata letak yang rapi
G_layout = nx.compose(G_dir.to_undirected(), G_undir)
pos = nx.spring_layout(G_layout, seed=42, k=0.95, iterations=120)

# Gambar edge berarah (Followers/Following/Mention/Reply/Quoted)
dir_follow = [(u, v) for u, v, d in G_dir.edges(data=True) if d["rel"] in (0, 1)]
dir_inter = [(u, v) for u, v, d in G_dir.edges(data=True) if d["rel"] in (2, 3, 4)]
undir_url = [(u, v) for u, v, d in G_undir.edges(data=True) if d["rel"] == 5]
undir_hash = [(u, v) for u, v, d in G_undir.edges(data=True) if d["rel"] == 6]

if dir_follow:
    nx.draw_networkx_edges(
        G_dir, pos, edgelist=dir_follow, edge_color="#2563eb",
        arrows=True, arrowsize=13, width=1.4, alpha=0.65,
        connectionstyle="arc3,rad=0.08", ax=ax
    )
if dir_inter:
    nx.draw_networkx_edges(
        G_dir, pos, edgelist=dir_inter, edge_color="#0d9488",
        arrows=True, arrowsize=13, width=1.5, alpha=0.75,
        connectionstyle="arc3,rad=-0.10", ax=ax
    )
if undir_url:
    nx.draw_networkx_edges(
        G_undir, pos, edgelist=undir_url, edge_color="#d97706",
        style="dashed", width=1.6, alpha=0.75, ax=ax
    )
if undir_hash:
    nx.draw_networkx_edges(
        G_undir, pos, edgelist=undir_hash, edge_color="#9333ea",
        style="dotted", width=1.9, alpha=0.80, ax=ax
    )

# Gambar node (Human = Biru Muda/Hijau, Bot = Merah, Seed = Emas/Kuning)
node_colors = []
node_sizes = []
for n in G_layout.nodes():
    if n == seed:
        node_colors.append("#facc15")
        node_sizes.append(620)
    elif G_layout.nodes[n]["label"] == 1:
        node_colors.append("#ef4444")
        node_sizes.append(360)
    else:
        node_colors.append("#22c55e")
        node_sizes.append(360)

nx.draw_networkx_nodes(
    G_layout, pos, node_color=node_colors, node_size=node_sizes,
    edgecolors="#111827", linewidths=1.2, ax=ax
)
nx.draw_networkx_labels(G_layout, pos, font_size=7.5, font_weight="bold", font_color="#111827", ax=ax)

n_human = sum(1 for n in G_layout.nodes() if G_layout.nodes[n]["label"] == 0)
n_bot = sum(1 for n in G_layout.nodes() if G_layout.nodes[n]["label"] == 1)

legend_handles = [
    mlines.Line2D([], [], color="#facc15", marker="o", linestyle="None", markersize=11, markeredgecolor="#111827", label=f"Akun Target (Bot #{seed})"),
    mlines.Line2D([], [], color="#ef4444", marker="o", linestyle="None", markersize=9, markeredgecolor="#111827", label=f"Akun Bot ({n_bot} simpul)"),
    mlines.Line2D([], [], color="#22c55e", marker="o", linestyle="None", markersize=9, markeredgecolor="#111827", label=f"Akun Human ({n_human} simpul)"),
    mlines.Line2D([], [], color="#2563eb", linewidth=1.8, label=f"Followers / Following (berarah: {len(dir_follow)})"),
    mlines.Line2D([], [], color="#0d9488", linewidth=1.8, label=f"Mention / Reply / Quoted (berarah: {len(dir_inter)})"),
    mlines.Line2D([], [], color="#d97706", linewidth=1.8, linestyle="--", label=f"Co-URL (tak berarah, berbobot: {len(undir_url)})"),
    mlines.Line2D([], [], color="#9333ea", linewidth=2.0, linestyle=":", label=f"Co-Hashtag (tak berarah, berbobot: {len(undir_hash)})"),
]
ax.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.02),
    ncol=2,
    frameon=True,
    facecolor="white",
    edgecolor="#cbd5e1",
    fontsize=8.5
)
ax.margins(0.08)

ax.set_title(
    f"Sampel Subgraf Multi-Relasi MGTAB ({G_layout.number_of_nodes()} Simpul, Tanpa Self-Loop)",
    fontsize=12.5, fontweight="bold", color="#111827", pad=10
)
ax.axis("off")

out_path = os.path.join(OUT_DIR, "4_sample_multirelational_graph.png")
plt.tight_layout()
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_path)
