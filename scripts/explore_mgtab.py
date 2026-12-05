import os
import torch
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

# ==========================================
# 1. LOAD DATASET MGTAB (.pt files)
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "MGTAB")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

features = torch.load(os.path.join(DATA_DIR, "features.pt"), map_location="cpu", weights_only=False)
edge_index = torch.load(os.path.join(DATA_DIR, "edge_index.pt"), map_location="cpu", weights_only=False)
edge_type = torch.load(os.path.join(DATA_DIR, "edge_type.pt"), map_location="cpu", weights_only=False)
edge_weight = torch.load(os.path.join(DATA_DIR, "edge_weight.pt"), map_location="cpu", weights_only=False)
labels_bot = torch.load(os.path.join(DATA_DIR, "labels_bot.pt"), map_location="cpu", weights_only=False)
labels_stance = torch.load(os.path.join(DATA_DIR, "labels_stance.pt"), map_location="cpu", weights_only=False)

RELATION_NAMES = {
    0: "Followers",
    1: "Following",
    2: "Mention",
    3: "Reply",
    4: "Quoted",
    5: "URL",
    6: "Hashtag",
}

# ==========================================
# 2. LIHAT DATA LANGSUNG (PANDAS DATAFRAME)
# ==========================================
print("=" * 60)
print("A. CONTOH DATA NODE (5 AKUN PERTAMA)")
print("=" * 60)
# Ambil 10 fitur profil pertama agar muat di layar + label
df_nodes = pd.DataFrame(
    features[:, :10].numpy(),
    columns=[f"prof_{i}" for i in range(10)],
)
df_nodes.insert(0, "node_id", range(len(df_nodes)))
df_nodes["label_bot"] = labels_bot.numpy()
df_nodes["label_name"] = df_nodes["label_bot"].map({0: "Human", 1: "Bot"})
df_nodes["label_stance"] = labels_stance.numpy()
print(df_nodes.head(5).to_string(index=False))

print("\n" + "=" * 60)
print("B. CONTOH DATA EDGE / RELASI (10 BARIS PERTAMA)")
print("=" * 60)
df_edges_sample = pd.DataFrame({
    "source": edge_index[0, :10].numpy(),
    "target": edge_index[1, :10].numpy(),
    "edge_type": edge_type[:10].numpy(),
    "relation": [RELATION_NAMES[int(t)] for t in edge_type[:10]],
    "weight": edge_weight[:10].numpy(),
})
print(df_edges_sample.to_string(index=False))

# ==========================================
# 3. STATISTIK PENTING UNTUK GNN (HOMOPHILY & DEGREE)
# ==========================================
print("\n" + "=" * 60)
print("C. STATISTIK RELASI & HOMOPHILY RATIO (PENTING UNTUK GNN)")
print("=" * 60)
# Homophily = proporsi edge (non-self-loop) yang menghubungkan node dengan label sama
src = edge_index[0]
dst = edge_index[1]
non_loop = src != dst

stats_rows = []
for et_id, name in RELATION_NAMES.items():
    mask = (edge_type == et_id) & non_loop
    s_et = src[mask]
    d_et = dst[mask]
    w_et = edge_weight[mask]
    same_label = (labels_bot[s_et] == labels_bot[d_et]).float().mean().item()
    deg = torch.bincount(torch.cat([s_et, d_et]), minlength=features.shape[0])
    isolated = (deg == 0).sum().item()
    stats_rows.append({
        "type": et_id,
        "relation": name,
        "edges_no_loop": int(mask.sum().item()),
        "homophily_bot": round(same_label, 4),
        "mean_deg": round(deg.float().mean().item(), 2),
        "max_deg": int(deg.max().item()),
        "isolated_nodes": isolated,
        "w_min": round(float(w_et.min().item()), 4),
        "w_mean": round(float(w_et.mean().item()), 4),
        "w_max": round(float(w_et.max().item()), 4),
    })

df_stats = pd.DataFrame(stats_rows)
print(df_stats.to_string(index=False))

print("\n" + "=" * 60)
print("D. CONTOH EDGE BERBOBOT PMI (URL & HASHTAG)")
print("=" * 60)
for et_id in [5, 6]:
    idx_sample = torch.where((edge_type == et_id) & non_loop)[0][:5]
    df_w = pd.DataFrame({
        "source": src[idx_sample].numpy(),
        "target": dst[idx_sample].numpy(),
        "relation": RELATION_NAMES[et_id],
        "weight": edge_weight[idx_sample].numpy().round(4),
    })
    print(df_w.to_string(index=False))
    print()

# ==========================================
# 4. VISUALISASI 1: DISTRIBUSI KELAS, RELASI & HOMOPHILY
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Panel 1: Distribusi Label Bot vs Human
bot_counts = [(labels_bot == 0).sum().item(), (labels_bot == 1).sum().item()]
bars1 = axes[0].bar(["Human (0)", "Bot (1)"], bot_counts, color=["#2ecc71", "#e74c3c"], edgecolor="black")
axes[0].set_title("Distribusi Kelas (Bot vs Human)", fontweight="bold")
axes[0].set_ylabel("Jumlah Akun")
for b, cnt in zip(bars1, bot_counts):
    axes[0].text(b.get_x() + b.get_width() / 2, cnt + 150, f"{cnt:,}\n({cnt/10199*100:.1f}%)", ha="center", fontsize=9)
axes[0].set_ylim(0, 8800)

# Panel 2: Jumlah Edge per Relasi
bars2 = axes[1].barh(df_stats["relation"], df_stats["edges_no_loop"], color="#3498db", edgecolor="black")
axes[1].set_title("Jumlah Edge (Tanpa Self-Loop)", fontweight="bold")
axes[1].set_xlabel("Jumlah Edge")
axes[1].invert_yaxis()
for b, cnt in zip(bars2, df_stats["edges_no_loop"]):
    axes[1].text(cnt + 5000, b.get_y() + b.get_height() / 2, f"{cnt:,}", va="center", fontsize=8)
axes[1].set_xlim(0, 490000)

# Panel 3: Homophily Ratio per Relasi
colors_h = ["#f39c12" if r in ["Following", "Hashtag"] else "#95a5a6" for r in df_stats["relation"]]
bars3 = axes[2].barh(df_stats["relation"], df_stats["homophily_bot"], color=colors_h, edgecolor="black")
axes[2].axvline(0.5, color="red", linestyle="--", linewidth=1, label="Random (0.5)")
axes[2].set_title("Edge Homophily Ratio (Label Bot)", fontweight="bold")
axes[2].set_xlabel("Proporsi Edge Sesama Kelas")
axes[2].set_xlim(0, 1.05)
axes[2].invert_yaxis()
for b, val in zip(bars3, df_stats["homophily_bot"]):
    axes[2].text(val + 0.02, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)

plt.tight_layout()
p1 = os.path.join(OUT_DIR, "1_distribusi_kelas_dan_relasi.png")
plt.savefig(p1, dpi=180)
plt.close()

# ==========================================
# 5. VISUALISASI 2: DEGREE DISTRIBUTION (LOG-LOG)
# ==========================================
fig, ax = plt.subplots(figsize=(7.5, 5))
for et_id, color, label in [(1, "#2980b9", "Following (type=1)"), (6, "#e67e22", "Hashtag (type=6)")]:
    mask = (edge_type == et_id) & non_loop
    deg = torch.bincount(torch.cat([src[mask], dst[mask]]), minlength=features.shape[0])
    deg_nz = deg[deg > 0].numpy()
    vals, cnts = pd.Series(deg_nz).value_counts().sort_index().index, pd.Series(deg_nz).value_counts().sort_index().values
    ax.scatter(vals, cnts, alpha=0.65, s=18, color=color, label=label)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_title("Distribusi Derajat Node: Following vs Hashtag (Log-Log)", fontweight="bold")
ax.set_xlabel("Derajat Node (k)")
ax.set_ylabel("Jumlah Node dengan Derajat k")
ax.legend()
ax.grid(True, which="both", linestyle=":", alpha=0.5)
plt.tight_layout()
p2 = os.path.join(OUT_DIR, "2_degree_distribution.png")
plt.savefig(p2, dpi=180)
plt.close()

# ==========================================
# 6. VISUALISASI 3: SUBGRAF INTERAKSI (FOLLOWING + HASHTAG)
# ==========================================
# Ambil subgraph kecil di sekitar 1 node Bot yang punya tetangga Following & Hashtag
mask_fh = ((edge_type == 1) | (edge_type == 6)) & non_loop
src_fh = src[mask_fh]
dst_fh = dst[mask_fh]
et_fh = edge_type[mask_fh]

# Pilih 1 node Bot dengan derajat gabungan sedang (sekitar 15-25) agar visualisasi rapi
deg_fh = torch.bincount(src_fh, minlength=features.shape[0])
bot_candidates = torch.where((labels_bot == 1) & (deg_fh >= 12) & (deg_fh <= 22))[0]
target_node = int(bot_candidates[0].item())

# Ambil 1-hop tetangga dari target_node + beberapa 2-hop tetangga (maks 45 node agar terbaca jelas)
hop1_mask = (src_fh == target_node) | (dst_fh == target_node)
hop1_nodes = torch.unique(torch.cat([src_fh[hop1_mask], dst_fh[hop1_mask]]))

# Tambah sedikit 2-hop hingga maksimal 45 node
sub_nodes_set = set(hop1_nodes.tolist())
for n in hop1_nodes.tolist():
    if len(sub_nodes_set) >= 45:
        break
    m2 = (src_fh == n) | (dst_fh == n)
    neigh2 = torch.unique(torch.cat([src_fh[m2], dst_fh[m2]])).tolist()
    for n2 in neigh2[:4]:
        sub_nodes_set.add(n2)
        if len(sub_nodes_set) >= 45:
            break

sub_nodes = sorted(sub_nodes_set)
sub_set = set(sub_nodes)

G = nx.MultiGraph()
for n in sub_nodes:
    G.add_node(n, label=int(labels_bot[n].item()))

for s, d, t in zip(src_fh.tolist(), dst_fh.tolist(), et_fh.tolist()):
    if s in sub_set and d in sub_set:
        G.add_edge(s, d, rel=t)

fig, ax = plt.subplots(figsize=(10, 7.5))
pos = nx.spring_layout(G, seed=42, k=0.65)

# Warna node: Kuning = Target Bot, Merah = Bot lain, Hijau = Human
node_colors = []
node_sizes = []
for n in G.nodes():
    if n == target_node:
        node_colors.append("#f1c40f")
        node_sizes.append(480)
    elif G.nodes[n]["label"] == 1:
        node_colors.append("#e74c3c")
        node_sizes.append(240)
    else:
        node_colors.append("#2ecc71")
        node_sizes.append(240)

# Pisahkan edge Following (type=1) dan Hashtag (type=6)
edges_follow = [(u, v) for u, v, d in G.edges(data=True) if d["rel"] == 1]
edges_hash = [(u, v) for u, v, d in G.edges(data=True) if d["rel"] == 6]

nx.draw_networkx_edges(G, pos, edgelist=edges_follow, edge_color="#2980b9", alpha=0.55, width=1.3, ax=ax)
nx.draw_networkx_edges(G, pos, edgelist=edges_hash, edge_color="#e67e22", style="dashed", alpha=0.75, width=1.6, ax=ax)
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, edgecolors="black", linewidths=0.9, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=7, font_color="black", ax=ax)

legend_handles = [
    mlines.Line2D([], [], color="#f1c40f", marker="o", linestyle="None", markersize=11, markeredgecolor="black", label=f"Node Target (Bot #{target_node})"),
    mlines.Line2D([], [], color="#e74c3c", marker="o", linestyle="None", markersize=9, markeredgecolor="black", label="Akun Bot (1)"),
    mlines.Line2D([], [], color="#2ecc71", marker="o", linestyle="None", markersize=9, markeredgecolor="black", label="Akun Human (0)"),
    mlines.Line2D([], [], color="#2980b9", linewidth=2, label=f"Relasi Following ({len(edges_follow)} edge)"),
    mlines.Line2D([], [], color="#e67e22", linewidth=2, linestyle="--", label=f"Relasi Hashtag ({len(edges_hash)} edge)"),
]
ax.legend(handles=legend_handles, loc="upper left", frameon=True, fontsize=9)
ax.set_title(
    f"Visualisasi Subgraf MGTAB ({G.number_of_nodes()} Akun): Relasi Following & Kesamaan Hashtag",
    fontweight="bold",
    fontsize=12,
)
ax.axis("off")
plt.tight_layout()
p3 = os.path.join(OUT_DIR, "3_subgraph_following_vs_hashtag.png")
plt.savefig(p3, dpi=200)
plt.close()

print("\nVisualisasi berhasil disimpan ke:")
print(" -", p1)
print(" -", p2)
print(" -", p3)


