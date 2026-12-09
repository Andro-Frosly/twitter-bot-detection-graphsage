# Deteksi Akun Bot pada Media Sosial Twitter Menggunakan GraphSAGE dengan Pengayaan Fitur Struktural Berbasis Arah dan Bobot Relasi

Repositori ini berisi implementasi notebook **Laporan Kemajuan** proyek **Graf Sains Data** (S1 Sains Data, FMIPA, Universitas Negeri Surabaya — Kelas 2023 D).

## Tim

| Peran | Nama | NIM |
|---|---|---|
| Ketua | Ivanagita Mayang P. | 23031554009 |
| Anggota 1 | Ibrahim Frosly Alesandro ([Andro-Frosly](https://github.com/Andro-Frosly)) | 23031554021 |
| Anggota 2 | M. Faiz Munif Billah | 23031554028 |
| Anggota 3 | Gesang Nur Zamroji | 23031554145 |

## Struktur Repositori

```text
.
├── assets/
│   └── overview-GNN.png                      # Referensi GNN Design Space
├── outputs/                                  # Visualisasi ENA, graf, arsitektur, & grafik latih/validasi
│   ├── 1_distribusi_kelas_dan_relasi.png
│   ├── 2_degree_distribution.png
│   ├── 3_subgraph_semua_relasi_berarah_vs_pmi.png
│   ├── 4_sample_multirelational_graph.png
│   ├── 5_berarah_vs_tak_berarah.png
│   ├── arsitektur-GNN.jpeg
│   ├── gambar1_ontologi_mgtab.png
│   ├── kemajuan_ena_graf.png
│   └── kemajuan_latih_validasi_evaluasi.png
├── MGTAB_GraphSAGE_Kemajuan.ipynb            # Notebook utama: ENA, prapemrosesan, fitur struktural, & GraphSAGE
├── .gitignore
├── LICENSE                                   # Lisensi MIT untuk kode proyek
├── README.md
└── requirements.txt
```

## Sumber & Lisensi Dataset

Proyek ini menggunakan dataset **MGTAB (Multi-Relational Graph-Based Twitter Account Detection Benchmark)** yang **bukan** merupakan karya asli penulis repositori ini. Dataset **tidak disertakan** di dalam repositori GitHub ini untuk menghormati ketentuan distribusi penulis dataset, kebijakan platform X (Twitter), dan lisensi **CC BY-NC-ND 4.0**.

- **Sumber Resmi:** [https://github.com/GraphDetec/MGTAB](https://github.com/GraphDetec/MGTAB)
- **Publikasi:** Shi et al. (2025). *MGTAB: A Multi-Relational Graph-Based Twitter Account Detection Benchmark*. Neurocomputing. DOI: [10.1016/j.neucom.2025.130490](https://doi.org/10.1016/j.neucom.2025.130490)
- **Lisensi Dataset:** **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)**
- **Lisensi Kode Proyek:** Seluruh kode di dalam notebook dilisensikan di bawah **MIT License** — lihat [`LICENSE`](LICENSE).

## Instalasi & Penggunaan

1. **Instalasi dependensi:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Unduh dan siapkan dataset MGTAB:**

   Unduh file tensor dataset MGTAB (`features.pt`, `edge_index.pt`, `edge_type.pt`, `edge_weight.pt`, `labels_bot.pt`, `labels_stance.pt`) dari repositori resmi [GraphDetec/MGTAB](https://github.com/GraphDetec/MGTAB), lalu letakkan di folder lokal `dataset/MGTAB/`:

   ```text
   dataset/MGTAB/
   ├── edge_index.pt
   ├── edge_type.pt
   ├── edge_weight.pt
   ├── features.pt
   ├── labels_bot.pt
   └── labels_stance.pt
   ```

3. **Menjalankan seluruh eksperimen & visualisasi:**

   Buka dan jalankan seluruh sel pada [`MGTAB_GraphSAGE_Kemajuan.ipynb`](MGTAB_GraphSAGE_Kemajuan.ipynb). Seluruh hasil visualisasi akan tersimpan otomatis ke folder `outputs/`.
