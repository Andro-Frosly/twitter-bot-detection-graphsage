# Deteksi Akun Bot pada Media Sosial Twitter Menggunakan GraphSAGE dengan Pengayaan Fitur Struktural Berbasis Arah dan Bobot Relasi

Repositori ini berisi kode eksplorasi data, visualisasi graf multi-relasi, serta diagram arsitektur untuk proyek **Graf Sains Data** (S1 Sains Data, FMIPA, Universitas Negeri Surabaya — Kelas 2023 D).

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
├── assets/                     # Aset gambar pendukung proposal
│   └── overview-GNN.png
├── outputs/                    # Hasil visualisasi & diagram yang dihasilkan skrip
├── scripts/                    # Skrip eksplorasi dan visualisasi Python
│   ├── explore_mgtab.py
│   ├── generate_proposal_diagrams.py
│   ├── visualize_directed_vs_undirected.py
│   └── visualize_sample_graph.py
├── .gitignore
├── LICENSE                     # Lisensi MIT (berlaku untuk kode di scripts/)
├── README.md
└── requirements.txt
```

## Sumber & Lisensi Dataset

Proyek ini menggunakan dataset **MGTAB (Multi-Relational Graph-Based Twitter Account Detection Benchmark)** yang **bukan** merupakan karya asli penulis repositori ini. Dataset **tidak disertakan** di dalam repositori GitHub ini untuk menghormati ketentuan distribusi penulis dataset, kebijakan platform X (Twitter), dan lisensi **CC BY-NC-ND 4.0**.

- **Sumber Resmi:** [https://github.com/GraphDetec/MGTAB](https://github.com/GraphDetec/MGTAB)
- **Publikasi:** Shi et al. (2025). *MGTAB: A Multi-Relational Graph-Based Twitter Account Detection Benchmark*. Neurocomputing. DOI: [10.1016/j.neucom.2025.130490](https://doi.org/10.1016/j.neucom.2025.130490)
- **Lisensi Dataset:** **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)**
- **Lisensi Kode Proyek:** Seluruh skrip Python di folder [`scripts/`](scripts/) dilisensikan di bawah **MIT License** — lihat [`LICENSE`](LICENSE).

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

3. **Menjalankan eksplorasi dataset & statistik homofili:**

   ```bash
   python scripts/explore_mgtab.py
   ```

4. **Menghasilkan visualisasi graf & diagram proposal:**

   ```bash
   python scripts/visualize_sample_graph.py
   python scripts/visualize_directed_vs_undirected.py
   python scripts/generate_proposal_diagrams.py
   ```

Seluruh hasil visualisasi akan disimpan ke folder `outputs/`.
