# Survey measurements: colab_text_fiqa

Benchmark machine: cpu_model=Intel(R) Xeon(R) CPU @ 2.00GHz, cpu_count=2, faiss=1.16.0

Dataset: synthetic; backbones: 6; seeds: [0, 1]; HNSW M=[16], efConstruction=200; IVF nlist=[256].

## Geometry cards (native space of each backbone)

| model | native_dim | qlid_median | rc_q10 | hub_skew | aniso_meancos | qshift_nn | rr10_pca256 | rr10_sq8 | rr10_bin1 | hnsw_ndis |
|---|---|---|---|---|---|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | 384 | 25 | 1.36 | 1.83 | 0.0816 | 1.01 | 0.868 | 0.993 | 0.542 | 439 |
| BAAI/bge-small-en-v1.5 | 384 | 34.7 | 1.3 | 2.77 | 0.593 | 1.19 | 0.697 | 0.988 | 0.47 | 633 |
| intfloat/e5-small-v2 | 384 | 42.3 | 1.24 | 4.82 | 0.796 | 1.11 | 0.571 | 0.985 | 0.36 | 1.26e+03 |
| thenlper/gte-small | 384 | 27 | 1.35 | 27.9 | 0.762 | 1.01 | 0.773 | 0.987 | 0.515 | 683 |
| BAAI/bge-base-en-v1.5 | 768 | 39 | 1.26 | 3.09 | 0.549 | 1.24 | 0.69 | 0.993 | 0.525 | 620 |
| sentence-transformers/all-mpnet-base-v2 | 768 | 22 | 1.36 | 1.69 | 0.0658 | 1.04 | 0.89 | 0.996 | 0.686 | 403 |

Full card: results/survey_geometry_cards.csv; LaTeX: results/survey_geometry_cards.tex

## P1: query difficulty and search work at 256 dimensions

| space | model | qlid_median | lid_median | rc_q10 | hnsw_ndis | hnsw_ndis_std | ivf_ndis |
|---|---|---|---|---|---|---|---|
| pca256 | BAAI/bge-base-en-v1.5 | 31.5 | 26.3 | 1.31 | 704 | 6.2 | 3.91e+03 |
| pca256 | BAAI/bge-small-en-v1.5 | 30.5 | 26.2 | 1.33 | 705 | 2.98 | 3.86e+03 |
| pca256 | intfloat/e5-small-v2 | 37.3 | 31.6 | 1.27 | 1.4e+03 | 3.54 | 7.43e+03 |
| pca256 | sentence-transformers/all-MiniLM-L6-v2 | 23.7 | 24.1 | 1.37 | 444 | 4.15 | 3.98e+03 |
| pca256 | sentence-transformers/all-mpnet-base-v2 | 20.2 | 19.9 | 1.4 | 405 | 0.459 | 2.13e+03 |
| pca256 | thenlper/gte-small | 24.4 | 25.6 | 1.38 | 444 | 4.23 | 3.92e+03 |
| native | BAAI/bge-base-en-v1.5 | 39 | 31.1 | 1.26 | 620 | 4.17 | 3.97e+03 |
| native | BAAI/bge-small-en-v1.5 | 34.7 | 29 | 1.3 | 633 | 4.77 | 4.14e+03 |
| native | intfloat/e5-small-v2 | 42.3 | 36 | 1.24 | 1.26e+03 | 4.78 | 1.5e+04 |
| native | sentence-transformers/all-MiniLM-L6-v2 | 25 | 25.1 | 1.36 | 439 | 5.4 | 4.08e+03 |
| native | sentence-transformers/all-mpnet-base-v2 | 22 | 21.2 | 1.36 | 403 | 1.3 | 2.13e+03 |
| native | thenlper/gte-small | 27 | 28.5 | 1.35 | 683 | 0.611 | 4.2e+03 |


Spearman correlation across backbones, two-sided permutation p-value. With 6 backbones only |rho| >= 0.89 reaches p < 0.05; treat the result as an illustration, not a test of generality.

| space | predictor | cost | n_backbones | spearman | p_perm |
|---|---|---|---|---|---|
| pca256 | qlid_median | hnsw_ndis | 6 | 0.943 | 0.0167 |
| pca256 | qlid_median | ivf_ndis | 6 | 0.486 | 0.356 |
| pca256 | lid_median | hnsw_ndis | 6 | 0.943 | 0.0167 |
| pca256 | lid_median | ivf_ndis | 6 | 0.486 | 0.356 |
| pca256 | inv_rc_q10 | hnsw_ndis | 6 | 0.886 | 0.0333 |
| pca256 | inv_rc_q10 | ivf_ndis | 6 | 0.543 | 0.297 |
| native | qlid_median | hnsw_ndis | 6 | 0.771 | 0.103 |
| native | qlid_median | ivf_ndis | 6 | 0.6 | 0.242 |
| native | lid_median | hnsw_ndis | 6 | 0.771 | 0.103 |
| native | lid_median | ivf_ndis | 6 | 0.6 | 0.242 |
| native | inv_rc_q10 | hnsw_ndis | 6 | 0.771 | 0.103 |
| native | inv_rc_q10 | ivf_ndis | 6 | 0.6 | 0.242 |


## P3: search work at a fixed end-to-end recall as the dimension falls (HNSW)

| model | target | space | dim | ceiling_recall10 | ndis | work |
|---|---|---|---|---|---|---|
| BAAI/bge-base-en-v1.5 | 0.8 | pca64 | 64 | 0.37 |  |  |
| BAAI/bge-base-en-v1.5 | 0.8 | pca128 | 128 | 0.548 |  |  |
| BAAI/bge-base-en-v1.5 | 0.8 | pca256 | 256 | 0.69 |  |  |
| BAAI/bge-base-en-v1.5 | 0.8 | native | 768 | 1 | 403 | 3.09e+05 |
| BAAI/bge-small-en-v1.5 | 0.8 | pca64 | 64 | 0.408 |  |  |
| BAAI/bge-small-en-v1.5 | 0.8 | pca128 | 128 | 0.578 |  |  |
| BAAI/bge-small-en-v1.5 | 0.8 | pca256 | 256 | 0.697 |  |  |
| BAAI/bge-small-en-v1.5 | 0.8 | native | 384 | 1 | 407 | 1.56e+05 |
| intfloat/e5-small-v2 | 0.8 | pca64 | 64 | 0.226 |  |  |
| intfloat/e5-small-v2 | 0.8 | pca128 | 128 | 0.407 |  |  |
| intfloat/e5-small-v2 | 0.8 | pca256 | 256 | 0.571 |  |  |
| intfloat/e5-small-v2 | 0.8 | native | 384 | 1 | 748 | 2.87e+05 |
| sentence-transformers/all-MiniLM-L6-v2 | 0.8 | pca64 | 64 | 0.545 |  |  |
| sentence-transformers/all-MiniLM-L6-v2 | 0.8 | pca128 | 128 | 0.742 |  |  |
| sentence-transformers/all-MiniLM-L6-v2 | 0.8 | pca256 | 256 | 0.868 | 444 | 1.14e+05 |
| sentence-transformers/all-MiniLM-L6-v2 | 0.8 | native | 384 | 1 | 339 | 1.3e+05 |
| sentence-transformers/all-mpnet-base-v2 | 0.8 | pca64 | 64 | 0.602 |  |  |
| sentence-transformers/all-mpnet-base-v2 | 0.8 | pca128 | 128 | 0.775 |  |  |
| sentence-transformers/all-mpnet-base-v2 | 0.8 | pca256 | 256 | 0.89 | 315 | 8.07e+04 |
| sentence-transformers/all-mpnet-base-v2 | 0.8 | native | 768 | 1 | 314 | 2.41e+05 |
| thenlper/gte-small | 0.8 | pca64 | 64 | 0.462 |  |  |
| thenlper/gte-small | 0.8 | pca128 | 128 | 0.628 |  |  |
| thenlper/gte-small | 0.8 | pca256 | 256 | 0.773 |  |  |
| thenlper/gte-small | 0.8 | native | 384 | 1 | 337 | 1.29e+05 |
| BAAI/bge-base-en-v1.5 | 0.9 | pca64 | 64 | 0.37 |  |  |
| BAAI/bge-base-en-v1.5 | 0.9 | pca128 | 128 | 0.548 |  |  |
| BAAI/bge-base-en-v1.5 | 0.9 | pca256 | 256 | 0.69 |  |  |
| BAAI/bge-base-en-v1.5 | 0.9 | native | 768 | 1 | 620 | 4.77e+05 |
| BAAI/bge-small-en-v1.5 | 0.9 | pca64 | 64 | 0.408 |  |  |
| BAAI/bge-small-en-v1.5 | 0.9 | pca128 | 128 | 0.578 |  |  |
| BAAI/bge-small-en-v1.5 | 0.9 | pca256 | 256 | 0.697 |  |  |
| BAAI/bge-small-en-v1.5 | 0.9 | native | 384 | 1 | 633 | 2.43e+05 |
| intfloat/e5-small-v2 | 0.9 | pca64 | 64 | 0.226 |  |  |
| intfloat/e5-small-v2 | 0.9 | pca128 | 128 | 0.407 |  |  |
| intfloat/e5-small-v2 | 0.9 | pca256 | 256 | 0.571 |  |  |
| intfloat/e5-small-v2 | 0.9 | native | 384 | 1 | 1.26e+03 | 4.84e+05 |
| sentence-transformers/all-MiniLM-L6-v2 | 0.9 | pca64 | 64 | 0.545 |  |  |
| sentence-transformers/all-MiniLM-L6-v2 | 0.9 | pca128 | 128 | 0.742 |  |  |
| sentence-transformers/all-MiniLM-L6-v2 | 0.9 | pca256 | 256 | 0.868 |  |  |
| sentence-transformers/all-MiniLM-L6-v2 | 0.9 | native | 384 | 1 | 439 | 1.68e+05 |
| sentence-transformers/all-mpnet-base-v2 | 0.9 | pca64 | 64 | 0.602 |  |  |
| sentence-transformers/all-mpnet-base-v2 | 0.9 | pca128 | 128 | 0.775 |  |  |
| sentence-transformers/all-mpnet-base-v2 | 0.9 | pca256 | 256 | 0.89 |  |  |
| sentence-transformers/all-mpnet-base-v2 | 0.9 | native | 768 | 1 | 403 | 3.09e+05 |
| thenlper/gte-small | 0.9 | pca64 | 64 | 0.462 |  |  |
| thenlper/gte-small | 0.9 | pca128 | 128 | 0.628 |  |  |
| thenlper/gte-small | 0.9 | pca256 | 256 | 0.773 |  |  |
| thenlper/gte-small | 0.9 | native | 384 | 1 | 683 | 2.62e+05 |


Where work is lowest. rises_below: a smaller dimension still reaches the target but needs more work (the interior optimum of P3); ceiling_below: a smaller dimension cannot reach the target because exact search there already loses too many neighbours.

| model | index | target | dims_tested | argmin_dim | smallest_feasible_dim | rises_below | ceiling_below | work_native_over_min |
|---|---|---|---|---|---|---|---|---|
| BAAI/bge-base-en-v1.5 | hnsw | 0.8 | 64,128,256,768 | 768 | 768 | False | True | 1 |
| BAAI/bge-base-en-v1.5 | hnsw | 0.9 | 64,128,256,768 | 768 | 768 | False | True | 1 |
| BAAI/bge-small-en-v1.5 | hnsw | 0.8 | 64,128,256,384 | 384 | 384 | False | True | 1 |
| BAAI/bge-small-en-v1.5 | hnsw | 0.9 | 64,128,256,384 | 384 | 384 | False | True | 1 |
| intfloat/e5-small-v2 | hnsw | 0.8 | 64,128,256,384 | 384 | 384 | False | True | 1 |
| intfloat/e5-small-v2 | hnsw | 0.9 | 64,128,256,384 | 384 | 384 | False | True | 1 |
| sentence-transformers/all-MiniLM-L6-v2 | hnsw | 0.8 | 64,128,256,384 | 256 | 256 | False | True | 1.15 |
| sentence-transformers/all-MiniLM-L6-v2 | hnsw | 0.9 | 64,128,256,384 | 384 | 384 | False | True | 1 |
| sentence-transformers/all-mpnet-base-v2 | hnsw | 0.8 | 64,128,256,768 | 256 | 256 | False | True | 2.99 |
| sentence-transformers/all-mpnet-base-v2 | hnsw | 0.9 | 64,128,256,768 | 768 | 768 | False | True | 1 |
| thenlper/gte-small | hnsw | 0.8 | 64,128,256,384 | 384 | 384 | False | True | 1 |
| thenlper/gte-small | hnsw | 0.9 | 64,128,256,384 | 384 | 384 | False | True | 1 |


## P4 and P5: heads at the same dimension, relative to the plain ranking head

| space_id | model | reduction | hub_skew | lid_median | qlid_median | rc_q10 | aniso_meancos | reduction_recall@10 | hnsw_ndis | hnsw_e2e_ndis |
|---|---|---|---|---|---|---|---|---|---|---|
| BAAI-bge-base-en-v1.5__head_hub256 | BAAI/bge-base-en-v1.5 | head_hub | 0.595 | 34.8 | 40.8 | 1.22 | 0.000368 | 0.449 | 1.52e+03 |  |
| BAAI-bge-base-en-v1.5__head_koleo256 | BAAI/bge-base-en-v1.5 | head_koleo | 1.03 | 34.5 | 41.3 | 1.22 | 0.000475 | 0.437 | 1.53e+03 |  |
| BAAI-bge-base-en-v1.5__head_rank256 | BAAI/bge-base-en-v1.5 | head_rank | 1.07 | 33.5 | 40.5 | 1.23 | 0.000559 | 0.428 | 1.5e+03 |  |
| BAAI-bge-base-en-v1.5__pca256 | BAAI/bge-base-en-v1.5 | pca | 1.73 | 26.3 | 31.5 | 1.31 | 0.00029 | 0.69 | 704 |  |
| BAAI-bge-small-en-v1.5__head_hub256 | BAAI/bge-small-en-v1.5 | head_hub | 0.822 | 33.6 | 37.4 | 1.23 | -0.000172 | 0.493 | 1.51e+03 |  |
| BAAI-bge-small-en-v1.5__head_koleo256 | BAAI/bge-small-en-v1.5 | head_koleo | 1.19 | 33.3 | 37.5 | 1.23 | -0.000144 | 0.495 | 1.5e+03 |  |
| BAAI-bge-small-en-v1.5__head_rank256 | BAAI/bge-small-en-v1.5 | head_rank | 1.24 | 32.5 | 36.9 | 1.24 | -0.000115 | 0.487 | 1.46e+03 |  |
| BAAI-bge-small-en-v1.5__pca256 | BAAI/bge-small-en-v1.5 | pca | 1.73 | 26.2 | 30.5 | 1.33 | -0.000404 | 0.697 | 705 |  |
| intfloat-e5-small-v2__head_hub256 | intfloat/e5-small-v2 | head_hub | 0.843 | 39.9 | 44.7 | 1.19 | -0.000451 | 0.454 | 1.64e+03 |  |
| intfloat-e5-small-v2__head_koleo256 | intfloat/e5-small-v2 | head_koleo | 1.14 | 38.9 | 43.7 | 1.19 | -0.000434 | 0.48 | 1.63e+03 |  |
| intfloat-e5-small-v2__head_rank256 | intfloat/e5-small-v2 | head_rank | 1.15 | 38.3 | 43.1 | 1.19 | -0.000433 | 0.484 | 1.62e+03 |  |
| intfloat-e5-small-v2__pca256 | intfloat/e5-small-v2 | pca | 2.46 | 31.6 | 37.3 | 1.27 | -0.000411 | 0.571 | 1.4e+03 |  |
| sentence-transformers-all-MiniLM-L6-v2__head_hub256 | sentence-transformers/all-MiniLM-L6-v2 | head_hub | 0.962 | 22.2 | 22.6 | 1.46 | -0.00073 | 0.747 | 426 |  |
| sentence-transformers-all-MiniLM-L6-v2__head_koleo256 | sentence-transformers/all-MiniLM-L6-v2 | head_koleo | 1.46 | 23 | 23.3 | 1.41 | -0.000561 | 0.841 | 431 |  |
| sentence-transformers-all-MiniLM-L6-v2__head_rank256 | sentence-transformers/all-MiniLM-L6-v2 | head_rank | 1.46 | 21.6 | 21.9 | 1.47 | -0.000684 | 0.784 | 413 |  |
| sentence-transformers-all-MiniLM-L6-v2__pca256 | sentence-transformers/all-MiniLM-L6-v2 | pca | 1.74 | 24.1 | 23.7 | 1.37 | -0.000482 | 0.868 | 444 |  |
| sentence-transformers-all-mpnet-base-v2__head_hub256 | sentence-transformers/all-mpnet-base-v2 | head_hub | 0.787 | 16.8 | 17.3 | 1.64 | 0.00114 | 0.693 | 282 |  |
| sentence-transformers-all-mpnet-base-v2__head_koleo256 | sentence-transformers/all-mpnet-base-v2 | head_koleo | 1.26 | 18.8 | 19.5 | 1.48 | 0.000905 | 0.826 | 388 |  |
| sentence-transformers-all-mpnet-base-v2__head_rank256 | sentence-transformers/all-mpnet-base-v2 | head_rank | 1.26 | 17.2 | 17.3 | 1.58 | 0.000975 | 0.763 | 286 |  |
| sentence-transformers-all-mpnet-base-v2__pca256 | sentence-transformers/all-mpnet-base-v2 | pca | 1.52 | 19.9 | 20.2 | 1.4 | 0.000766 | 0.89 | 405 |  |
| thenlper-gte-small__head_hub256 | thenlper/gte-small | head_hub | 0.635 | 35.2 | 32.2 | 1.22 | 0.00048 | 0.573 | 897 |  |
| thenlper-gte-small__head_koleo256 | thenlper/gte-small | head_koleo | 1.14 | 34.3 | 31.3 | 1.22 | 0.000587 | 0.601 | 881 |  |
| thenlper-gte-small__head_rank256 | thenlper/gte-small | head_rank | 1.15 | 33.9 | 31.2 | 1.23 | 0.000629 | 0.611 | 877 |  |
| thenlper-gte-small__pca256 | thenlper/gte-small | pca | 1.82 | 25.6 | 24.4 | 1.38 | 0.0016 | 0.773 | 444 |  |


Changes relative to head_rank (n_increase / n_decrease = number of backbones). P4 expects head_hub to lower hub_skew and, if hubs help navigation, to raise hnsw_ndis; P5 expects head_koleo to change qlid_median or rc_q10 and, through them, hnsw_ndis. The pca rows compare PCA with head_rank.

| reduction | metric | n_backbones | mean_change | n_increase | n_decrease |
|---|---|---|---|---|---|
| head_hub | hub_skew | 6 | -0.448 | 0 | 6 |
| head_hub | qlid_median | 6 | 0.689 | 5 | 1 |
| head_hub | rc_q10 | 6 | 0.00408 | 1 | 5 |
| head_hub | reduction_recall@10 | 6 | -0.0247 | 2 | 4 |
| head_hub | hnsw_ndis | 6 | 20.4 | 5 | 1 |
| head_koleo | hub_skew | 6 | -0.0195 | 0 | 6 |
| head_koleo | qlid_median | 6 | 0.925 | 6 | 0 |
| head_koleo | rc_q10 | 6 | -0.0316 | 0 | 6 |
| head_koleo | reduction_recall@10 | 6 | 0.0206 | 4 | 2 |
| head_koleo | hnsw_ndis | 6 | 34.9 | 6 | 0 |
| pca | hub_skew | 6 | 0.612 | 6 | 0 |
| pca | qlid_median | 6 | -3.88 | 2 | 4 |
| pca | rc_q10 | 6 | 0.0209 | 4 | 2 |
| pca | reduction_recall@10 | 6 | 0.155 | 6 | 0 |
| pca | hnsw_ndis | 6 | -341 | 2 | 4 |
