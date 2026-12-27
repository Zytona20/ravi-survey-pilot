# Extension experiments (answers to the reviewers)

Seven experiments that extend the pilot study of Section 11. They reuse the pipeline in `ravi/` and the Food-101 embeddings of the first run.

| Experiment | Files | Answers |
|---|---|---|
| A. Dose-response of the KoLeo and hubness heads (5 weights each) | `configs/colab_dose.yaml`, `paper/analyse_dose.py` | "single weight", "no dose-response" (P4, P5) |
| B1. Text retrieval on FiQA with six public text embedding models | `configs/colab_text_fiqa.yaml`, `paper/extract_text.py`, `paper/text_extra.py`, `paper/analyse_text.py` | text/RAG generality, P1 to P5 on text, P2 with natural questions, quality at a search budget with nDCG@10 |
| B2/C. Quora (522,931 documents) and a database-size sweep (text and images) | `configs/colab_text_quora.yaml`, `paper/scale_sweep.py` | "one scale", hubness at larger size |
| D. Navigation and discrimination measured separately (first-hit replay of the Faiss HNSW search) | `ravi/channels.py`, `paper/channel_split.py` | "no estimator for each channel", "P1 and P2 mechanisms not validated" |
| E. MAE feature variants (centered, standardized, whitened) | `paper/mae_check.py` | "verify the MAE pipeline", "report against a centered reference" |
| F. System cost (build time, index size, throughput, latency) | `paper/system_cost.py` | "no latency, memory, construction cost or variability" |
| G. A second image dataset (Tiny-ImageNet) and the cross-dataset analysis of P1 to P5 | `configs/colab_image2_tinyimagenet.yaml`, `paper/cross_dataset.py` | "single dataset", "generality", "independent observations" |

## Run

Open `RAVI_Extension_Colab.ipynb` in Google Colab with a GPU runtime. Choose `PROFILE = "minimum"` (F, E, A, D and FiQA, about 4 h), `"full"` (everything, about 9 h) or `"custom"` in the settings cell and run all cells (the code is embedded). It expects the first notebook's run in `MyDrive/RAVI_survey/runs/colab_survey`. Time on an A100 is about 1.5 to 2 h (A), 1.5 h (B1), 3 to 4 h (B2 and C), 30 min (D), 10 min (E), 1 min (F) and 1.5 to 2 h (G). Every stage resumes after a disconnect.

Command line (any machine with a GPU):

```bash
# A
python -m ravi reduce  -c configs/colab_dose.yaml   # then gt, geometry, bench, collect, survey
python paper/analyse_dose.py runs/colab_dose/results
# B1
python paper/extract_text.py -c configs/colab_text_fiqa.yaml --dataset fiqa --n_query 648
for s in reduce gt geometry bench collect survey; do python -m ravi $s -c configs/colab_text_fiqa.yaml; done
python paper/text_extra.py -c configs/colab_text_fiqa.yaml
python paper/analyse_text.py runs/colab_text_fiqa/results FiQA
# B2 and C
python paper/extract_text.py -c configs/colab_text_quora.yaml --dataset quora --n_query 5000 --symmetric --max_len 128
for s in reduce gt geometry bench collect survey; do python -m ravi $s -c configs/colab_text_quora.yaml; done
python paper/scale_sweep.py -c configs/colab_text_quora.yaml --sizes 50000 100000 250000 522931
```

```bash
# D (needs the dose run for the image spaces, the crossmodal folder of the first run, and the FiQA run for text)
python paper/channel_split.py -c runs/colab_dose/config.yaml     --mode spaces     --n_queries 1000
python paper/channel_split.py -c runs/colab_survey/config.yaml   --mode crossmodal --n_queries 1000
python paper/channel_split.py -c runs/colab_text_fiqa/config.yaml --mode text      --n_queries 1000
# G (second image dataset, then the cross-dataset table)
for s in extract reduce gt geometry bench collect survey; do python -m ravi $s -c configs/colab_image2_tinyimagenet.yaml; done
python paper/cross_dataset.py Food-101=runs/colab_survey/results Tiny-ImageNet=runs/colab_image2/results FiQA=runs/colab_text_fiqa/results --out runs/cross_dataset
# E
python paper/mae_check.py -c runs/colab_dose/config.yaml --model vit_base_patch16_224.mae
# F (reads bench.csv of the first run, no GPU needed)
python -I paper/system_cost.py results results
```

## What each script writes

- `channel_split.py` writes `channel_split.csv` (W, W_nav, W_disc, share of navigation and the ratio of replayed to Faiss distance evaluations, which must be 1.00 for every space), `channel_split_rho.csv` (Spearman between each channel and query LID, hubness and contrast), `channel_split_p2.csv` (image versus text queries) and `channel_split_text.csv` (natural questions versus held-out documents).
- `mae_check.py` writes `mae_check.csv`.
- `cross_dataset.py` writes `cross_dataset.csv`, `cross_dataset.tex` (Table `tab:crossdata`) and `cross_dataset_summary.txt` (P1 per dataset, the Fisher-z average over datasets with its 95% interval, a stratified permutation test and the number of datasets with the same sign).
- `system_cost.py` writes `system_cost.csv` and `system_cost.tex` (Table `tab:syscost`).

- `analyse_dose.py` writes `dose_response.csv`, `dose_response.tex` (Table `tab:dose`) and `dose_summary.txt`.
- `analyse_text.py` writes `text_cards_<name>.tex` and `text_summary_<name>.txt`.
- `scale_sweep.py` writes `scale_sweep.csv` (work at recall 0.9 and 0.95, query LID, contrast and hubness skewness per model and size) and `scale_sweep_rho.csv` (Spearman between query LID and work at each size).

## Tests

`pytest tests/test_extension.py tests/test_cross_dataset.py` runs the whole text pipeline, the P2 and nDCG code, the size sweep, the first-hit replay (it checks that the replay evaluates exactly the distances of Faiss) and the MAE variants on fake data, and the cross-dataset analysis on the pilot results (no GPU, no download, about 1 min).
These tests show that the code runs and that nDCG is computed correctly. They are not results.

## Notes

- The text models and prefixes are in `paper/extract_text.py` (`PREFIX`). e5 needs "query: " and "passage: ", bge needs an instruction on the query side of asymmetric tasks.
- The BEIR data come from the `BeIR/<name>` copies on the Hugging Face hub, with the `beir` package as a fallback.
- The k-occurrence in the size sweep is counted from a fixed number of sampled voters (default 20,000), so hubness is comparable across sizes.
