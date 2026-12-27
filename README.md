# Representation-Aware Vector Search: pilot study code and measurements

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zytona20/ravi-survey-pilot/blob/main/RAVI_Survey_Experiments.ipynb)

This repository accompanies the survey *Representation-Aware Vector Search: A Survey of How Deep Embedding Geometry Shapes Approximate Nearest Neighbor Indexing* (submitted to ACM Computing Surveys). It contains:
- the code of the pilot study in Section 11;
- every measurement from the authors' run;
- the script that turns those measurements into the numbers, tables and figures of the paper.

## Contents

| Path | What it is |
|---|---|
| `RAVI_Survey_Experiments.ipynb` | Self-contained Google Colab notebook that runs the whole pilot study (the code is embedded) |
| `ravi/` | Source of the `ravi` package used by the notebook (version 0.3.0) |
| `configs/colab_survey.yaml` | Configuration of the pilot study (data, encoders, reductions, indexes, seeds) |
| `results/` | Measurements of the authors' first run on 26 Oct 2026 (CSV), with the configuration (`config_used.yaml`) and environment (`env.json`) |
| `results/ravi_all_results.zip` | All measurements of the revision in one archive: the clean Food-101 re-run, dose-response, MAE check, navigation and discrimination split, system cost, FiQA, Tiny-ImageNet, Quora, size sweep and the four-workload table. Its own `README.md` says which notebook and profile produced each folder |
| `paper/analyse.py` | Computes every number reported in Section 11 from `results/` |
| `paper/numbers.json` | Output of `analyse.py` for the included results, for comparison |
| `paper/make_fig3.py` | Generates Figure 3. Panel (b) is the exact distance distribution of Gaussian data; panel (c) is a simulation with a fixed seed |
| `tests/` | Unit tests of the metrics, indexes and analysis helpers |

## Reproduce the paper's numbers (no GPU, a few minutes)

```bash
pip install numpy pandas scipy
python paper/analyse.py . my_numbers.json
```

`my_numbers.json` should match `paper/numbers.json`. The table and figure numbers below refer to the submitted version:
- Table 7 (geometry cards);
- Table 8 (status of the predictions);
- Figure 5 (P1, P2, P3);
- the statistics quoted in Section 11.

## Re-run the experiments (Google Colab, GPU)

1. Click **Open in Colab** above.
2. Choose *Runtime → Change runtime type → GPU*.
3. Run all cells.

The notebook does the following:
- downloads Food-101 from Hugging Face (`ethz/food101`; no account needed);
- downloads the six public checkpoints through `timm` and `open_clip`;
- embeds the images and builds 42 compact spaces;
- runs HNSW and IVF with two seeds and writes `survey_results.zip`.

Results are saved to Google Drive, so a disconnect loses nothing: run all cells again and finished stages are skipped. The authors' run used an NVIDIA A100 (40 GB) with Faiss 1.15.1 (`results/env.json`).

## Setup in brief

- **Data:** the 75,750 Food-101 training images form the database. The queries are 20 validation images per class (2,020 images). For the cross-modal test (P2) there are also 808 text queries: 101 class names × 8 prompt templates.
- **Encoders:**
  - ResNet-50 (`resnet50.a1_in1k`);
  - ConvNeXt-B (`convnext_base.fb_in22k_ft_in1k`);
  - ViT-B/16 (`vit_base_patch16_224.augreg_in21k_ft_in1k`);
  - CLIP ViT-B/16 (`vit_base_patch16_clip_224.openai`);
  - DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`);
  - MAE ViT-B/16 (`vit_base_patch16_224.mae`).
- **Compact spaces:** PCA to 64, 128 and 256 dimensions. In addition, three linear heads at 256 dimensions: a ranking head, the same head with a hubness penalty, and the same head with a KoLeo spreading term.
- **Indexes:** Faiss HNSW (M = 16, efConstruction = 200, efSearch 10–1,024) and IVF (256 cells, nprobe 1–256), each with seeds 0 and 1.
- **Search work** is the number of distance evaluations per query (`ndis`) needed to reach a recall@10 target. It is interpolated log-linearly between the two settings that bracket the target and averaged over the seeds.

## All measurements of the revision

`results/ravi_all_results.zip` is the single archive that backs every table and figure of Sections 11.1 to 11.11 of the revised paper. Unzip it to see the CSV files. The embeddings are not included and can be rebuilt with the two notebooks. The clean re-run of the Food-101 survey in the archive reproduces the first run within about 0.2% on the search-work cards.

## Notes

- `results/survey_report.md` was written by the notebook from the nearest grid setting. The paper uses the interpolated values from `paper/analyse.py`, so some cost values differ slightly between the two (for example, ResNet-50 HNSW at recall 0.9: 675 on the grid, 539 interpolated).
- Throughput (QPS) values in `results/report.md` were measured on a shared Colab machine and are not used in the paper; the paper reports hardware-independent distance evaluations.
- Food-101 images and model weights are not redistributed here. They are downloaded from their original sources and remain under their own licences.

## Citation

If you use this code or these measurements, please cite the survey (see `CITATION.cff`).

## License

Code: MIT (see `LICENSE`). Measurements in `results/`: CC BY 4.0.

## Extension experiments (revision)

A weight sweep for the two regularizers, a text workload (FiQA, Quora), a database-size sweep, a measured split of navigation and discrimination, an MAE feature check, a system-cost table and a second image dataset with a cross-dataset analysis are described in [`EXTENSION_README.md`](EXTENSION_README.md) and run from `RAVI_Extension_Colab.ipynb`. `paper/paper_checks.py` reproduces the fidelity check and the quality-at-a-budget table of the revised paper from `results/`.


## Text workload

`results_text_fiqa/` contains the FiQA measurements used in Sections 11.6 to 11.8 of the paper. Run `python paper/text_numbers.py results_text_fiqa text_numbers.json` to recompute every number quoted there.

## Integrity checks and clean re-runs

Long extractions on Colab can be cut off at any moment. `ravi/integrity.py` makes the pipeline robust against that.

- The extract stage resumes from the first row that is really filled in the data file. It never trusts the progress counter alone, so an interrupted copy cannot leave empty rows behind.
- Every embedding file is checked for empty or non-finite rows. A damaged model is extracted again, healthy models are kept.
- `python -m ravi verify -c configs/colab_survey.yaml` checks all embeddings and stops with a clear message if one is damaged.
- A fingerprint of the embeddings is stored in `emb_fingerprint.json`. If the embeddings change, the derived stages (`spaces`, `gt`, `parts`, `results`, `figures`) are deleted automatically, so results never mix old and new data.

For a clean re-run, open `RAVI_Survey_Experiments.ipynb` with `OVERWRITE_CODE = True` and `FRESH_DERIVED = True`, run all cells, then run `RAVI_Extension_Colab.ipynb`.

For the three remaining extension experiments (Tiny-ImageNet, size sweep, Quora) set `PROFILE = "optional"` in `RAVI_Extension_Colab.ipynb`, or `"tiny"`, `"size"` or `"quora"` to run one at a time. `DRIVE_LIGHT = True` keeps the large `spaces` folders off Drive.
