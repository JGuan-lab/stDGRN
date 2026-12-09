# stDGRN: Inferring Directed Gene Regulatory Networks from Spatial Transcriptomics via Positive–Unlabeled Learning of Expression and Spatial Associations

## 1. Introduction

stDGRN is a dual-branch graph attention model for inferring directed transcription factor (TF)–target gene regulatory networks (GRNs) from spatial transcriptomic data. It is applicable to both single-cell resolution (e.g., seqFISH+, MERFISH, STARmap, 10x Xenium) and spot-level resolution (e.g., 10x Visium) spatial transcriptomic datasets, as well as simulated spatial single-cell datasets.

Given a gene expression matrix and corresponding spatial coordinates, stDGRN constructs two gene graphs over the same set of genes: a signed expression correlation graph derived from Spearman rank correlation and a spatial-expression association graph computed via multi-scale bivariate Moran's *I* across spatial neighborhood scales ($q \in \lbrace 3, 10, 30 \rbrace$). Two specialized graph attention (GAT) branches independently encode the expression and spatial graphs, followed by a hierarchical fusion module combining bidirectional cross-modal attention with gated residual connections. A directional bilinear decoder with separate $L_2$-normalized source and target projections scores candidate $\text{TF} \to \text{target}$ edges asymmetrically. To handle incomplete reference regulatory networks without reliable negative examples, stDGRN is trained end-to-end with correlation-aware Positive–Unlabeled (PU) learning and branch-level auxiliary supervision.

The preprocessed benchmark datasets analyzed in the paper (`Real.zip` and `Sim.zip`) are available on Zenodo at https://doi.org/10.5281/zenodo.24913100 (https://zenodo.org/records/24913100). Download and extract both archives into `./Datasets/` to create `./Datasets/Real/` and `./Datasets/Sim/`.

stDGRN corresponds to the following paper:

[Authors], stDGRN: Inferring Directed Gene Regulatory Networks from Spatial Transcriptomics via Positive–Unlabeled Learning of Expression and Spatial Associations, [Journal Name], [Year]. [DOI]


## 2. Dependencies

Tested environment:

```text
Python == 3.7.16
tensorflow == 2.4.0
numpy == 1.19.0
pandas == 1.3.0
scipy == 1.7.0
scikit-learn == 1.0
zarr == 2.12.0   # optional, only required if loading Xenium cells.zarr coordinates
```

To install compatible dependencies via `pip`, please use:

```bash
pip install -r requirements.txt
```

## 3. Evaluate stDGRN on real spatial transcriptomic datasets

### 3.1 Prepare data

The 15 real spatial transcriptomic datasets (Dataset1–Dataset15) are organized under `./Datasets/Real/` by gene panel (`TFs+500` and `TFs+1000`) and reference network (`Non-Specific` ChIP-seq and `STRING`), forming 60 benchmark settings:

- Mouse datasets (use `./TF_lists/mouse-tfs.csv`): `Dataset1`, `Dataset2`, `Dataset4`, `Dataset5`, `Dataset10`, `Dataset15`
- Human datasets (use `./TF_lists/human-tfs.csv`): `Dataset3`, `Dataset6`, `Dataset7`, `Dataset8`, `Dataset9`, `Dataset11`, `Dataset12`, `Dataset13`, `Dataset14`

Each dataset directory `<ds>/` contains:

- `<ds>-ExpressionData.csv`: gene expression matrix (rows = genes, columns = cells/spots)
- `<ds>-network.csv`: reference regulatory network (`Gene1,Gene2,EdgeWeight`)
- `<ds>_coords.csv`: two-column `(x, y)` spatial coordinates aligned to the cells/spots in `<ds>-ExpressionData.csv`
- `<ds>-SpatialAdj_Directed_moran.csv`: multi-scale bivariate Moran's *I* spatial association matrix ($G \times G$)
- `<ds>_edge_folds.csv`: shared 3-fold edge-level cross-validation split (`Gene1,Gene2,fold`)

Precomputed spatial adjacency matrices are already provided in `./Datasets/Real/`. If you want to build the multi-scale spatial association matrix from expression data and spatial coordinates (or on your own spatial transcriptomic dataset), please use:

```text
Parameters:
--dataset:    Dataset name (prefix of input/output files, e.g., Dataset1)
--data_dir:   Directory containing <dataset>-ExpressionData.csv
--coords:     Path to spatial coordinates (.csv, .npy, .parquet, or Xenium cells.zarr)
--cell_idx:   Optional .npy cell index file to subset raw coordinates (for Xenium data)
--scales:     Comma-separated spatial KNN scales (default: 3,10,30)
--aggregator: Multi-scale aggregation rule (default: max_abs)
```

```bash
python Preprocess/build_SpatialAdj_moran.py --dataset Dataset1 --data_dir ./Datasets/Real/TFs+500/Non-Specific/Dataset1 --coords ./Datasets/Real/TFs+500/Non-Specific/Dataset1/Dataset1_coords.csv --scales 3,10,30 --aggregator max_abs
```

Precomputed 3-fold edge splits (`<ds>_edge_folds.csv`) are already provided. To regenerate them (or preprocess raw 10x Xenium Zarr data via `Preprocess/build_Expression_from_xenium.py`), specify the species-matched external TF list via `--tf-list` (`./TF_lists/mouse-tfs.csv` for mouse or `./TF_lists/human-tfs.csv` for human, which is the script default; add `--overwrite` when replacing an existing file):

```bash
python Preprocess/make_edge_folds.py --data-dir ./Datasets/Real/TFs+500/Non-Specific -d Dataset1 --tf-list ./TF_lists/mouse-tfs.csv --folds 3 --seed 42
```

### 3.2 Command to run stDGRN

For real datasets, configure `CONFIG` in `main.py` to use external TF decoupling (`tf_source_mode = 'external_only'`, `gene_subset_mode = 'tf_outgoing'`) with the species-matched external TF list (`./TF_lists/mouse-tfs.csv` for mouse or `./TF_lists/human-tfs.csv` for human):

```text
Parameters (in main.py CONFIG):
input_path:                Path to the dataset directory (can also be overridden via env var STDGRN_INPUT)
output_path:               Output directory for predicted networks (default: ./Output)
tf_list_path:              Path to external TF list (./TF_lists/mouse-tfs.csv or ./TF_lists/human-tfs.csv)
tf_source_mode:            'external_only' for real datasets
gene_subset_mode:          'tf_outgoing' for real datasets
cv:                        Number of edge-level cross-validation folds (default: 3)
epochs:                    Maximum training epochs (default: 600)
learning_rate:             Adam learning rate (default: 0.001)
hidden1 / dim:             Layer 1 hidden dim (default: 200) / embedding dim (default: 300)
dropout:                   GAT attention dropout rate (default: 0.4)
weight_decay:              L2 regularization coefficient (default: 1e-4)
early_stopping:            Early stopping patience on validation loss (default: 50)
ratio:                     Unlabeled-to-positive sampling ratio per epoch (default: 8)
unlabeled_weight:          Base unlabeled PU loss weight (default: 0.3)
sampling_suppression:      Correlation-aware sampling suppression factor (default: 0.3)
aux_weight:                Auxiliary branch decoder loss weight (default: 0.2)
gate_anti_collapse_weight: Gate regularization penalty weight (default: 0.05)
sparsify_k:                Top-k neighbors kept per gene during graph sparsification (default: 20)
seed:                      Random seed (default: 123)
```

```bash
# Example: run on Dataset1 (Mouse, TFs+500, Non-Specific)
# Ensure CONFIG in main.py sets:
#   'tf_list_path': './TF_lists/mouse-tfs.csv'
#   'tf_source_mode': 'external_only'
#   'gene_subset_mode': 'tf_outgoing'

# Linux / macOS
STDGRN_INPUT=./Datasets/Real/TFs+500/Non-Specific/Dataset1 python main.py

# Windows PowerShell
$env:STDGRN_INPUT="./Datasets/Real/TFs+500/Non-Specific/Dataset1"; python main.py
```

### 3.3 Output files and evaluation

All outputs are saved under `./Output/`:

- `pred_fold0_<ds>.csv`, `pred_fold1_<ds>.csv`, `pred_fold2_<ds>.csv`: per-fold candidate $\text{TF} \to \text{target}$ predictions from 3-fold edge-level cross-validation.
- `CV_predictions_<ds>.csv`: aggregated 3-fold cross-validation predictions (**used to compute benchmark AUROC and AUPR against `<ds>-network.csv`**).
- `pred_final_<ds>.csv` and `Inferred_result_<ds>.csv`: final predictions refit on all known labels with all known edges excluded (**used for identifying novel candidate target genes**).

Each CSV file contains columns `Gene1, Gene2, EdgeWeight, RawLogit, is_known_TF, Direction, ExprCorrelation`, sorted in descending order of `EdgeWeight`.

To evaluate the 3-fold cross-validation predictions (`CV_predictions_<ds>.csv`) on the unified candidate grid (AUROC, AUPR, AUPR ratio, and EPR), please use `evaluate.py`:

```text
Parameters:
-p / --pred_file:  Path to CV prediction CSV (./Output/CV_predictions_<ds>.csv)
-n / --network:    Path to reference network CSV (<ds>-network.csv)
--tf-list:         Path to species-matched external TF list (./TF_lists/mouse-tfs.csv or ./TF_lists/human-tfs.csv)
--expression:      Optional path to <ds>-ExpressionData.csv (auto-inferred from -n directory by default)
```

```bash
# Example: evaluate Dataset1 (Mouse, TFs+500, Non-Specific)
python evaluate.py -p ./Output/CV_predictions_Dataset1.csv -n ./Datasets/Real/TFs+500/Non-Specific/Dataset1/Dataset1-network.csv --tf-list ./TF_lists/mouse-tfs.csv
```

## 4. Evaluate stDGRN on simulated spatial transcriptomic datasets

### 4.1 Prepare data

The 56 simulated spatial single-cell datasets are organized under `./Datasets/Sim/TFs+500/` and `./Datasets/Sim/TFs+1000/`, grouped by cell count (`cells500`, `cells1000`, `cells2000`, `cells5000`). Each cell-count directory contains 7 cell-type-specific BEELINE ChIP-seq networks (`hESC`, `hHEP`, `mDC`, `mESC`, `mHSC-E`, `mHSC-GM`, `mHSC-L`), named `SIM{cells}_{network}` (e.g., `./Datasets/Sim/TFs+500/cells500/SIM500_hESC`, `./Datasets/Sim/TFs+1000/cells2000/SIM2000_mESC`).

Each dataset directory `<ds>/` contains `<ds>-ExpressionData.csv`, `<ds>-network.csv`, `<ds>_coords.csv`, `<ds>-SpatialAdj_Directed_moran.csv`, `<ds>_edge_folds.csv`, `<ds>_goldTFs.csv`, and `<ds>_cellmeta.csv`.

To regenerate the multi-scale spatial association matrix for a simulated dataset, please use:

```bash
python Preprocess/build_SpatialAdj_moran.py --dataset SIM500_hESC --data_dir ./Datasets/Sim/TFs+500/cells500/SIM500_hESC --coords ./Datasets/Sim/TFs+500/cells500/SIM500_hESC/SIM500_hESC_coords.csv --scales 3,10,30 --aggregator max_abs
```

Precomputed 3-fold edge splits (`<ds>_edge_folds.csv`) are already provided for all 56 simulated datasets. If you need to regenerate `<ds>_edge_folds.csv` for a simulated dataset, **always pass that dataset's own `<ds>_goldTFs.csv` via `--tf-list`** (do not rely on the default `./TF_lists/human-tfs.csv`, which does not cover all ground-truth regulators in the simulated datasets and would filter out reference edges; add `--overwrite` when replacing an existing file):

```bash
python Preprocess/make_edge_folds.py --data-dir ./Datasets/Sim/TFs+500/cells500 -d SIM500_hESC --tf-list ./Datasets/Sim/TFs+500/cells500/SIM500_hESC/SIM500_hESC_goldTFs.csv --folds 3 --seed 42
```

### 4.2 Command to run stDGRN

For simulated datasets, regulator TFs are defined directly by the ground-truth simulation network (`tf_list_path = None`, `tf_source_mode = 'label_only'`, `gene_subset_mode = 'none'`, which is the default setting in `main.py`):

```bash
# Example: run on SIM500_hESC (TFs+500, 500 cells)
# Ensure CONFIG in main.py sets:
#   'tf_list_path': None
#   'tf_source_mode': 'label_only'
#   'gene_subset_mode': 'none'

# Linux / macOS
STDGRN_INPUT=./Datasets/Sim/TFs+500/cells500/SIM500_hESC python main.py

# Windows PowerShell
$env:STDGRN_INPUT="./Datasets/Sim/TFs+500/cells500/SIM500_hESC"; python main.py
```

### 4.3 Output files and evaluation

Outputs follow the same format as Section 3.3 and are saved under `./Output/`:

- `CV_predictions_<ds>.csv`: aggregated 3-fold edge-level cross-validation predictions for AUROC and AUPR evaluation against the ground-truth regulatory network `<ds>-network.csv` over regulator TFs listed in `<ds>_goldTFs.csv`.
- `Inferred_result_<ds>.csv`: final refit predictions excluding all known ground-truth edges.

To evaluate the 3-fold cross-validation predictions on a simulated dataset (using `<ds>_goldTFs.csv` as `--tf-list`), please use:

```bash
# Example: evaluate SIM500_hESC (TFs+500, 500 cells)
python evaluate.py -p ./Output/CV_predictions_SIM500_hESC.csv -n ./Datasets/Sim/TFs+500/cells500/SIM500_hESC/SIM500_hESC-network.csv --tf-list ./Datasets/Sim/TFs+500/cells500/SIM500_hESC/SIM500_hESC_goldTFs.csv
```
