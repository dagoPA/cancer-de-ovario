# Cancer de Ovario - Ovarian Cancer Subtyping

This repository contains code and experiments for ovarian cancer subtyping using machine learning techniques. The main focus is on histological subtyping of ovarian cancer using the UBC-OCEAN dataset.

## Structure

- `ovarian-subtyping/`: Contains scripts for ovarian cancer subtyping experiments
  - `slurm.sh`: Contains the main experiments for ovarian cancer subtyping
  - `check_slide.py`: Script for validating slide data
  - `plot_results.py`: Script for visualizing results
  - `prepare_csv_dataset.py`: Script for preparing the dataset in CSV format

- `CLAM/`: Clustering-constrained Attention Multiple instance learning model (cleaned version with only essential dependencies)

## Feature Extraction with TRIDENT

TRIDENT (TRanslational Image Detection and Extraction Network) is a feature extraction method for computational pathology developed by the Mahmood Lab. It provides state-of-the-art feature representations for histopathology images that can be used for downstream tasks like classification.

To extract features using TRIDENT:

1. Prepare your dataset of whole slide images (WSIs)
2. Run the feature extraction script:
```bash
python -m CLAM.extract_features_trident \
  --data_h5_dir /path/to/wsi/patches \
  --data_slide_dir /path/to/wsi/slides \
  --csv_path /path/to/dataset.csv \
  --feat_dir /path/to/output/features \
  --batch_size 256 \
  --model_type trident_vit_base
```

The extracted features will be saved in both .h5 and .pt formats in the specified output directory.

For more information about TRIDENT, visit the official repository: https://github.com/mahmoodlab/TRIDENT

## Running Experiments

The experiments in `ovarian-subtyping/slurm.sh` can be run using SLURM workload manager on a computing cluster. Each experiment is designed to test different variations of the CLAM model for ovarian cancer subtyping.

To run an experiment:

1. Make sure you have the required dependencies installed
2. Prepare your dataset and extract features using CONCH
3. Create dataset splits using:
```bash
python create_splits_seq.py --task task_UBC_histo_subtyping --seed 1 --label_frac 0.75 --k 10
```
4. Run the desired experiment using SLURM:
```bash
sbatch --account your_account -t 72:00:00 -p gpu_partition -n 1 --gpus 1 --cpus-per-task=4 --mem=120G \
python -m CLAM.main \
--drop_out \
--early_stopping \
--lr 2e-4 \
--k 10 \
--label_frac 0.75 \
--exp_code task_UBC_histo_subtyping \
--weighted_sample \
--bag_loss ce \
--inst_loss svm \
--task task_UBC_histo_subtyping \
--model_type clam_sb \
--log_data --subtyping \
--data_root_dir /path/to/features/CONCH \
--split_dir /path/to/splits/task_UBC_histo_subtyping_75 \
--results_dir /path/to/results
```

## Experiment Descriptions

The `slurm.sh` file contains several experiments for ovarian cancer subtyping:

1. **Baseline CLAM Model**: 
   - Uses the standard CLAM single-branch (clam_sb) architecture
   - Applies cross-entropy loss for bag classification and SVM loss for instance classification
   - Parameters: learning rate 2e-4, 10-fold cross-validation, 75% label fraction


3. **CLAM with DIP (Deep Instance Pooling)**:
   - Implements a deep instance pooling layer to better aggregate instance features
   - Uses a 512-dimensional feature space with 64 pooling clusters
   - Includes a hidden dimension of 128 for the DIP module
   - Activated with the `--model_type clam_dip_sb` flag

4. **CLAM with Stochastic Attention**:
   - Implements stochastic attention mechanism that randomly samples a subset of patches
   - Uses 32 patches for attention sampling
   - Helps to reduce overfitting and improve generalization
   - Activated with the `--model_type clam_stochastic_attention_sb` flag

5. **CLAM with Multibranch Architecture**:
   - Uses a multi-branch architecture (clam_mb) that can better capture different aspects of the data
   - Activated with the `--model_type clam_mb` flag

## STROBE Compliance

This repository is structured to comply with STROBE (STrengthening the Reporting of OBservational studies in Epidemiology) guidelines for sharing on Zenodo.
