# PathoLIC

Official implementation of **A Content-Aware Variable-Rate Framework for Pathology Learned Image Compression (PathoLIC)**.

Paper: [Medical Image Analysis, 2026](https://www.sciencedirect.com/science/article/pii/S1361841526000873)

## Framework

![PathoLIC framework](assets/final_framework.png)



This repository covers:
- Environment setup
- Data setup
- Training and testing the compression framework
- Downstream validation (subtyping, survival, ROI retrieval, patch classification, nuclei segmentation)

## 1. Environment Setup

### Python and CUDA

Recommended:
- Python `3.10.9`
- CUDA `11.8`
- PyTorch `2.2.2+cu118`

### Install dependencies

```bash
git clone https://github.com/wqli498/PathoLIC.git
cd PathoLIC

conda activate compression4wsi

pip install --upgrade pip
pip install -r requirements.txt
```

For strict server-level reproducibility (full environment snapshot), use:

```bash
pip install -r requirements-full.txt
```

Notes:
- `requirements.txt` is the curated dependency set for this project.
- `requirements-full.txt` is a full `pip freeze` snapshot from the `compression4wsi` environment.
- This repository includes local `compressai/` and `nnUNet/` directories.
- If `compressai/` is incomplete, modified, or causes import/build issues, reinstall `compressai` from the official repository or official package first, then verify that the local project version and your Python environment are consistent.
- If `nnUNet/` is incomplete or inconsistent with your environment, reinstall `nnUNet v2` from the official repository/package first, then verify that the local project code and your runtime environment are aligned.

## 2. Data Setup

Expected WSI split layout for preprocessing:

```text
<WSI_ROOT>/
  train/
    *.svs
  val/
    *.svs
  test/
    *.svs
```

After running preprocessing, outputs are written to:

```text
<SAVE_ROOT>/
  train/
    patches/
    masks/
    stitches/
  val/
    ...
  test/
    ...
```

## 3. Training and Testing

Use placeholders:
- `<WSI_ROOT>`: input WSI split root
- `<SAVE_ROOT>`: output root
- `<CKPT>`: compression model checkpoint (if needed)
- `<TITAN_FOLDER>`: folder for TITAN pretrained assets (used by `--titan_folder`)
- `<CONCH_BIN_PATH>`: path to `conch_v1_5_pytorch_model.bin` (used by `--conch_bin_path`)
- `<CHIEF_WEIGHTS_PATH>`: path to `CHIEF_pretraining.pth` (used by `--chief_weights_path`)
- `<CTRANSPATH_WEIGHTS_PATH>`: path to `ctranspath.pth` (used by `--ctranspath_weights_path`)

When running on your own server, replace these placeholders with your real local paths.

Pretrained model weights used in this project:
- `ProvGigapath` feature extraction / subtyping: `PROVGIGAPATH_TILE_CKPT_PATH`, `PROVGIGAPATH_SLIDE_CKPT_PATH`
- `TITAN` feature extraction / survival: `TITAN_TILE_CKPT_PATH`, `TITAN_SLIDE_CKPT_PATH`
- `CONCH` encoder for TITAN preprocessing: `CONCH_BIN_PATH`
- `CHIEF` attention pipeline: `CHIEF_WEIGHTS_PATH` + `CTRANSPATH_WEIGHTS_PATH`

Official PathoLIC checkpoint:

```bash
wget https://github.com/wqli498/PathoLIC/releases/download/v1.0.0/checkpoint_patholic.pth.tar
export CKPT=/path/to/checkpoint_patholic.pth.tar
```

### 3.1 Preprocess only (seg/patch/stitch)

```bash
python preprocess1.py \
  --source <WSI_ROOT> \
  --save_dir <SAVE_ROOT> \
  --seg --patch --stitch \
  --cluster_feature None \
  --attn_backend None \
  --feature_extraction_batch_size 128 \
  --compression_epochs 8 \
  --compression_batch_size 8 \
  --experiment TCMGPTDarker_
```

### 3.2 Preprocess + TITAN attention

```bash
python preprocess1.py \
  --source <WSI_ROOT> \
  --save_dir <SAVE_ROOT> \
  --seg --patch --stitch \
  --cluster_feature None \
  --attn_backend titan \
  --titan_stage both \
  --titan_folder <TITAN_FOLDER> \
  --conch_bin_path <CONCH_BIN_PATH> \
  --feature_extraction_batch_size 128 \
  --compression_epochs 8 \
  --compression_batch_size 8 \
  --experiment TCMGPTDarker_
```

If you run CHIEF attention extraction, also pass:
`--chief_weights_path <CHIEF_WEIGHTS_PATH> --ctranspath_weights_path <CTRANSPATH_WEIGHTS_PATH>`.

### 3.3 Compression training

```bash
python main.py \
  --source <WSI_ROOT> \
  --save_dir <SAVE_ROOT> \
  --seg --patch --stitch \
  --cluster_feature ProvGigapath \
  --feature_extraction_batch_size 800 \
  --compression_batch_size 8 \
  --lambda 0.4 0.0025 \
  --beta 1000 \
  --learning_rate 4e-5 \
  --aux_learning_rate 1e-3 \
  --num_batch_adjust_lr_schedule 100000 \
  --learning_rate_scale 0.1 \
  --compression_loss_cal_type 2 \
  --compression_block_num_patch 16 \
  --experiment TCMGPTDarker_
```

### 3.4 Compression evaluation (checkpoint only)

Purpose:
- Validate compression performance on the validation split (`val`) using a trained checkpoint.
- This stage does **not** run compressed feature extraction.

```bash
python main.py \
  --source <WSI_ROOT> \
  --save_dir <SAVE_ROOT> \
  --seg --patch --stitch \
  --feature_extraction_batch_size 800 \
  --compression_epochs 8 \
  --compression_batch_size 8 \
  --lambda 0.4 0.0025 \
  --beta 1000 \
  --learning_rate 4e-5 \
  --aux_learning_rate 1e-3 \
  --num_batch_adjust_lr_schedule 100000 \
  --learning_rate_scale 0.1 \
  --compression_loss_cal_type 2 \
  --compression_block_num_patch 16 \
  --experiment TCMGPTDarker_ \
  --compression_model_checkpoint <CKPT> \
  --only_test_compression True
```

### 3.5 Compression evaluation + extract compressed features

Purpose:
- First, run decode/evaluation from compressed bitstreams.
- Then, extract compressed features for downstream tasks.
- This stage calls `decompression_and_extract_features.py` internally.

This stage is controlled by two key hyperparameters:
- `--attention_type`: `patch_attention` (CHIEF attention) or `auto_titan` (TITAN attention value)
- `--cluster_feature`: `ProvGigapath` (for subtyping) or `TITAN` (for survival)

So there are 4 settings in total:
1. `patch_attention + ProvGigapath`
2. `auto_titan + ProvGigapath`
3. `patch_attention + TITAN`
4. `auto_titan + TITAN`

Example (setting 2: `auto_titan + ProvGigapath`):

```bash
python main.py \
  --source <WSI_ROOT> \
  --save_dir <SAVE_ROOT> \
  --seg --patch --stitch \
  --cluster_feature ProvGigapath \
  --feature_extraction_batch_size 800 \
  --compression_epochs 8 \
  --compression_batch_size 8 \
  --lambda 0.4 0.0025 \
  --beta 1000 \
  --learning_rate 4e-5 \
  --aux_learning_rate 1e-3 \
  --num_batch_adjust_lr_schedule 100000 \
  --learning_rate_scale 0.1 \
  --compression_loss_cal_type 2 \
  --compression_block_num_patch 16 \
  --experiment TCMGPTDarker_ \
  --compression_model_checkpoint <CKPT> \
  --only_test_compression True \
  --extract_compressed_feature True \
  --titan_folder <TITAN_FOLDER> \
  --conch_bin_path <CONCH_BIN_PATH> \
  --attention_type auto_titan
```

For subtyping experiments, use `--cluster_feature ProvGigapath`.
For survival experiments, use `--cluster_feature TITAN`.

Bitstream output path (saved during compression test):

```text
<SAVE_ROOT>/<split>/patches/compressed/<EXPERIMENT>/bytes/<ATTN_BACKEND_DIR>/
```

Where:
- `<split>` is `train` / `val` / `test`
- `<ATTN_BACKEND_DIR>` is `TITAN` when `--attention_type auto_titan`, otherwise `CHIEF`
- each bitstream file is like: `<SLIDE_NAME>_attention_<LAMBDA_MIN>_<LAMBDA_MAX>.bin`

## 4. Downstream Validation

Set common macros first:

```bash
export REPO_ROOT=/path/to/PathoLIC
export SAVE_ROOT=/path/to/save
export CKPT=/path/to/checkpoint_patholic.pth.tar
export UNI_CKPT_PATH=/path/to/uni.bin
```

Set O/C path templates once, then reuse for all downstream tasks:

```bash
export DATASET=BRCA

# O = original feature path, C = compressed feature path
export TRAIN_O=$SAVE_ROOT/$DATASET/train/patches/ProvGigapath_features/h5_files
export VAL_O=$SAVE_ROOT/$DATASET/val/patches/ProvGigapath_features/h5_files
export TEST_O=$SAVE_ROOT/$DATASET/test/patches/ProvGigapath_features/h5_files

export TRAIN_C=$SAVE_ROOT/$DATASET/train/patches/compressed_ProvGigapath_features_titan_<TIME_TAG>/h5_files
export VAL_C=$SAVE_ROOT/$DATASET/val/patches/compressed_ProvGigapath_features_titan_<TIME_TAG>/h5_files
export TEST_C=$SAVE_ROOT/$DATASET/test/patches/compressed_ProvGigapath_features_titan_<TIME_TAG>/h5_files
```

Setting convention for all downstream tasks:
- `O->O`: train on original, test on original
- `O->C`: train on original, test on compressed
- `C->O`: train on compressed, test on original
- `C->C`: train on compressed, test on compressed

### 4.1 Subtyping (WSI-level)

This section runs WSI-level subtyping with Prov-GigaPath slide encoder.  
The command below is an `O->C` example (train on original features, validate/test on compressed features).

If you want to switch setting:
- `O->O`: set `TRAIN_ROOTPATH/VAL_ROOTPATH/TEST_ROOTPATH` to `*_O`
- `O->C`: set train to `*_O`, val/test to `*_C`
- `C->O`: set train to `*_C`, val/test to `*_O`
- `C->C`: set all three to `*_C`

If you want to switch dataset or split CSV:
- update `TASKCFG`, `DATASETCSV`, `PRESPLITDIR`
- update `TRAIN_O/VAL_O/TEST_O` and `TRAIN_C/VAL_C/TEST_C`

```bash
export TASKCFG=$REPO_ROOT/finetune/task_configs/BRCA.yaml
export DATASETCSV=$REPO_ROOT/dataset_csv/BRCA/BRCA.csv
export PRESPLITDIR=$REPO_ROOT/dataset_csv/BRCA

# Example: O->C setting
export TRAIN_ROOTPATH=$TRAIN_O
export VAL_ROOTPATH=$VAL_C
export TEST_ROOTPATH=$TEST_C

export MAX_WSI_SIZE=250000
export MODELARCH=gigapath_slide_enc12l768d
export TILEEMBEDSIZE=1536
export LATENTDIM=768
export EPOCH=50
export GC=32
export BLR=0.002
export WD=0.05
export LD=0.95
export FEATLAYER=11
export DROPOUT=0.1
export PROVGIGAPATH_SLIDE_CKPT_PATH=/path/to/provgigapath_slide_ckpt.pth

CURRENT_TIME=$(date +"%Y%m%d_%H%M%S")
export SAVEDIR=$SAVE_ROOT/BRCA/train_all_test_all/$CURRENT_TIME
export EXPNAME=Train_Orig_Test_TITAN_epoch-${EPOCH}

python $REPO_ROOT/finetune/main.py \
  --task_cfg_path $TASKCFG \
  --dataset_csv $DATASETCSV \
  --model_arch $MODELARCH \
  --blr $BLR \
  --layer_decay $LD \
  --optim_wd $WD \
  --dropout $DROPOUT \
  --drop_path_rate 0.0 \
  --val_r 0.1 \
  --epochs $EPOCH \
  --input_dim $TILEEMBEDSIZE \
  --latent_dim $LATENTDIM \
  --feat_layer $FEATLAYER \
  --warmup_epochs 1 \
  --gc $GC \
  --model_select last_epoch \
  --lr_scheduler cosine \
  --folds 1 \
  --save_dir $SAVEDIR \
  --pretrained $PROVGIGAPATH_SLIDE_CKPT_PATH \
  --report_to tensorboard \
  --exp_name $EXPNAME \
  --max_wsi_size $MAX_WSI_SIZE \
  --train_root_path $TRAIN_ROOTPATH \
  --val_root_path $VAL_ROOTPATH \
  --test_root_path $TEST_ROOTPATH \
  --pre_split_dir $PRESPLITDIR \
  --split_dir $PRESPLITDIR
```

### 4.2 Survival prediction (WSI-level)

This section runs BRCA survival prediction using TITAN slide embeddings.  
The example shown is `O->O` baseline.

If you want to switch setting:
- `O->O`: use `ORIG_*` for all train/val/test directories
- `O->C`: train uses `ORIG_TRAIN`, val/test use `COMP_VAL/COMP_TEST`
- `C->O`: train uses `COMP_TRAIN`, val/test use `ORIG_VAL/ORIG_TEST`
- `C->C`: use `COMP_*` for all train/val/test directories

If you want to switch dataset:
- replace `CSV_PATH` with your label CSV
- replace `ORIG_*` / `COMP_*` embedding directories

```bash
export BASE_DIR=$SAVE_ROOT/BRCA
export CSV_PATH=$BASE_DIR/survival/BRCA_DSS_labels_5fold.csv
export OUT_BASE=$BASE_DIR/survival

# O/C example paths for TITAN slide embedding
export ORIG_TRAIN=$BASE_DIR/train/patches/TITAN_slide_pt
export ORIG_VAL=$BASE_DIR/val/patches/TITAN_slide_pt
export ORIG_TEST=$BASE_DIR/test/patches/TITAN_slide_pt
export COMP_TRAIN=$BASE_DIR/train/patches/compressed_TITAN_features_<TIME_TAG>/TITAN_slide_pt
export COMP_VAL=$BASE_DIR/val/patches/compressed_TITAN_features_<TIME_TAG>/TITAN_slide_pt
export COMP_TEST=$BASE_DIR/test/patches/compressed_TITAN_features_<TIME_TAG>/TITAN_slide_pt

# Example: O->O baseline
python $REPO_ROOT/titan_survival_brca.py \
  --labels_5fold_csv $CSV_PATH \
  --slide_pt_dir $ORIG_TRAIN \
  --slide_pt_dir $ORIG_VAL \
  --slide_pt_dir $ORIG_TEST \
  --out_dir $OUT_BASE/run_titan_cv_Train_Orig_Test_Orig \
  --tumor_only \
  --l2_norm

# Example: O->C
python $REPO_ROOT/titan_survival_brca.py \
  --labels_5fold_csv $CSV_PATH \
  --slide_pt_dir $ORIG_TRAIN \
  --slide_pt_dir $COMP_VAL \
  --slide_pt_dir $COMP_TEST \
  --out_dir $OUT_BASE/run_titan_cv_case2 \
  --tumor_only \
  --l2_norm
```

### 4.3 ROI retrieval (Patch-level)

This section runs patch-level retrieval on CRC-style datasets.  
The example command at the end is `O->O`; switch train/test roots to `TRAIN_C` / `TEST_C` to get `O->C`, `C->O`, or `C->C`.

If you want to switch dataset:
- change `TRAIN_O`, `TEST_O`, and compression outputs in `VARROOT`
- keep `tile_size` aligned with your patch size

The retrieval script requires UNI weights.
You can either:
- export `UNI_CKPT_PATH=/path/to/uni.bin`
- or append `--ckpt /path/to/uni.bin` to each retrieval command

```bash
export TRAIN_O=/path/to/NCT-CRC-HE-100K
export TEST_O=/path/to/CRC-VAL-HE-7K
export VARROOT=/path/to/_crc_variants
export RETR_OUT=/path/to/_uni_retrieval_out

python -u $REPO_ROOT/revision_compression_png_crc.py \
  --src_root $TRAIN_O \
  --dst_root $VARROOT/NCT-CRC-HE-100K_MODEL \
  --compression_type MODEL \
  --ckpt $CKPT \
  --lam 0.4 \
  --overwrite

python -u $REPO_ROOT/revision_compression_png_crc.py \
  --src_root $TEST_O \
  --dst_root $VARROOT/CRC-VAL-HE-7K_MODEL \
  --compression_type MODEL \
  --ckpt $CKPT \
  --lam 0.4 \
  --overwrite

export TRAIN_C=$VARROOT/NCT-CRC-HE-100K_MODEL
export TEST_C=$VARROOT/CRC-VAL-HE-7K_MODEL

python -u $REPO_ROOT/uni_roi_retrieval_crc_vis.py \
  --train_root $TRAIN_O --test_root $TEST_O \
  --out_dir $RETR_OUT/CRC_MODEL_OO \
  --batch_size 256 --num_workers 8 --topk 5 \
  --vis --vis_n 60 --vis_mode random --vis_seed 0 --tile_size 224 --vis_formats png

# Example: O->C
python -u $REPO_ROOT/uni_roi_retrieval_crc_vis.py \
  --train_root $TRAIN_O --test_root $TEST_C \
  --out_dir $RETR_OUT/CRC_MODEL_case2 \
  --batch_size 256 --num_workers 8 --topk 5 \
  --vis --vis_n 60 --vis_mode random --vis_seed 0 --tile_size 224 --vis_formats png
```

### 4.4 Patch classification (Patch-level)

This experiment is on BACH patches at `40x` magnification and `512x512` resolution, using `resnet18`, with an `O->O` training/evaluation path.

If you want to switch setup:
- dataset: change `--task` and `--sample_dir`
- magnification/resolution: point `--sample_dir` to the corresponding patch directory
- classifier backbone: change `--model`
- O/C protocol: keep `--sample_dir` as the original dataset root and use `--comp_dir` for the compressed dataset root

Protocol mapping in this script:
- `mode 1`: `O->O`
- `mode 2`: `O->C`
- `mode 3`: `C->O`
- `mode 4`: `C->C`

Directory usage in this script:
- `--sample_dir`: original root containing `train/val/test`
- `--comp_dir`: compressed root containing `train/val/test`
- `--save_dir`: parent output directory only; the script appends `task_model_timestamp_modeX` automatically

```bash
python -u $REPO_ROOT/compression_png_2.py \
  --data_dir /path/to/BACH_WSI_28/patches_by_grid_40x_512_resign \
  --ckpt $CKPT \
  --lam 0.4

python $REPO_ROOT/run_patch_classification.py \
  --task bach \
  --model resnet18 \
  --sample_dir /path/to/BACH_WSI_28/patches_by_grid_40x_512_resign \
  --pretrained_dir /path/to/resnet_pretrained \
  --save_dir /path/to/BACH_WSI_28/checkpoints \
  --mode 1 \
  --epochs 50 \
  --batch_size 16

# Example: O->C
python $REPO_ROOT/run_patch_classification.py \
  --task bach \
  --model resnet18 \
  --sample_dir /path/to/BACH_WSI_28/patches_by_grid_40x_512_resign \
  --comp_dir /path/to/BACH_WSI_28/patches_by_grid_40x_512_resign_MODEL_4 \
  --pretrained_dir /path/to/resnet_pretrained \
  --save_dir /path/to/BACH_WSI_28/checkpoints \
  --mode 2 \
  --epochs 50 \
  --batch_size 16
```

### 4.5 Nuclei segmentation (Cell-level)

This section evaluates nuclei segmentation with nnU-Net under two groups:
- Group A: `OO` and `MODEL_OC`
- Group B: `CO` and `CC` (after generating MODEL-compressed datasets)

If you want to switch dataset or split:
- update `--data_dirs` and `--output_base` in `revision_nnunet_compress_png.py`
- update paths inside `revision_run_nnunet_nuclei_OO.sh` and `revision_run_nnunet_nuclei_MODEL.sh`

```bash
echo 'nuclei segmentation | GROUP A: OO (OO + MODEL_OC)'

chmod +x $REPO_ROOT/revision_run_nnunet_nuclei_OO.sh
bash $REPO_ROOT/revision_run_nnunet_nuclei_OO.sh

# O->C reference:
# `revision_run_nnunet_nuclei_OO.sh` already reports MODEL_OC in Group A outputs.
```

```bash
echo 'nuclei segmentation | GROUP B: MODEL compress + MODEL (CO+CC)'

python -u $REPO_ROOT/revision_nnunet_compress_png.py \
  --data_dirs \
    /path/to/nnunet_raw/Dataset057_PanNuke \
    /path/to/nnunet_raw/Dataset058_OtherNucleiSegMerged \
  --output_base /path/to/nnunet_raw \
  --compression_type MODEL \
  --ckpt $CKPT \
  --lam 0.4 \
  --pad_multiple 256 \
  --overwrite \
  --pan_model_id 825 --other_model_id 835

chmod +x $REPO_ROOT/revision_run_nnunet_nuclei_MODEL.sh
bash $REPO_ROOT/revision_run_nnunet_nuclei_MODEL.sh
```

## 5. Citation

If you use this project in academic work, please cite:

```bibtex
@article{LI2026104018,
title = {A content-aware variable-rate framework for pathology learned image compression (PathoLIC)},
journal = {Medical Image Analysis},
volume = {111},
pages = {104018},
year = {2026},
issn = {1361-8415},
doi = {https://doi.org/10.1016/j.media.2026.104018},
url = {https://www.sciencedirect.com/science/article/pii/S1361841526000873},
author = {Weiqi Li and Yonghao Li and Haoyuan Chen and Long Yang and Lin Wu and Zhenhui Li and Jing Ke and Dinggang Shen},
}
```

## 6. Contact
For questions, bug reports, or collaboration, please contact:

- `liwq2024@shanghaitech.edu.cn`
- or open an issue in this GitHub repository
