# KAMID: Kernel-Aware Modulation for Image Deblurring

**Yeongjin Jeong** · Gwangju Institute of Science and Technology (GIST) · [Paper (PDF)](KAMID__Kernel_Aware_Modulation_for_Image_Deblurring.pdf)

KAMID estimates five motion blur kernels from paired images. At test time, a ResNet-18 classifier picks a kernel and its orientation for each group of four images. A NAFNet restoration network uses that kernel to adapt its features and restores each image separately.

[![Two examples comparing the blurred input, Wiener filtering, HQS-TV, NAFNet-64, KAMID-64 and KAMID-64 with DIV2K training data](assets/figure4.png)](assets/figure4.pdf)

*Official test images. The top row shows fine parallel lines and the bottom row shows text. Click any figure to open the original PDF.*

[Results](#results) · [Pipeline](#pipeline) · [Setup](#setup) · [Quick start](#quick-start) · [Training](#training) · [Validation](#validation) · [References](#references)

## Results

The paper reports PSNR and SSIM from Codabench on 128 test images. At the same backbone width, KAMID improves PSNR over NAFNet by 0.27 dB at width 32 and 0.20 dB at width 64. The last row combines 750 additional DIV2K images with a longer training schedule.

| Method and configuration | PSNR (dB) ↑ | SSIM ↑ | Params (M) | EMA update |
| --- | ---: | ---: | ---: | ---: |
| [Wiener filtering](config/deblur/baselines/wiener.yaml) | 24.09 | 0.5098 | — | — |
| [HQS-TV](config/deblur/baselines/hqs.yaml) | 27.00 | 0.7043 | — | — |
| [NAFNet-32](config/deblur/ablation/backbone/nafnet_scratch_four_directions.yaml) | 29.78 | 0.8117 | 17.11 | 84,500 |
| [NAFNet-64](config/deblur/ablation/backbone/nafnet_scratch_width64_batch32_four_directions.yaml) | 29.91 | 0.8131 | 67.89 | 61,000 |
| [KAMID-32](config/deblur/ablation/training_scale/div2k_early_stop_d4_four_directions.yaml) | 30.05 | 0.8133 | 17.39 | 100,000 |
| [KAMID-64](config/deblur/ablation/training_scale/width64_d4_batch32_four_directions.yaml) | 30.11 | 0.8144 | 68.23 | 36,500 |
| [KAMID-64 + DIV2K](config/deblur/ablation/training_scale/width64_d4_div2k750_four_directions.yaml) | **30.48** | **0.8232** | 68.23 | 167,500 |

Parameter counts cover the restoration network only. Learned models use four rotations at inference. Both classical methods use 64 pixels of replication padding and a single view.

<details>
<summary>Table 2 · KAMID-32 ablations and checkpoints</summary>

Each row links to its training configuration. The reference uses joint NNLS, L1 + SSIM + FFT, photometric augmentation, synthetic noise, joint rotation and adaptive GT reblurring. HQ reflection is off in the reference. Several panels in Table 2 share this run.

| Change from the reference | PSNR (dB) ↑ | SSIM ↑ | EMA update |
| --- | ---: | ---: | ---: |
| [Reference](config/deblur/kamid_l1_ssim_fft.yaml) | 29.96 | 0.8118 | 62,000 |
| [Joint LS](config/deblur/ablation/kernel/full_ls_gt_adaptive.yaml) | 28.77 | 0.7974 | 57,500 |
| [Average NNLS kernel](config/deblur/ablation/kernel/mean_nnls_gt_adaptive.yaml) | 29.54 | 0.8074 | 89,500 |
| [L1 only](config/deblur/ablation/reconstruction_loss/l1.yaml) | 29.90 | 0.8063 | 95,500 |
| [L1 + SSIM](config/deblur/ablation/reconstruction_loss/l1_ssim.yaml) | 29.85 | 0.8133 | 66,000 |
| [Without synthetic noise](config/deblur/ablation/augmentation/synthetic_noise_off.yaml) | 29.69 | 0.8045 | 99,000 |
| [Without joint rotation](config/deblur/ablation/augmentation/pair_rotation_off.yaml) | 29.74 | 0.8076 | 23,000 |
| [Without photometric augmentation](config/deblur/ablation/augmentation/photometric_off.yaml) | 29.91 | 0.8104 | 50,500 |
| [With HQ reflection](config/deblur/ablation/augmentation/hq_d4_noise_photo.yaml) | 29.98 | 0.8118 | 60,000 |
| [Without GT reblurring](config/deblur/ablation/gt_reblur/no_gt_adaptive.yaml) | 29.95 | 0.8124 | 64,000 |

The ablations use 80 training pairs and select the EMA checkpoint on 20 validation pairs. The table reports scores on the same official test set as Table 1.

</details>

## Pipeline

[![KAMID overview from paired kernel estimation to group classification and per-image restoration](assets/figure1.png)](assets/figure1.pdf)

1. **Estimate the kernel bank.** Fit a gradient-domain FFT estimate to each of the 100 HQ–LQ pairs. Crop to 51 × 51, clip negative coefficients and normalize the sum to one. Flatten and L2-normalize each vector before K-means. The five clusters contain 20 pairs each. Fit a 41 × 41 nonnegative kernel to 16 training pairs per cluster with replication padding, then normalize its sum to one.
2. **Identify the blur.** Stitch the four tiles sharing a filename prefix into a 2 × 2 image in row-major order. The classifier predicts `4 * kernel_id + rotation_id`, where the rotation index corresponds to 0°, 90°, 180° or 270° counterclockwise.
3. **Restore each tile.** A shared MLP maps the rotated kernel to a 32-dimensional vector. This vector controls both adaptive layer normalizations in the first block of each of the four NAFNet encoder stages.

<details>
<summary>Classifier and restoration architecture</summary>

[![ResNet-18 predicts a kernel and orientation from a stitched group](assets/figure2.png)](assets/figure2.pdf)

[![KAMID encoder, kernel embedding and adaptive layer normalization](assets/figure3.png)](assets/figure3.pdf)

</details>

## Setup

Run the commands from the repository root. The experiments used Python 3.12 and CUDA-enabled PyTorch. The package versions are pinned in [requirements.txt](requirements.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Data and weights

The Git repository contains the code, configurations and paper figures. Datasets, model weights, generated kernel banks and experiment outputs are stored separately. Keep the original filenames and group prefixes.

```text
data/GIST_Public_Data/
├── Train/
│   ├── HQ/                 # 100 sharp images
│   └── LQ/                 # 100 paired blurry images
└── Test/LQ/                # 32 groups of four blurry images

results/
├── kernel_estimation/
│   ├── assignments.csv
│   └── kernels/nnls_full_41x41_gamma1_replicate/
│       ├── kernels.npy
│       └── scores.json
├── kernel_classifier/full_replicate_41x41_20class/
│   └── resnet18/original_plus_synthetic/best_c4.pt
└── deblur/ablation/training_scale/
    └── width64_d4_batch32_four_directions/best_div2k.pt
```

The example shows the KAMID-64 checkpoint layout. For other runs, use `experiment.output_dir` in the linked YAML. Keep the original `assignments.csv` with its checkpoints because the classifier checks the file hash. The 32-channel recipes that specify `training.initialization_snapshot` also require `weights/initialization/shared_scratch.pt` for training.

## Quick start

With the test images, matching assignments and checkpoints in place, run KAMID-64 with rotation self-ensemble.

```bash
python test_deblur.py \
  --config config/deblur/ablation/training_scale/width64_d4_batch32_four_directions.yaml \
  --tta
```

For the highest-scoring model, use `width64_d4_div2k750_four_directions.yaml` in the same directory. Table 1 networks load `best_div2k.pt` and Table 2 networks load `best.pt`. The test script writes run metadata under `runs/deblur/` and submission archives under `submission/deblur/`.

The classical baselines need the original training LQ files to check the kernel assignments. They use the NNLS bank and the ResNet-50 `best.pt` specified in their YAML files. Run them without `--tta`.

```bash
python test_deblur.py --config config/deblur/baselines/wiener.yaml
python test_deblur.py --config config/deblur/baselines/hqs.yaml
```

## Training

The restoration models use 256 × 256 patches, an effective batch size of 32 and an EMA decay of 0.999. AdamW follows a cosine schedule from 1e-3 to 1e-7. The width-64 runs accumulate gradients over two batches of 16. KAMID combines L1, SSIM and 0.1 × FFT losses with a gradient-weighted GT reblurring term.

### 1. Estimate blur kernels

```bash
python estimate_kernels.py
```

This creates the cluster assignments, the 80/20 split and the joint NNLS bank under `results/kernel_estimation/`. Use a fresh output directory when recomputing kernels for a new training run.

<details>
<summary>Joint LS comparison</summary>

The validation MSE comparison uses replication padding for both solvers. The saved Table 2 joint LS restoration run used an earlier LS bank with zero padding. The two commands below keep these banks separate.

```bash
python estimate_kernels.py --stage estimate --method ls_full --boundary replicate \
  --output-dir results/kernel_estimation/kernels/ls_full_41x41_gamma1_replicate
python estimate_kernels.py --stage estimate --method ls_full --boundary zero \
  --output-dir results/kernel_estimation/kernels/ls_full_41x41_gamma1
python -m scripts.generate_synthetic --config config/deblur/ablation/kernel/full_ls_gt_adaptive.yaml
```

</details>

### 2. Train the kernel and orientation classifier

```bash
CLS=config/classifier/synthetic_resnet18.yaml
python -m scripts.generate_synthetic --config "$CLS"
python -m scripts.generate_synthetic --config "$CLS" --split val --output-dir data/synthetic/validation
python train_classifier.py --config "$CLS"
```

Each training HQ contributes 19 synthetic pairs alongside its original pair, giving 1,600 examples. The validation pool contains 20 originals and 380 synthetic pairs. The [ResNet-34](config/classifier/synthetic_resnet34.yaml) and [ResNet-50](config/classifier/synthetic_resnet50.yaml) comparisons reuse these splits. The [five-class experiment](config/classifier/synthetic_resnet50_5class.yaml) predicts kernel identity alone.

Several restoration recipes record the ResNet-50 classifier used during development. Train it with `python train_classifier.py --config config/classifier/synthetic_resnet50.yaml` if those weights are unavailable. The main KAMID test command selects ResNet-18 for stitched groups. Use `--classifier-weights` to choose a different compatible checkpoint explicitly.

### 3. Train a restoration model

For the Table 2 reference, generate the full set of kernel and orientation combinations, then train on the 80-pair split.

```bash
REF=config/deblur/kamid_l1_ssim_fft.yaml
python -m scripts.generate_synthetic --config "$REF"
python train_deblur.py --config "$REF"
```

The main comparison reuses the `train_full20` pool generated above and uses all 100 task pairs. Prepare the additional 20 HQ images for online synthesis and reserve 50 of the 800 DIV2K training images for checkpoint selection. Each held-out HQ produces 20 validation pairs.

```bash
SCALE=config/deblur/ablation/training_scale
python -m scripts.generate_synthetic --config "$SCALE/div2k_early_stop_d4_four_directions.yaml" \
  --split val --output-dir data/synthetic/final_val_full20_online
python -m scripts.download_div2k --splits train
python -m scripts.prepare_div2k_hq --input-dir data/DIV2K/DIV2K_train_HR \
  --output-dir data/DIV2K/GIST_style_HQ/train
python -m scripts.generate_synthetic --config "$REF" --div2k-validation \
  --output-dir data/synthetic/div2k_validation_full20
python train_deblur.py --config "$SCALE/width64_d4_batch32_four_directions.yaml"
```

For the extra-data experiment, generate the training manifest from the remaining 750 DIV2K images and use the 200,000-update schedule.

```bash
python -m scripts.generate_synthetic --config config/deblur/data/div2k_train750_online.yaml
python train_deblur.py --config "$SCALE/width64_d4_div2k750_four_directions.yaml"
```

## Validation

```bash
WEIGHTS=results/kernel_classifier/full_replicate_41x41_20class/resnet18/original_plus_synthetic/best_c4.pt
python evaluation_classifier.py --weights "$WEIGHTS" --validation-set original
python evaluation_classifier.py --weights "$WEIGHTS" --validation-set c4
python test_classifier.py --weights "$WEIGHTS" --aggregation stitched
python evaluation_deblur.py --config config/deblur/kamid_l1_ssim_fft.yaml \
  --validation-set original --metric-output float
```

The reference KAMID-32 checkpoint gives **27.7139 dB / 0.8025 SSIM** on the 20 original validation pairs with assigned kernels, floating-point outputs and no self-ensemble. ResNet-18, -34 and -50 each reach 100% on the 20 originals and the 400-image rotation set. Test kernel labels are unavailable.

To check inference reproducibility, compare each PNG hash in the run's `manifest.json` with the corresponding archived submission. With the original weights, all 128 images matched for each of the 17 distinct restoration runs in Tables 1 and 2. Computing the official test scores requires Codabench.

## References

- Chen et al. *Simple Baselines for Image Restoration*. ECCV, 2022.
- He et al. *Deep Residual Learning for Image Recognition*. CVPR, 2016.
- Peebles and Xie. *Scalable Diffusion Models with Transformers*. ICCV, 2023.
- Cho et al. *Rethinking Coarse-to-Fine Approach in Single Image Deblurring*. ICCV, 2021.
- Esser et al. *Taming Transformers for High-Resolution Image Synthesis*. CVPR, 2021.
- Agustsson and Timofte. *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study*. CVPR Workshops, 2017.
