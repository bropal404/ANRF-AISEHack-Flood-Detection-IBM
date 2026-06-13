# ANRF AISEHack Theme 1 : Flood Detection (IBM)
![alt text](images/image-2.png)




Multi-phase geospatial segmentation using SAR + multispectral satellite imagery. Built for the ANRF AISEHack competition using Prithvi-aligned 6-channel GeoTIFF inputs.

---

## Input

6-channel 512×512 GeoTIFFs:

| Index | Channel |
|-------|---------|
| 0 | SAR HH |
| 1 | SAR HV |
| 2 | Green |
| 3 | Red |
| 4 | NIR |
| 5 | SWIR |

Normalization constants derived from training set EDA.

---

## Phase 1 : Binary Segmentation

**Task:** Flood vs. no-flood pixel classification.

### Architecture

- **Encoder:** ResNet50 (ImageNet pretrained), first conv extended from 3→4 channels for optical input; extra channel initialized as mean of original 3.
- **Decoder:** UNet-style with skip connections at /4, /8, /16, /32 strides (256→2048 channels).
- **Attention:** CBAM-style channel + spatial attention in decoder.
- **SAR Branch:** Separate lightweight encoder for HH/HV, fused with optical features in decoder.

### Loss

```
0.3 × Focal(α=0.25, γ=2.0) + 0.7 × Dice
```

Focal handles class imbalance (~34% flood pixels); Dice directly optimizes IoU.

### Training

| Param | Value |
|-------|-------|
| Image size | 512×512 |
| Batch size | 4 |
| Epochs | 60 |
| LR | 1e-4 |
| Weight decay | 0.05 |
| Early stop patience | 18 |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |

### Augmentation

Full D4 symmetry group (all 8 spatial transforms) + hflip, vflip, rot90, transpose, shift-scale-rotate (±6.25% / ±15% / ±45°), elastic transform, grid distortion, coarse dropout.

### Notes

- RLE encoding uses `order="F"` (column-major) : required by IBM's eval helper.
- Submission CSV: lowercase `id` column.
- No external pip installs; Kaggle pre-installed packages only.
- Hardware: Kaggle Tesla T4 (15.6 GB).

---

## Phase 2 : 3-Class Segmentation

**Task:** Distinguish flood, pre-existing water bodies, and non-flood.

| Class | Label |
|-------|-------|
| 0 | No Flood |
| 1 | Flood |
| 2 | Water Body |

### Architecture

Same backbone as Phase 1, with:

- **Attention Gates** at each decoder skip connection (suppress irrelevant activations before fusion).
- **Differential LR:** lower rate on pretrained encoder, higher on decoder + attention gates.

### Loss

```
Focal(per-class α=[0.10, 0.75, 0.15], γ=3.0) + Dice
```

Class weights: `[1.0, 6.0, 1.5]`. Label smoothing: 0.05.

### Training

| Param | Value |
|-------|-------|
| Image size | 512×512 |
| Batch size | 4 (effective 32 via grad accum ×8) |
| Epochs | 150 |
| LR (backbone) | 5e-5 |
| LR (decoder) | 2e-4 |
| Weight decay | 0.01 |
| Warmup | 3 epochs |
| Early stop patience | 20 |
| Dropout | 0.1 |
| Scheduler | Cosine warmup → CosineAnnealingLR |

Experiment tracking via W&B (`aisehack-phase2-flood`, entity: `bropal-iiit-hyderabad`).

Hardware: Kaggle Tesla T4 (15.6 GB).

### Phase 1 → Phase 2 Δ

| Aspect | Phase 1 | Phase 2 |
|--------|---------|---------|
| Classes | 2 | 3 |
| Max epochs | 60 | 150 |
| LR schedule | Single | Differential (backbone vs decoder) |
| Weight decay | 0.05 | 0.01 |
| Dropout | Higher | 0.1 |
| Focal γ | 2.0 | 3.0 |
| Grad accumulation | : | ×8 |
| Tracking | : | W&B |

---

## Repository Structure

```
data/
  image/           # Training images (6-channel GeoTIFF)
  label/           # Training labels (GeoTIFF)
  prediction/
    image/         # Test images
  split/           # Train/val/test split files
```

All outputs written to `/kaggle/working`.




### Phase 1 : Binary Flood Detection

In India, approximately 44% of the population lives in flood-prone regions. Floods cause widespread loss of life, displacement of millions, and destruction of crops and infrastructure. Timely and accurate flood detection is critical for disaster management and response planning.

Key challenges include limited ground-truth data, persistent cloud cover during the monsoon season, and difficulty distinguishing permanent water bodies from actual floodwater. This phase introduces geospatial foundation models fine-tuned with Indian satellite observations : both multispectral and SAR : alongside limited ground-truth data, to automate flood detection and localization.

**Task:** Binary segmentation : flood vs. no-flood.

### Phase 2 : 3-Class Flood Segmentation (Finale)

Building on Phase 1, Phase 2 advances to a more realistic and fine-grained setting. Rather than treating all water pixels as flood, the task requires distinguishing between actual flood inundation and pre-existing water bodies via a 3-class segmentation framework:

- Class 0 : No Flood
- Class 1 : Flood
- Class 2 : Water Body

This granularity reflects real-world conditions more accurately and enables more precise flood mapping for disaster response and planning.

**Start date:** April 1, 2026

---

## Notebook 1 : Phase 1: Binary Flood Detection (`v3 Maximum Score`)

### Objective

Binary segmentation of flood vs. non-flood pixels using a 6-channel SAR and multispectral satellite image stack.

### Input Data

6-channel GeoTIFF images with the following channel layout:

| Index | Channel |
|-------|---------|
| 0 | SAR HH |
| 1 | SAR HV |
| 2 | Green (optical) |
| 3 | Red (optical) |
| 4 | NIR (optical) |
| 5 | SWIR (optical) |

Image size: 512 x 512 pixels. Normalization constants derived from EDA on the training set.

### Architecture

**Encoder:** ResNet50 (pretrained on ImageNet), adapted for 4-channel optical input. The first convolution layer is extended from 3 to 4 channels, with the additional channel initialized from the mean of the original 3 channels.

**Decoder:** UNet-style decoder with skip connections from ResNet encoder stages (feature map channels: 256, 512, 1024, 2048 at strides /4, /8, /16, /32).

**Attention:** Channel Attention (CBAM-style) and Spatial Attention modules applied in the decoder.

**SAR Branch:** Separate lightweight encoder for the 2 SAR channels, fused with optical features in the decoder.


![alt text](images/image-1.png)

### Loss Function

Combined loss: `0.3 x Focal Loss + 0.7 x Dice Loss`

- Focal Loss (alpha=0.25, gamma=2.0) handles class imbalance (~34% flood pixels).
- Dice Loss directly optimizes IoU.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Image size | 512 x 512 |
| Batch size | 4 |
| Max epochs | 60 |
| Learning rate | 1e-4 |
| Weight decay | 0.05 |
| Early stopping patience | 18 |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |

### Augmentation Strategy

Full D4 symmetry group (all 8 spatial symmetries) plus additional transforms: horizontal/vertical flip, random 90-degree rotation, transpose, shift-scale-rotate (±6.25% shift, ±15% scale, ±45° rotation), elastic transform, grid distortion, and coarse dropout.

### Hardware

Tesla T4 GPU (15.6 GB VRAM) on Kaggle.

### Key Fixes Applied

- RLE encoding uses `order="F"` (column-major) to match IBM's official evaluation helper.
- Submission CSV uses lowercase `id` column.
- Focal + Dice loss replaces CE + Dice for better handling of imbalanced classes.
- No external pip installs : uses pre-installed Kaggle packages only.



---

## Notebook 2 : Phase 2: 3-Class Segmentation (Finale)

### Objective

3-class semantic segmentation distinguishing no-flood, flood, and pre-existing water bodies from the same 6-channel satellite input.

### Architecture

**Encoder:** ResNet50 backbone with differential learning rates : lower rate for the pretrained encoder, higher rate for the randomly initialized decoder and attention gates.

**Decoder:** UNet decoder with Attention Gates at each skip connection to suppress irrelevant activations before feature fusion.

**Attention:** CBAM-style channel and spatial attention in the decoder path.

**Multi-modal fusion:** SAR channels (HH, HV) and optical channels (Green, Red, NIR, SWIR) processed via separate branches and fused in the decoder.

**Output:** 3-class logits over 512 x 512 spatial resolution.
![alt text](images/image.png)
### Loss Function

Combined loss: `Focal Loss + Dice Loss`

- Focal Loss with per-class alpha weights: [0.10, 0.75, 0.15] for [No Flood, Flood, Water Body].
- Focal gamma: 3.0 (stronger focus on hard examples versus Phase 1).
- Class weights: [1.0, 6.0, 1.5] : flood class heavily upweighted.
- Label smoothing: 0.05.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Image size | 512 x 512 |
| Batch size | 4 (effective 32 via gradient accumulation x8) |
| Max epochs | 150 |
| LR (backbone) | 5e-5 |
| LR (decoder) | 2e-4 |
| Weight decay | 0.01 |
| Warmup epochs | 3 |
| Early stopping patience | 20 |
| Dropout | 0.1 |
| Scheduler | Cosine warmup + CosineAnnealingLR |

### Augmentation Strategy

Same D4 symmetry group augmentations as Phase 1, retained for Phase 2.

### Experiment Tracking

Weights & Biases (W&B) integration via Kaggle Secrets for live training curves, metric logging, and model checkpointing. Project: `aisehack-phase2-flood`, entity: `bropal-iiit-hyderabad`.

### Changes from Phase 1

| Aspect | Phase 1 | Phase 2 |
|--------|---------|---------|
| Classes | 2 (binary) | 3 (no flood / flood / water body) |
| Max epochs | 60 | 150 |
| LR schedule | Single LR | Differential LR (backbone vs decoder) |
| Weight decay | 0.05 | 0.01 (reduced : over-regularization observed) |
| Dropout | Higher | 0.1 (reduced) |
| Focal gamma | 2.0 | 3.0 |
| Gradient accumulation | No | Yes (x8, effective batch = 32) |
| Experiment tracking | None | W&B |

### Hardware

Tesla T4 GPU (15.6 GB VRAM) on Kaggle.

---

## Repository Structure

```
data/
  image/          # Training images (6-channel GeoTIFF)
  label/          # Training labels (GeoTIFF)
  prediction/
    image/        # Test images for inference
  split/          # Train/val/test split text files
```

All outputs saved to `/kaggle/working`.
