# Binary Car Segmentation on Cityscapes

CPS 4841 / TECH 4982 course project. Every pixel of a street-scene image is labeled **car** or **background**. Three required methods (a small CNN trained from scratch, U-Net with a ResNet-34 encoder, and DeepLabV3 with a MobileNetV3-Large backbone) and one bonus method (a per-pixel Random Forest) are trained and compared on the same data, metrics, and threshold.

## Problem

Binary semantic segmentation of cars in urban street scenes. Driver-assistance and autonomous-driving systems need to know which pixels belong to vehicles. The task is hard mainly because of class imbalance: only about 6% of the pixels are cars, and many cars are small or partly hidden.

## Dataset

- **Source:** Cityscapes fine annotations, downloaded from Kaggle with `kagglehub`: [electraawais/cityscape-dataset](https://www.kaggle.com/datasets/electraawais/cityscape-dataset). Original dataset: [cityscapes-dataset.com](https://www.cityscapes-dataset.com/) (Cordts et al., 2016).
- **Used images:** the 3,475 annotated `train` and `val` images (2048 × 1024 RGB with `gtFine_labelIds.png` masks). The `test` split is not used, because its labels are not public.
- **Binary masks:** label ID 26 (`car`) → 1, every other label → 0. Images are resized to 256 × 512 with bilinear interpolation, masks with nearest-neighbor interpolation.
- **Class imbalance:** 6.12% of the pixels are cars (6.13% after resizing); 164 of the 3,475 images contain no car.
- **Splits (by city, no overlap):**

  | Split | Images | Cities | Car pixels (256 × 512) |
  |---|---|---|---|
  | Training | 2,540 | 15 cities of the official `train` split | 6.30% |
  | Validation | 435 | aachen, jena, weimar (official `train`) | 5.64% |
  | Final evaluation | 500 | official `val`: frankfurt, lindau, munster | 5.71% |

  The Validation split is used for checkpoint selection and the Random Forest's depth search. The Final evaluation split is used only for the final results.

The dataset and the model checkpoints are **not** redistributed in this repository (see the Cityscapes license). The notebooks download the data with `kagglehub`.

## Methods

| # | Method | Notebook | Summary |
|---|---|---|---|
| 1 | Baseline CNN (required) | `02_baseline_cnn.ipynb` | Own design: 3-stage encoder-decoder without skip connections, trained from scratch, 85,937 parameters, Adam lr 1e-3 |
| 2 | U-Net + ResNet-34 (required) | `03_unet_resnet34.ipynb` | `segmentation_models_pytorch` U-Net, ImageNet-pretrained encoder, 24.4 M parameters, Adam lr 1e-4 |
| 3 | DeepLabV3 + MobileNetV3-Large (required) | `04_deeplabv3_mobilenetv3.ipynb` | torchvision DeepLabV3, ImageNet-pretrained backbone only (no Cityscapes weights), 11.0 M parameters, Adam lr 1e-4 |
| 4 | Per-pixel Random Forest (bonus) | `05_random_forest_pixels.ipynb` | scikit-learn, 12 color/gradient/texture/position features, 100,000 + 100,000 balanced training pixels, 50 trees, depth 20 (chosen on Validation) |

Shared settings for methods 1–3: 10 epochs, batch size 8, seed 42, loss = weighted BCE (positive weight 14.87, from the Training split) + Dice loss, best checkpoint by validation Dice, threshold 0.5.

## Evaluation metrics

Dice (primary), IoU (secondary), precision, recall, and pixel accuracy. The metrics are computed once from the TP, FP, TN, and FN pixel counts of the whole split. Pixel accuracy is reported but misleading here: a predictor that never predicts a car already reaches 0.9429 on the Final evaluation split.

## Results

Final evaluation split (500 images, threshold 0.5). Source: saved outputs of notebooks 02–05, compared in `07_comparison_and_analysis.ipynb` (Sections 4 and 11).

| Rank | Method | Dice | IoU | Precision | Recall | Pixel accuracy |
|---|---|---|---|---|---|---|
| 1 | U-Net (ResNet-34) | **0.9245** | **0.8597** | 0.8869 | 0.9655 | 0.9910 |
| 2 | DeepLabV3 (MobileNetV3-Large) | 0.8753 | 0.7782 | 0.8110 | 0.9507 | 0.9845 |
| 3 | Baseline CNN | 0.5733 | 0.4019 | 0.4474 | 0.7979 | 0.9322 |
| 4 | Random Forest (bonus fourth method) | 0.4190 | 0.2650 | 0.2744 | 0.8857 | 0.8597 |
| – | All-background reference (no model) | 0.0000 | 0.0000 | undefined | 0.0000 | 0.9429 |

Efficiency (batch size 1; notebooks 02–05 Section 14/9, compared in notebook 07 Sections 8 and 11):

| Method | Device | Parameters / nodes | Model size | Inference per image | Peak memory | Training |
|---|---|---|---|---|---|---|
| Baseline CNN | Tesla T4 | 85,937 | 0.33 MB | 2.23 ms | 19.1 MB (GPU) | 3.2 min |
| U-Net | Tesla T4 | 24,436,369 | 93.39 MB | 11.42 ms | 144.6 MB (GPU) | 14.3 min |
| DeepLabV3 | Tesla T4 | 11,020,337 | 42.27 MB | 9.87 ms | 64.1 MB (GPU) | 8.9 min |
| Random Forest | CPU, 2 cores | 1,068,942 nodes | 16.83 MB | 399.8 ms (incl. features) | 95.6 MB (CPU) | 0.5 min |

GPU times cover the forward pass only; the Random Forest time includes feature extraction. GPU and CPU numbers are not directly comparable.

## Bonus experiments

| Bonus item | Evidence | Main result |
|---|---|---|
| 5. Robustness test | notebook 07, Section 9 | Gaussian noise σ = 0.15 drops U-Net to 0.0061 Dice and DeepLabV3 to 0.0280, while the baseline keeps 0.2967. Brightness × 0.5 changes the pretrained models by at most 0.0059 Dice but the baseline by −0.2335. |
| 6. Ablation study | notebook 06 | Removing the BCE positive weight (+0.1257 Dice) or the whole BCE term (+0.1134) improved the baseline; removing the Dice term degraded it (−0.1028). |
| 7. Efficiency analysis | notebooks 02–04 Section 14, 05 Section 9, 07 Sections 8 and 11 | U-Net is the most accurate and most expensive; DeepLabV3 has 45% of its parameters but 86% of its inference time. |
| 9. Fourth method | notebooks 05 and 07 Section 11 | The Random Forest ranks fourth (Dice 0.4190). |

## How to run

The notebooks were run on **Google Colab with a GPU runtime (Tesla T4)**, opened from VS Code with the Colab kernel or directly in Colab. Notebook 05 uses only the CPU.

1. **Kaggle access.** `kagglehub` downloads the public dataset. If Colab asks for credentials, add your Kaggle username and API key as Colab secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`), or upload `kaggle.json` to the runtime. Never commit `kaggle.json`.
2. **Google Drive.** Notebooks 02–07 mount Google Drive and use:
   - `MyDrive/cityscapes_cache/`: resized uint8 images and masks with a manifest (about 1.8 GB), built once by notebook 02 and reused by the others.
   - `MyDrive/cityscapes_outputs/<method>/`: checkpoints, per-image results, predicted masks, and results JSON files.
3. **Run the notebooks in this order** (Runtime → Run all). Training is resumable: if Colab disconnects, run all again.

| Order | Notebook | Colab | Needs |
|---|---|---|---|
| 1 | `01_dataset_exploration.ipynb` | [Open in Colab](https://colab.research.google.com/github/CondeJonathan/cityscapes-car-segmentation/blob/main/01_dataset_exploration.ipynb) | – |
| 2 | `02_baseline_cnn.ipynb` | [Open in Colab](https://colab.research.google.com/github/CondeJonathan/cityscapes-car-segmentation/blob/main/02_baseline_cnn.ipynb) | builds the Drive cache |
| 3 | `03_unet_resnet34.ipynb` | [Open in Colab](https://colab.research.google.com/github/CondeJonathan/cityscapes-car-segmentation/blob/main/03_unet_resnet34.ipynb) | cache |
| 4 | `04_deeplabv3_mobilenetv3.ipynb` | [Open in Colab](https://colab.research.google.com/github/CondeJonathan/cityscapes-car-segmentation/blob/main/04_deeplabv3_mobilenetv3.ipynb) | cache |
| 5 | `05_random_forest_pixels.ipynb` | [Open in Colab](https://colab.research.google.com/github/CondeJonathan/cityscapes-car-segmentation/blob/main/05_random_forest_pixels.ipynb) | cache (CPU only) |
| 6 | `06_ablation_baseline.ipynb` | [Open in Colab](https://colab.research.google.com/github/CondeJonathan/cityscapes-car-segmentation/blob/main/06_ablation_baseline.ipynb) | cache, outputs of 02 |
| 7 | `07_comparison_and_analysis.ipynb` | [Open in Colab](https://colab.research.google.com/github/CondeJonathan/cityscapes-car-segmentation/blob/main/07_comparison_and_analysis.ipynb) | cache, outputs of 02–05 |

Package versions are listed in `requirements.txt`. Do not reinstall PyTorch in Colab; the notebooks install only `kagglehub` and `segmentation-models-pytorch` where needed.

All results, tables, and figures are saved in the executed notebook outputs. The result files (`.json`, `.csv`), figures, checkpoints (`*.pt`), Random Forest model (`*.joblib`), predicted masks (`*.npz`), and the cache stay in Google Drive and are not part of this repository; `.gitignore` excludes the large file types.

## Repository structure

```text
01_dataset_exploration.ipynb      dataset download, annotation check, class distribution
02_baseline_cnn.ipynb             method 1 + dataset cache
03_unet_resnet34.ipynb            method 2
04_deeplabv3_mobilenetv3.ipynb    method 3
05_random_forest_pixels.ipynb     bonus fourth method
06_ablation_baseline.ipynb        bonus loss ablation of method 1
07_comparison_and_analysis.ipynb  comparison, failure analysis, efficiency, robustness
results/                          midterm baseline results (JSON)
requirements.txt
```

## Source and AI Disclosure

**Papers and documentation**

| Source | Used for | What was changed or added |
|---|---|---|
| Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding," CVPR 2016; Kaggle copy [electraawais/cityscape-dataset](https://www.kaggle.com/datasets/electraawais/cityscape-dataset) | Data | Binary car masks (label 26), resizing to 256 × 512, own city-based split |
| Ronneberger et al., "U-Net," MICCAI 2015; He et al., "Deep Residual Learning," CVPR 2016 | Method 2 | – |
| [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) | U-Net model (`smp.Unet`) | ImageNet normalization inside the model's forward pass; own training loop, loss, and evaluation |
| Chen et al., "Rethinking Atrous Convolution for Semantic Image Segmentation," 2017; Howard et al., "Searching for MobileNetV3," ICCV 2019 | Method 3 | – |
| [torchvision DeepLabV3](https://docs.pytorch.org/vision/stable/models/deeplabv3.html) | `deeplabv3_mobilenet_v3_large` | Only the ImageNet backbone weights; one output channel; no auxiliary head; normalization inside the model |
| Breiman, "Random Forests," 2001; [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html); [OpenCV](https://docs.opencv.org/4.x/) | Method 4 | Own feature set, balanced pixel sampling, validation depth search |
| PyTorch, NumPy, pandas, Matplotlib, Pillow, kagglehub | Training, data handling, plots | – |

**AI tools**

- **Claude Code (Claude Opus 5.5, Anthropic)** assisted with implementing and debugging the models, dataset preprocessing, checkpoint management, evaluation code, visualizations, the bonus experiments (notebooks 02–07), and the repository documentation. Each AI-generated code cell starts with a disclosure comment (`# AI disclosure: Generated with Claude Code (Claude Opus 5.5).` or `# AI disclosure: Adapted by Claude Code from <notebook>.`).
- **ChatGPT (OpenAI; GPT 6.2)** assisted with interpreting experimental results, reviewing notebook outputs, analyzing failure visualizations, identifying project requirements, and drafting report content.
- **Own work:** selecting the dataset, defining the binary car segmentation problem, choosing the methods and evaluation metrics, reviewing the dataset distribution, running the notebooks on Colab GPUs, reviewing the outputs, and selecting the bonus experiments. All results come from executing the notebooks; none were fabricated or adjusted.

**An AI error and how it was fixed**

In the robustness test (notebook 07, Section 9), the AI-generated Gaussian blur code did not clip the blurred images to [0, 1]. Floating-point rounding gave values slightly above 1, and the input-range check failed with an AssertionError when I ran the notebook in Colab on the real data; the AI's synthetic tests had not shown the problem. Claude Code added `.clamp(0, 1)`, and I re-ran notebook 07 successfully. Details are in the final report (Section 10).
