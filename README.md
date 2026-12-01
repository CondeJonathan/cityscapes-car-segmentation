
# Cityscapes Car Segmentation

## Problem Description

This project focuses on binary car segmentation using the Cityscapes dataset. The goal is to classify each pixel in an urban street image as either a car (1) or background (0).

Three computer vision methods will be implemented and compared to evaluate their segmentation performance.

## Dataset

- Dataset: Cityscapes
- [Dataset Link (Kaggle)](https://www.kaggle.com/datasets/electraawais/cityscape-dataset)
- Total annotated images: 3,475
- Images containing cars: 3,311
- Images without cars: 164

### Pixel Distribution

| Class | Percentage |
|---|---:|
| Car | 6.12% |
| Background | 93.88% |

### Dataset Split

| Split | Images |
|---|---:|
| Training | 2,540 |
| Validation | 435 |
| Final Evaluation | 500 |

Due to the pixel-level class imbalance, Dice score and IoU are used as the primary evaluation metrics.

## Methods

1. CNN Encoder-Decoder (Baseline)
2. U-Net (Planned)
3. DeepLabV3 (Planned)

## Results

The following results were obtained using the internal validation dataset of 435 images.

| Method | Dice | IoU | Precision | Recall | Pixel Accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 66.53% | 49.85% | 51.60% | 93.63% | 94.69% |
| U-Net | Pending | Pending | Pending | Pending | Pending |
| DeepLabV3 | Pending | Pending | Pending | Pending | Pending |
| All-background reference | 0% | 0% | N/A | 0% | 94.36% |

The baseline CNN successfully identified most car pixels but struggled with false-positive predictions. The all-background reference demonstrates why pixel accuracy alone is insufficient for this dataset.

The final evaluation dataset is reserved for the final comparison of all three methods.

## Google Colab Notebooks

| Notebook | Link |
|---|---|
| Dataset Exploration | [Open in Colab](https://colab.research.google.com/github/CondeJonathan/cityscapes-car-segmentation/blob/main/01_dataset_exploration.ipynb) |
| Baseline CNN | [Open in Colab](https://colab.research.google.com/github/CondeJonathan/cityscapes-car-segmentation/blob/main/02_baseline_cnn.ipynb) |
| U-Net | Coming soon |
| DeepLabV3 | Coming soon |

## How to Run

1. Open the corresponding notebook using the Google Colab links above.
2. Select Runtime > Change runtime type and enable a GPU for model training.
3. Run the notebook cells in order.
4. The dataset will be downloaded automatically using KaggleHub.
5. The model notebook will preprocess the dataset, train the model, and display the evaluation results.

The dataset and model checkpoints are not included in the repository due to their size.

## Source and AI Disclosure

### External Sources

- [Cityscapes Dataset](https://www.kaggle.com/datasets/electraawais/cityscape-dataset)

### AI Tools

- ChatGPT (OpenAI): Used to assist with dataset understanding, evaluation metric selection, code review, and project documentation.
- Claude Code (Anthropic): Used to assist with data preprocessing, model implementation, loss functions, evaluation metrics, and the training pipeline.

I reviewed and executed the code, verified the dataset annotations, checked the model outputs, and analyzed the experimental results.

Additional sources and AI assistance will be documented as the project progresses.
