# COCO Image Captioning with ResNet-18 and LSTM

> PyTorch-based image captioning pipeline for MS COCO with notebook-driven training, greedy inference, and optional validation scoring.

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](#)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](#)
[![Dataset](https://img.shields.io/badge/Dataset-MS%20COCO-green.svg)](#)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)](#)

## Overview

This project implements an end-to-end image captioning system that maps input images to natural-language descriptions. The model uses a pretrained ResNet-18 encoder to extract visual features, projects those features into a 512-dimensional embedding space, and feeds them into a single-layer LSTM decoder that predicts caption tokens one step at a time.

The repository follows the original notebook workflow of the project: dataset exploration, preprocessing, architecture setup, training, inference, and optional validation. Reusable PyTorch components live in the Python modules, while the completed notebooks and HTML exports document the final training run, inference examples, and validation metrics. Saved notebook output also shows successful execution on Apple Silicon using PyTorch MPS.

## Key Features

### Core Capabilities
- **CNN-LSTM captioning pipeline**: Combines a frozen pretrained ResNet-18 backbone with a trainable embedding layer and LSTM decoder.
- **Notebook-first workflow**: Walks through the full project from COCO dataset inspection to training and qualitative inference.
- **Validation caption export**: Includes a dedicated validation loader and caption generation utility for COCO-style evaluation.

### Practical Highlights
- **Device-aware execution**: Training and inference notebooks select CUDA, MPS, or CPU depending on availability.
- **Portfolio-ready artifacts**: Tracked HTML notebook exports make it easy to review completed outputs without rerunning the project.

## Problem Statement

Automatically describing an image with a fluent caption requires both visual understanding and sequential language modeling. This project targets that multimodal problem by training a neural model to recognize objects and scene context from COCO images and translate them into short captions.

## Objectives

- Build a working image captioning model using a pretrained CNN encoder and an RNN decoder.
- Train the model on the MS COCO captioning data and inspect learning behavior through notebook outputs.
- Generate captions for unseen test images and optionally score validation predictions with captioning metrics.

## Results

Saved notebook output from the completed validation pass reports the following metrics:

| Metric | Value |
|--------|-------|
| BLEU-1 | 0.625 |
| BLEU-2 | 0.439 |
| BLEU-3 | 0.298 |
| BLEU-4 | 0.204 |
| ROUGE-L | 0.457 |
| CIDEr | 0.600 |

Interpretation:
- Best configuration: **ResNet-18 encoder + single-layer LSTM decoder, 512-d embeddings, `vocab_threshold=6`, Adam optimizer**
- Main takeaway: **The model learns useful object and scene associations and can produce recognizable captions on held-out images**
- Limitation: **Current greedy decoding and caption cleanup still leave repeated `<end>` tokens and occasional grammatical errors**

## Demo / Outputs

- Notebook walkthrough: `0_Dataset.ipynb`, `1_Preliminaries.ipynb`, `2_Training.ipynb`, `3_Inference.ipynb`
- HTML exports: `2_Training.html`, `3_Inference.html`
- Vocabulary artifact: `vocab.pkl`
- Example generated captions from saved inference output:
  - `a bunch of flowers in a vase on a table .`
  - `a giraffe standing in a field with a tree in the background .`
  - `a man is standing in front of a elephant .`

## Tech Stack

**Languages & Tools**
- Python 3.13
- Jupyter Notebook
- Git, GitHub

**Libraries / Frameworks**
- PyTorch
- torchvision
- NumPy
- matplotlib
- NLTK
- pycocotools
- Pillow
- tqdm

## Project Structure

```text
CocoImageCaptioning/
├── README.md
├── 0_Dataset.ipynb
├── 1_Preliminaries.ipynb
├── 2_Training.ipynb
├── 2_Training.html
├── 3_Inference.ipynb
├── 3_Inference.html
├── 4_Zip Your Project Files and Submit.ipynb
├── data_loader.py
├── data_loader_val.py
├── model.py
├── vocabulary.py
├── vocab.pkl
└── images/
    ├── coco-examples.jpg
    ├── decoder.png
    ├── download_ex.png
    ├── encoder-decoder.png
    └── encoder.png
```

## File Guide

| File / Folder | Purpose |
|---------------|---------|
| `0_Dataset.ipynb` | Explores the COCO dataset and API setup |
| `1_Preliminaries.ipynb` | Introduces the data loader, encoder, and decoder interfaces |
| `2_Training.ipynb` | Defines hyperparameters, trains the model, and records validation output |
| `3_Inference.ipynb` | Loads trained weights and generates captions for test images |
| `model.py` | Implements the `EncoderCNN` and `DecoderRNN` modules |
| `data_loader.py` | Builds training and test data loaders and handles vocabulary creation |
| `data_loader_val.py` | Adds validation-set loading and caption export utilities |
| `vocabulary.py` | Builds and serializes the caption vocabulary |
| `images/` | Contains architecture and dataset reference figures used in the notebooks |

## Dataset

- **Dataset name:** MS COCO 2014 Captioning
- **Source:** [COCO Dataset](https://cocodataset.org/#download)
- **Task:** Generate natural-language captions from images
- **Splits used in code:** `train2014`, `val2014`, `test2014`
- **Usage note:** The dataset is not stored in this repository due to size. Place the COCO images and annotation files under a local `data/cocoapi/` directory before running the notebooks.

Expected layout:

```text
data/
└── cocoapi/
    ├── annotations/
    │   ├── captions_train2014.json
    │   ├── captions_val2014.json
    │   └── image_info_test2014.json
    └── images/
        ├── train2014/
        ├── val2014/
        └── test2014/
```

## Methodology

1. Load COCO annotations and build a vocabulary from training captions using a frequency threshold.
2. Preprocess images with resize, crop, tensor conversion, and ImageNet normalization.
3. Extract image features with a pretrained ResNet-18 backbone and project them into the caption embedding space.
4. Concatenate the image embedding with token embeddings and train a single-layer LSTM decoder with cross-entropy loss.
5. Generate captions with greedy sampling in inference mode.
6. Optionally export validation captions and score them with COCO captioning metrics.

## Architecture / Pipeline

```text
Input Image -> Preprocessing -> ResNet-18 Encoder -> Linear Projection (512) -> LSTM Decoder -> Vocabulary Logits -> Greedy Caption Generation
```

## Setup

### Prerequisites
- Python 3.13 recommended
- Jupyter Notebook
- MS COCO 2014 image and annotation files
- PyTorch with CUDA, MPS, or CPU support

### Installation

```bash
git clone https://github.com/gour6380/CocoImageCaptioning.git
cd CocoImageCaptioning
pip install torch torchvision numpy matplotlib nltk pycocotools pillow tqdm jupyter
python -c "import nltk; nltk.download('punkt')"
```

## How to Run

1. Download and place the MS COCO 2014 files in the directory layout shown above.
2. Update any environment-specific paths in `2_Training.ipynb` and `3_Inference.ipynb` before running locally.
3. Launch Jupyter:

```bash
jupyter notebook
```

4. Open and run the notebooks in this order:
   - `0_Dataset.ipynb`
   - `1_Preliminaries.ipynb`
   - `2_Training.ipynb`
   - `3_Inference.ipynb`

Notes:
- `2_Training.ipynb` selects the device dynamically and contains the final training configuration used in the saved run.
- `3_Inference.ipynb` expects saved encoder and decoder checkpoints from training before generating captions.
- The current notebook code includes hard-coded local paths from the original working environment, so those paths must be adjusted for a fresh machine.

## Configuration

The final saved training configuration in `2_Training.ipynb` uses:

- `batch_size = 32`
- `vocab_threshold = 6`
- `embed_size = 512`
- `hidden_size = 512`
- `num_epochs = 3`
- `optimizer = Adam(lr=0.001)`
- `accumulation_steps = 4`

## Expected Outcome

After running the project successfully, you should expect:

- A trained captioning model that can generate short descriptions for unseen COCO test images
- Notebook output showing training loss and perplexity trends across epochs
- Optional validation output reporting BLEU, ROUGE-L, and CIDEr scores
- Reloadable encoder/decoder checkpoints produced during training for later inference runs

## Performance / Evaluation

- The saved validation run reports `BLEU-4 = 0.204`, `ROUGE-L = 0.457`, and `CIDEr = 0.600`
- Qualitative outputs show the model often identifies the primary subject of an image correctly
- Caption quality is still limited by greedy decoding and minimal cleanup, which leaves extra `<end>` tokens in some predictions

## Testing / Validation

- `data_loader_val.py` provides a validation data loader and caption export utilities for COCO-format evaluation
- The saved training notebook output includes a completed validation pass and metric summary
- No standalone automated unit test suite is included in this repository

## Example Use Cases

- Generate captions for unseen images in the MS COCO test split
- Study a baseline CNN-LSTM captioning architecture for vision-language tasks
- Extend the project with beam search, attention, or improved post-processing

## Challenges and Learnings

- Biggest challenge: training a captioning model that balances visual feature reuse with enough language-model capacity to produce coherent sentences
- What improved results: freezing most of the encoder while training the decoder and projection layer kept optimization stable
- Key learning: notebook outputs and implementation details need to be cross-checked carefully before documenting a project publicly

## Limitations

- The workflow is notebook-centric and not packaged as standalone training and inference scripts
- Some notebook paths are specific to the original local or Udacity-style environment and need manual adjustment
- Caption post-processing is basic and does not fully remove repeated `<end>` tokens

## Future Improvements

- Add beam search or attention-based decoding
- Refine caption cleanup to stop cleanly at the first end token
- Convert the notebook workflow into reusable scripts with a requirements file and config-driven paths

## Acknowledgements

- [MS COCO](https://cocodataset.org/) for the dataset
- Udacity Computer Vision Nanodegree for the project structure
- "Show and Tell: A Neural Image Caption Generator" for baseline captioning inspiration
- PyTorch and torchvision for the deep learning tooling
