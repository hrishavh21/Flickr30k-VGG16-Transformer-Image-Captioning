# Flickr30k Image Captioning using VGG16 and Transformer

## Overview
An image captioning project that combines a VGG16 CNN encoder with a Transformer decoder to generate natural-language descriptions of images.

## Architecture

### VGG16 Encoder
- Uses pretrained VGG16 CNN features.
- Extracts visual features from images.
- Projects features into a 512-dimensional embedding space.
- Produces 49 visual feature tokens.

### Transformer Decoder
- 3 Transformer decoder layers.
- 8 attention heads.
- Embedding dimension: 512.
- Feed-forward dimension: 2048.

## Dataset
Flickr30k dataset containing images with multiple human-written captions.

The dataset is not included in this repository.

## Technologies
- Python
- PyTorch
- Torchvision
- VGG16
- Transformer
- Multi-Head Attention
- Streamlit
- NLTK
- CUDA

## Evaluation Results

| Metric | Score |
|---|---:|
| BLEU-1 | 0.6271 |
| BLEU-4 | 0.1852 |
| METEOR | 0.3858 |
| CIDEr | 0.3396 |

## Features
- Image feature extraction using VGG16.
- Transformer-based caption generation.
- Multi-head attention.
- Greedy and beam search decoding.
- Image caption evaluation.
- Streamlit interface.
- BLIP captioning comparison.

## Run the Application

Install dependencies:

```bash
pip install -r requirements.txt