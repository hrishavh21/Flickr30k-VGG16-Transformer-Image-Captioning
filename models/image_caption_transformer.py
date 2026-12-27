import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.vgg16_encoder import VGG16Encoder
from models.transformer_decoder import TransformerDecoder


class ImageCaptionTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=512,
        num_heads=8,
        num_layers=3,
        feedforward_dim=2048,
        dropout=0.1,
        max_length=30,
        pad_idx=0,
        pretrained=True
    ):
        super().__init__()

        # 1. VGG16 CNN encoder
        self.encoder = VGG16Encoder(
            embed_dim=embed_dim,
            pretrained=pretrained
        )

        # 2. Transformer decoder
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
            max_length=max_length,
            pad_idx=pad_idx
        )

    def forward(self, images, captions):

        # Extract visual features from images
        image_features = self.encoder(images)

        # Generate vocabulary predictions
        predictions = self.decoder(
            captions,
            image_features
        )

        return predictions


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    vocab_size = 18496

    model = ImageCaptionTransformer(
        vocab_size=vocab_size,
        embed_dim=512,
        num_heads=8,
        num_layers=3,
        feedforward_dim=2048,
        dropout=0.1,
        max_length=30,
        pad_idx=0,
        pretrained=True
    ).to(device)

    # Test input
    dummy_images = torch.randn(
        1, 3, 224, 224,
        device=device
    )

    dummy_captions = torch.randint(
        1,
        vocab_size,
        (1, 10),
        device=device
    )

    model.eval()

    with torch.no_grad():
        predictions = model(
            dummy_images,
            dummy_captions
        )

    print("Device:", device)
    print("Image input shape:", dummy_images.shape)
    print("Caption input shape:", dummy_captions.shape)
    print("Prediction output shape:", predictions.shape)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)

    print(
        "All VGG16 convolutional layers trainable:",
        all(
            p.requires_grad
            for p in model.encoder.features.parameters()
        )
    )
