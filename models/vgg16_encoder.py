import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights


class VGG16Encoder(nn.Module):

    def __init__(self, embed_dim=512, pretrained=True):
        super().__init__()

        weights = (
            VGG16_Weights.IMAGENET1K_V1
            if pretrained else None
        )

       
        backbone = vgg16(weights=weights)

       
        self.features = backbone.features

        
        for param in self.features.parameters():
            param.requires_grad = True

       
        self.projection = nn.Linear(512, embed_dim)

        self.layer_norm = nn.LayerNorm(embed_dim)

        self.image_position = nn.Parameter(
            torch.zeros(1, 49, embed_dim)
        )

        nn.init.normal_(
            self.image_position,
            mean=0.0,
            std=0.02
        )

    def forward(self, images):

        features = self.features(images)

        
        features = features.flatten(2).transpose(1, 2)

        features = self.projection(features)
        features = self.layer_norm(features)
        features = features + self.image_position

        return features

    def get_trainable_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = VGG16Encoder(embed_dim=512).to(device)

    model.eval()

    dummy_images = torch.randn(
        1, 3, 224, 224
    ).to(device)

    with torch.no_grad():
        output = model(dummy_images)

    trainable_cnn = sum(
        p.numel()
        for p in model.features.parameters()
        if p.requires_grad
    )

    print("Device:", device)
    print("Input shape:", dummy_images.shape)
    print("Output shape:", output.shape)

    print(
        "Total trainable parameters:",
        model.get_trainable_parameters()
    )

    print("Trainable CNN parameters:", trainable_cnn)

    print(
        "All CNN layers trainable:",
        all(p.requires_grad for p in model.features.parameters())
    )

    print(
        "Original classifier included:",
        hasattr(model, "classifier")
    )
