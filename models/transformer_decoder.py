
import torch
import torch.nn as nn
import math


class TransformerDecoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=512,
        num_heads=8,
        num_layers=3,
        feedforward_dim=2048,
        dropout=0.1,
        max_length=30,
        pad_idx=0
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.max_length = max_length
        self.pad_idx = pad_idx

       
        self.word_embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx
        )

        
        self.position_embedding = nn.Embedding(
            max_length,
            embed_dim
        )

        
        self.dropout = nn.Dropout(dropout)

        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )

        
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )

       
        self.layer_norm = nn.LayerNorm(embed_dim)

        
        self.output_layer = nn.Linear(
            embed_dim,
            vocab_size
        )

    def generate_causal_mask(self, sequence_length, device):

        mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        return mask

    def forward(self, captions, image_features):

        batch_size, sequence_length = captions.shape

        
        word_embeddings = self.word_embedding(captions)

       
        positions = torch.arange(
            sequence_length,
            device=captions.device
        ).unsqueeze(0)

        position_embeddings = self.position_embedding(positions)

        
        target = word_embeddings * math.sqrt(self.embed_dim)
        target = target + position_embeddings
        target = self.dropout(target)

       
        causal_mask = self.generate_causal_mask(
            sequence_length,
            captions.device
        )

        
        padding_mask = captions.eq(self.pad_idx)

        
        output = self.transformer_decoder(
            tgt=target,
            memory=image_features,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask
        )

        output = self.layer_norm(output)

        
        logits = self.output_layer(output)

        return logits


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    vocab_size = 18496
    batch_size = 2
    sequence_length = 10

    model = TransformerDecoder(
        vocab_size=vocab_size,
        embed_dim=512,
        num_heads=8,
        num_layers=3,
        feedforward_dim=2048,
        dropout=0.1,
        max_length=30,
        pad_idx=0
    ).to(device)

    dummy_captions = torch.randint(
        1,
        vocab_size,
        (batch_size, sequence_length),
        device=device
    )

    dummy_image_features = torch.randn(
        batch_size,
        49,
        512,
        device=device
    )

    model.eval()

    with torch.no_grad():
        output = model(
            dummy_captions,
            dummy_image_features
        )

    print("Device:", device)
    print("Caption input shape:", dummy_captions.shape)
    print("Image feature shape:", dummy_image_features.shape)
    print("Output shape:", output.shape)
    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )
