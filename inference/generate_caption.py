import sys
import json
import argparse
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from torchvision import transforms

# Project configuration
from config import (
    DEVICE,
    IMAGE_SIZE,
    EMBED_DIM,
    NUM_HEADS,
    NUM_DECODER_LAYERS,
    FEEDFORWARD_DIM,
    DROPOUT,
    MAX_LENGTH,
    BEST_CHECKPOINT,
    VOCAB_PATH,
)

# Combined model
from models.image_caption_transformer import ImageCaptionTransformer


# --------------------------------------------------
# 1. Load vocabulary
# --------------------------------------------------

def load_vocabulary():

    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    word_to_index = vocabulary["word_to_index"]

    # Create reverse mapping
    index_to_word = {
        index: word
        for word, index in word_to_index.items()
    }

    return word_to_index, index_to_word


# --------------------------------------------------
# 2. Load trained model
# --------------------------------------------------

def load_model(vocab_size):

    model = ImageCaptionTransformer(
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_DECODER_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        dropout=DROPOUT,
        max_length=MAX_LENGTH,
        pad_idx=0,
        pretrained=False
    ).to(DEVICE)

    checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    print("Loaded checkpoint:", BEST_CHECKPOINT.name)
    print("Best epoch:", checkpoint["epoch"])
    print("Validation loss:", checkpoint["val_loss"])

    return model


# --------------------------------------------------
# 3. Image preprocessing
# --------------------------------------------------

def preprocess_image(image_path):

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image = Image.open(image_path).convert("RGB")

    image = transform(image).unsqueeze(0)

    return image.to(DEVICE)


# --------------------------------------------------
# 4. Generate caption
# --------------------------------------------------

def generate_caption(model, image, index_to_word):

    start_token = 2
    end_token = 3

    generated_tokens = torch.tensor(
        [[start_token]],
        dtype=torch.long,
        device=DEVICE
    )

    with torch.no_grad():

        # Extract image features only once
        image_features = model.encoder(image)

        for _ in range(MAX_LENGTH - 1):

            # Predict next token
            logits = model.decoder(
                generated_tokens,
                image_features
            )

            next_token_logits = logits[:, -1, :]

            # Greedy decoding
            predicted_id = next_token_logits.argmax(dim=-1).item()

            if predicted_id == end_token:
                break

            generated_tokens = torch.cat(
                [
                    generated_tokens,
                    torch.tensor(
                        [[predicted_id]],
                        dtype=torch.long,
                        device=DEVICE
                    )
                ],
                dim=1
            )

    # Convert token IDs into words
    caption_words = []

    for token_id in generated_tokens[0].tolist()[1:]:

        word = index_to_word.get(token_id, "<unk>")

        if word not in ["<pad>", "<unk>", "startseq", "endseq"]:
            caption_words.append(word)

    caption = " ".join(caption_words)

    return caption


# --------------------------------------------------
# 5. Main function
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Generate image captions using VGG16 + Transformer"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Load vocabulary
    word_to_index, index_to_word = load_vocabulary()

    vocab_size = len(word_to_index)

    # Load model
    model = load_model(vocab_size)

    # Preprocess image
    image = preprocess_image(image_path)

    # Generate caption
    caption = generate_caption(
        model,
        image,
        index_to_word
    )

    print("\nGenerated Caption:")
    print(caption)


if __name__ == "__main__":
    main()


def generate_captions_batch(model, images, index_to_word):

    start_token = 2
    end_token = 3

    batch_size = images.size(0)

    generated_tokens = torch.full(
        (batch_size, 1),
        start_token,
        dtype=torch.long,
        device=DEVICE
    )

    finished = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=DEVICE
    )

    with torch.inference_mode():

        # Extract features for all images together
        image_features = model.encoder(images)

        for _ in range(MAX_LENGTH - 1):

            # Predict next token for every image
            logits = model.decoder(
                generated_tokens,
                image_features
            )

            next_token_logits = logits[:, -1, :]

            # Greedy decoding for the complete batch
            predicted_ids = next_token_logits.argmax(dim=-1)

            # Keep finished sequences at the end token
            predicted_ids = predicted_ids.masked_fill(
                finished, end_token
            )

            generated_tokens = torch.cat(
                [generated_tokens, predicted_ids.unsqueeze(1)],
                dim=1
            )

            finished |= predicted_ids.eq(end_token)

            if finished.all():
                break

    # Convert each sequence into a caption
    captions = []

    for sequence in generated_tokens.tolist():

        caption_words = []

        for token_id in sequence[1:]:

            if token_id == end_token:
                break

            word = index_to_word.get(token_id, "<unk>")

            if word not in ["<pad>", "<unk>", "startseq", "endseq"]:
                caption_words.append(word)

        captions.append(" ".join(caption_words))

    return captions


def generate_caption_beam_search(
    model,
    image,
    index_to_word,
    beam_width=3
):
    start_token = 2
    end_token = 3

    # Each beam contains:
    # (generated token sequence, cumulative log probability)
    beams = [
        ([start_token], 0.0, False)
    ]

    with torch.no_grad():

        # Extract image features only once
        image_features = model.encoder(image)

        for _ in range(MAX_LENGTH - 1):

            candidates = []

            for tokens, score, finished in beams:

                # Keep completed sequences unchanged
                if finished:
                    candidates.append(
                        (tokens, score, True)
                    )
                    continue

                generated_tokens = torch.tensor(
                    [tokens],
                    dtype=torch.long,
                    device=DEVICE
                )

                logits = model.decoder(
                    generated_tokens,
                    image_features
                )

                next_token_logits = logits[:, -1, :]

                # Convert logits into log probabilities
                log_probs = torch.log_softmax(
                    next_token_logits,
                    dim=-1
                )

                # Get the best possible next tokens
                top_log_probs, top_ids = torch.topk(
                    log_probs,
                    beam_width,
                    dim=-1
                )

                for log_prob, token_id in zip(
                    top_log_probs[0],
                    top_ids[0]
                ):

                    token_id = token_id.item()

                    new_tokens = tokens + [token_id]

                    new_score = score + log_prob.item()

                    candidates.append(
                        (
                            new_tokens,
                            new_score,
                            token_id == end_token
                        )
                    )

            # Keep the best beam_width candidates
            candidates.sort(
                key=lambda x: x[1],
                reverse=True
            )

            beams = candidates[:beam_width]

            # Stop when all retained beams are completed
            if all(beam[2] for beam in beams):
                break

    # Select the highest-scoring sequence
    best_tokens = beams[0][0]

    caption_words = []

    for token_id in best_tokens[1:]:

        if token_id == end_token:
            break

        word = index_to_word.get(token_id, "<unk>")

        if word not in [
            "<pad>",
            "<unk>",
            "startseq",
            "endseq"
        ]:
            caption_words.append(word)

    return " ".join(caption_words)


def generate_caption_beam_search_length_norm(
    model,
    image,
    index_to_word,
    beam_width=5,
    alpha=0.7
):
    """
    Generate a caption using Beam Search with
    length normalization.

    alpha controls the length penalty.
    """

    start_token = 2
    end_token = 3

    beams = [
        ([start_token], 0.0, False)
    ]

    def length_penalty(length):
        return ((5 + length) / 6) ** alpha

    def normalized_score(tokens, score):
        # Exclude the start token from sequence length
        length = max(1, len(tokens) - 1)

        return score / length_penalty(length)

    with torch.no_grad():

        # Extract image features only once
        image_features = model.encoder(image)

        for _ in range(MAX_LENGTH - 1):

            candidates = []

            for tokens, score, finished in beams:

                if finished:
                    candidates.append(
                        (tokens, score, True)
                    )
                    continue

                generated_tokens = torch.tensor(
                    [tokens],
                    dtype=torch.long,
                    device=DEVICE
                )

                logits = model.decoder(
                    generated_tokens,
                    image_features
                )

                next_token_logits = logits[:, -1, :]

                log_probs = torch.log_softmax(
                    next_token_logits,
                    dim=-1
                )

                top_log_probs, top_ids = torch.topk(
                    log_probs,
                    beam_width,
                    dim=-1
                )

                for log_prob, token_id in zip(
                    top_log_probs[0],
                    top_ids[0]
                ):

                    token_id = token_id.item()

                    new_tokens = tokens + [token_id]

                    new_score = score + log_prob.item()

                    candidates.append(
                        (
                            new_tokens,
                            new_score,
                            token_id == end_token
                        )
                    )

            # Rank candidates using normalized scores
            candidates.sort(
                key=lambda x: normalized_score(
                    x[0], x[1]
                ),
                reverse=True
            )

            beams = candidates[:beam_width]

            if all(beam[2] for beam in beams):
                break

    # Select the best normalized sequence
    best_tokens = max(
        beams,
        key=lambda x: normalized_score(
            x[0], x[1]
        )
    )[0]

    caption_words = []

    for token_id in best_tokens[1:]:

        if token_id == end_token:
            break

        word = index_to_word.get(token_id, "<unk>")

        if word not in [
            "<pad>",
            "<unk>",
            "startseq",
            "endseq"
        ]:
            caption_words.append(word)

    return " ".join(caption_words)
