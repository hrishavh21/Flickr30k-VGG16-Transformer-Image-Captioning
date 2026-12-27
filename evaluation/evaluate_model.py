import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import torch
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from pycocoevalcap.cider.cider import Cider

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEVICE, DATASET_DIR, TEST_JSON

from inference.generate_caption import (
    load_vocabulary,
    load_model,
    preprocess_image,
    generate_caption,
    generate_captions_batch
)

# Evaluation batch size
EVAL_BATCH_SIZE = 8


print("Evaluation script imports loaded successfully.")
print("Device:", DEVICE)
print("Dataset:", DATASET_DIR)
def load_test_data():

    print("\nLoading test dataset...")

    with open(TEST_JSON, "r", encoding="utf-8") as file:
        records = json.load(file)

    # Group five captions belonging to the same image
    image_references = defaultdict(list)

    for record in records:
        image_references[record["image"]].append(record["tokens"])

    print("Total caption records:", len(records))
    print("Total unique images:", len(image_references))

    return image_references

def decode_reference(tokens, index_to_word):

    words = []

    for token_id in tokens:

        word = index_to_word.get(token_id, "<unk>")

        if word == "endseq":
            break

        if word not in ["<pad>", "<unk>", "startseq"]:
            words.append(word)

    return words

def generate_test_predictions(image_references, index_to_word, limit=None):

    print("\nLoading trained model...")

    model = load_model(len(index_to_word))
    model.eval()

    references = {}
    predictions = {}

    total_images = len(image_references)

    if limit is not None:
        total_images = min(limit, total_images)

    # Select the images to evaluate
    selected_items = list(image_references.items())[:total_images]

    print("\nGenerating captions using batch inference...")
    print("Images to evaluate:", total_images)
    print("Batch size:", EVAL_BATCH_SIZE)

    # Process images in batches
    for start in range(0, total_images, EVAL_BATCH_SIZE):

        batch_items = selected_items[
            start : start + EVAL_BATCH_SIZE
        ]

        batch_images = []

        # Load and preprocess images
        for image_name, caption_tokens in batch_items:

            image_path = DATASET_DIR / "images" / image_name

            image = preprocess_image(image_path)

            # Ensure image has a batch dimension
            if image.dim() == 3:
                image = image.unsqueeze(0)

            batch_images.append(image)

        # Combine images into one batch
        images = torch.cat(batch_images, dim=0).to(DEVICE)

        # Generate captions for the entire batch
        generated_captions = generate_captions_batch(
            model,
            images,
            index_to_word
        )

        # Store predictions and references
        for (image_name, caption_tokens), generated_caption in zip(
            batch_items, generated_captions
        ):

            predictions[image_name] = generated_caption

            references[image_name] = [
                " ".join(decode_reference(tokens, index_to_word))
                for tokens in caption_tokens
            ]

        processed = min(start + len(batch_items), total_images)

        print(f"Processed {processed}/{total_images} images")

    return references, predictions


def calculate_metrics(references, predictions):

    print("\nCalculating evaluation metrics...")

    # Prepare data for BLEU and METEOR
    reference_tokens = []
    prediction_tokens = []

    meteor_scores = []

    for image_name in predictions:

        refs = [
            caption.lower().split()
            for caption in references[image_name]
        ]

        pred = predictions[image_name].lower().split()

        reference_tokens.append(refs)
        prediction_tokens.append(pred)

        meteor_scores.append(
            meteor_score(refs, pred)
        )

    # BLEU scores
    smoothing = SmoothingFunction().method1

    bleu1 = corpus_bleu(
        reference_tokens,
        prediction_tokens,
        weights=(1, 0, 0, 0),
        smoothing_function=smoothing
    )

    bleu4 = corpus_bleu(
        reference_tokens,
        prediction_tokens,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smoothing
    )

    # METEOR score
    meteor = sum(meteor_scores) / len(meteor_scores)

    # CIDEr score
    cider = Cider()

    cider_references = {
        str(i): references[name]
        for i, name in enumerate(predictions)
    }

    cider_predictions = {
        str(i): [predictions[name]]
        for i, name in enumerate(predictions)
    }

    cider_score, _ = cider.compute_score(
        cider_references,
        cider_predictions
    )

    print("\n========== EVALUATION RESULTS ==========")
    print(f"BLEU-1 : {bleu1:.4f}")
    print(f"BLEU-4 : {bleu4:.4f}")
    print(f"METEOR : {meteor:.4f}")
    print(f"CIDEr  : {cider_score:.4f}")
    print("========================================")

    return {
        "BLEU-1": bleu1,
        "BLEU-4": bleu4,
        "METEOR": meteor,
        "CIDEr": cider_score
    }

if __name__ == "__main__":

    image_references = load_test_data()

    word_to_index, index_to_word = load_vocabulary()

    references, predictions = generate_test_predictions(
        image_references,
        index_to_word,
        limit=None
    )

   
    print("\n--- SAMPLE PREDICTIONS ---")

    for image_name in predictions:

        print("\nImage:", image_name)
        print("Generated:", predictions[image_name])

        print("Reference captions:")

        for caption in references[image_name]:
            print("-", caption)

    # Calculate metrics only once after processing all images
    metrics = calculate_metrics(references, predictions)


    # Save evaluation results
    results = {
        "model": "VGG16 + Transformer",
        "dataset": "Flickr30k",
        "evaluated_images": len(predictions),
        "metrics": metrics
    }

    results_path = PROJECT_ROOT / "evaluation" / "evaluation_results.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation results saved successfully!")
    print("File:", results_path)

    # Save generated predictions and reference captions
    predictions_data = {}

    for image_name in predictions:
        predictions_data[image_name] = {
            "generated_caption": predictions[image_name],
            "reference_captions": references[image_name]
        }

    predictions_path = PROJECT_ROOT / "evaluation" / "predictions.json"

    with open(predictions_path, "w", encoding="utf-8") as file:
        json.dump(predictions_data, file, indent=4)

    print("\nPredictions saved successfully!")
    print("File:", predictions_path)
