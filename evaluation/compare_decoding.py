import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import random
from pathlib import Path

from inference.generate_caption import (
    load_vocabulary,
    load_model,
    preprocess_image,
    generate_caption,
    generate_caption_beam_search,
    generate_caption_beam_search_length_norm
)


# --------------------------------------------------
# 1. Project paths and settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT.parent
    / "Flickr30k_VGG16_Project"
    / "data"
    / "processed"
    / "flickr30k"
)

TEST_IMAGES_DIR = DATASET_ROOT / "images" / "test"

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "predictions.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "decoding_comparison.json"
)

NUM_IMAGES = 10
BEAM_WIDTH = 5
RANDOM_SEED = 42


# --------------------------------------------------
# 2. Load existing predictions and references
# --------------------------------------------------

def load_test_predictions():

    with open(
        PREDICTIONS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        predictions = json.load(file)

    random.seed(RANDOM_SEED)

    selected_items = random.sample(
        list(predictions.items()),
        NUM_IMAGES
    )

    return selected_items


# --------------------------------------------------
# 3. Main comparison
# --------------------------------------------------

def main():

    print("=" * 60)
    print("GREEDY SEARCH vs BEAM SEARCH")
    print("=" * 60)

    # Load vocabulary
    word_to_index, index_to_word = load_vocabulary()

    vocab_size = len(word_to_index)

    # Load trained model
    model = load_model(vocab_size)

    # Select 10 test images
    selected_items = load_test_predictions()

    results = {}

    # Process each image
    for count, (image_name, data) in enumerate(
        selected_items,
        start=1
    ):

        image_path = TEST_IMAGES_DIR / Path(image_name).name

        print("\n" + "=" * 60)
        print(f"IMAGE {count}/{NUM_IMAGES}")
        print("=" * 60)

        if not image_path.exists():

            print("Image not found:", image_path)

            continue

        # Preprocess image
        image = preprocess_image(image_path)

        # Greedy Search
        greedy_caption = generate_caption(
            model,
            image,
            index_to_word
        )

        # Beam Search
        beam_caption = generate_caption_beam_search(
            model,
            image,
            index_to_word,
            beam_width=BEAM_WIDTH
        )

        # Length-Normalized Beam Search
        length_norm_caption = generate_caption_beam_search_length_norm(
            model,
            image,
            index_to_word,
            beam_width=BEAM_WIDTH,
            alpha=0.7
        )

        # Reference captions
        references = data["reference_captions"]

        print("\nGREEDY SEARCH:")
        print(greedy_caption)

        print("\nBEAM SEARCH (width=5):")
        print(beam_caption)

        print("\nLENGTH-NORMALIZED BEAM SEARCH (width=5, alpha=0.7):")
        print(length_norm_caption)

        print("\nREFERENCE CAPTIONS:")

        for reference in references:
            print("-", reference)

        # Store results
        results[image_name] = {
            "greedy_caption": greedy_caption,
            "beam_caption": beam_caption,
            "length_norm_beam_caption": length_norm_caption,
            "reference_captions": references
        }

    # Save comparison results
    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("COMPARISON COMPLETED")
    print("=" * 60)

    print("Images evaluated:", len(results))
    print("Results saved to:", OUTPUT_PATH)


# --------------------------------------------------
# 4. Run program
# --------------------------------------------------

if __name__ == "__main__":
    main()
