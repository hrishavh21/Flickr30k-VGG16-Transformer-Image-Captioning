
import torch
from PIL import Image
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)

# Pretrained BLIP model
MODEL_NAME = "Salesforce/blip-image-captioning-base"

# Select device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_blip_model():

    print("Loading BLIP model...")

    # Load image processor
    processor = BlipProcessor.from_pretrained(
        MODEL_NAME
    )

    # Load pretrained captioning model
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=(
            torch.float16 if DEVICE.type == "cuda"
            else torch.float32
        )
    )

    model = model.to(DEVICE)
    model.eval()

    print("BLIP model loaded successfully!")
    print("Device:", DEVICE)

    return processor, model


def generate_blip_caption(
    image,
    processor,
    model
):

    # Ensure image is RGB
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")

    # Preprocess image
    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    # Move inputs to model device
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Generate caption
    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=30,
            num_beams=3
        )

    # Convert token IDs into text
    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption


if __name__ == "__main__":

    processor, model = load_blip_model()

    image_path = input(
        "Enter image path: "
    ).strip().strip('"')

    caption = generate_blip_caption(
        image_path,
        processor,
        model
    )

    print("\nBLIP Generated Caption:")
    print(caption)
