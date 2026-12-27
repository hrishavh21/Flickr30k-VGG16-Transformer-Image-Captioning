
import streamlit as st
from PIL import Image
import tempfile
import os

from config import DEVICE
from inference.generate_caption import (
    load_vocabulary,
    load_model,
    preprocess_image,
    generate_caption
)
from inference.blip_caption import (
    load_blip_model,
    generate_blip_caption
)


# ---------------------------------------
# 1. Page configuration
# ---------------------------------------

st.set_page_config(
    page_title="VisionCaption AI",
    page_icon="V",
    layout="centered"
)

st.title("VisionCaption AI")

st.subheader("Image Caption Generation")
st.write(
    "Upload an image and let the VGG16 + Transformer "
    "model generate a descriptive caption."
)


# ---------------------------------------
# 2. Load trained model
# ---------------------------------------

@st.cache_resource
def load_captioning_resources():

    word_to_index, index_to_word = load_vocabulary()

    model = load_model(len(word_to_index))

    return model, index_to_word

# ---------------------------------------
# Load BLIP resources
# ---------------------------------------

@st.cache_resource
def load_blip_resources():

    processor, model = load_blip_model()

    return processor, model

# ---------------------------------------
# Select captioning model
# ---------------------------------------

selected_model = st.selectbox(
    "Choose Captioning Model",
    [
        "VGG16 + Transformer",
        "BLIP"
    ]
)

if selected_model == "VGG16 + Transformer":
    st.info("Using your custom Flickr30k-trained model.")
else:
    st.info("Using pretrained BLIP Base model.")

# ---------------------------------------
# 3. Image upload
# ---------------------------------------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

   
# ---------------------------------------
# 4. Generate caption
# ---------------------------------------


if st.button("Generate Caption", type="primary"):

    temp_path = None

    try:

        with st.spinner("Generating caption..."):

            if selected_model == "VGG16 + Transformer":

                # Load custom trained model
                model, index_to_word = load_captioning_resources()

                # Save uploaded image temporarily
                with tempfile.NamedTemporaryFile(
                    suffix=".jpg",
                    delete=False
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                # Preprocess image using file path
                image_tensor = preprocess_image(temp_path)

                # Generate caption
                caption = generate_caption(
                    model,
                    image_tensor,
                    index_to_word
                )

                model_name = "VGG16 Encoder + Transformer Decoder"

            else:

                # Load pretrained BLIP
                processor, blip_model = load_blip_resources()

                # Generate BLIP caption
                caption = generate_blip_caption(
                    image,
                    processor,
                    blip_model
                )

                model_name = "BLIP Base"

        # Display result
        st.subheader("Generated Caption")
        st.success(caption)
        st.caption(f"Model: {model_name}")
        st.caption(f"Processing device: {DEVICE}")

    except Exception as error:

        st.error(f"Caption generation failed: {error}")

    finally:

        # Delete temporary image file
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)




# ---------------------------------------
# 5. Model information
# ---------------------------------------

with st.expander("About the Model"):

    st.write("**Dataset:** Flickr30k")

    st.write("**CNN Encoder:** VGG16")

    st.write("**Language Decoder:** Transformer")

    st.write("**Embedding Dimension:** 512")

    st.write("**Attention Heads:** 8")

    st.write("**Transformer Decoder Layers:** 3")

    st.write("**Maximum Caption Length:** 30")
