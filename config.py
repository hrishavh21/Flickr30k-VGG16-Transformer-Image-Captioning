from pathlib import Path
import torch

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Reuse existing Flickr30k dataset
DATASET_DIR = (
    PROJECT_ROOT.parent
    / "Flickr30k_VGG16_Project"
    / "data"
    / "processed"
    / "flickr30k"
)

# Dataset files
TRAIN_JSON = DATASET_DIR / "train_tokenized.json"
DEV_JSON = DATASET_DIR / "dev_tokenized.json"
TEST_JSON = DATASET_DIR / "test_tokenized.json"
VOCAB_PATH = DATASET_DIR / "vocabulary.json"

# Image configuration
IMAGE_SIZE = 224

# Transformer configuration
EMBED_DIM = 512
NUM_HEADS = 8
NUM_DECODER_LAYERS = 3
FEEDFORWARD_DIM = 2048
DROPOUT = 0.1
MAX_LENGTH = 30

# Training configuration
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
EPOCHS = 10

CNN_LEARNING_RATE = 1e-5
TRANSFORMER_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# Training options
USE_AMP = True
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Checkpoints
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

BEST_CHECKPOINT = (
    CHECKPOINT_DIR / "best_vgg16_transformer_flickr30k.pth"
)
LAST_CHECKPOINT = (
    CHECKPOINT_DIR / "last_vgg16_transformer_flickr30k.pth"
)

print("Device:", DEVICE)
print("Dataset:", DATASET_DIR)
