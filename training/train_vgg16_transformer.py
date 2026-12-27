
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DEVICE,
    VOCAB_PATH,
    EMBED_DIM,
    NUM_HEADS,
    NUM_DECODER_LAYERS,
    FEEDFORWARD_DIM,
    DROPOUT,
    MAX_LENGTH,
    CNN_LEARNING_RATE,
    TRANSFORMER_LEARNING_RATE,
    WEIGHT_DECAY,
    USE_AMP,
    GRADIENT_ACCUMULATION_STEPS,
    BEST_CHECKPOINT,
    LAST_CHECKPOINT,
)

from models.image_caption_transformer import ImageCaptionTransformer
from training.flickr30k_transformer_dataloader import get_dataloaders


# ---------------------------------------
# TRAINING CONFIGURATION
# ---------------------------------------

EPOCHS = 10
PATIENCE = 3
PAD_IDX = 0

print("Device:", DEVICE)
print("Mixed precision enabled:", USE_AMP)
print("Gradient accumulation steps:", GRADIENT_ACCUMULATION_STEPS)


# ---------------------------------------
# LOAD VOCABULARY
# ---------------------------------------

import json

with open(VOCAB_PATH, "r", encoding="utf-8") as f:
    vocabulary = json.load(f)

VOCAB_SIZE = vocabulary["vocab_size"]
PAD_IDX = vocabulary["word_to_index"]["<pad>"]

print("Vocabulary size:", VOCAB_SIZE)
print("Padding index:", PAD_IDX)


# ---------------------------------------
# LOAD DATALOADERS
# ---------------------------------------

train_loader, dev_loader, test_loader = get_dataloaders()


# ---------------------------------------
# INITIALIZE MODEL
# ---------------------------------------

model = ImageCaptionTransformer(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    num_layers=NUM_DECODER_LAYERS,
    feedforward_dim=FEEDFORWARD_DIM,
    dropout=DROPOUT,
    max_length=MAX_LENGTH,
    pad_idx=PAD_IDX,
    pretrained=True
).to(DEVICE)


# ---------------------------------------
# LOSS FUNCTION
# ---------------------------------------

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_IDX
)


# ---------------------------------------
# OPTIMIZER
# ---------------------------------------

optimizer = AdamW(
    [
        {
            "params": model.encoder.parameters(),
            "lr": CNN_LEARNING_RATE
        },
        {
            "params": model.decoder.parameters(),
            "lr": TRANSFORMER_LEARNING_RATE
        }
    ],
    weight_decay=WEIGHT_DECAY
)


# ---------------------------------------
# LEARNING RATE SCHEDULER
# ---------------------------------------

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# ---------------------------------------
# MIXED PRECISION
# ---------------------------------------

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(USE_AMP and DEVICE.type == "cuda")
)


# ---------------------------------------
# MODEL INFORMATION
# ---------------------------------------

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\n--- MODEL INFORMATION ---")
print("Total parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)
print("Training batches:", len(train_loader))
print("Validation batches:", len(dev_loader))
print("Test batches:", len(test_loader))
print("Model initialized successfully.")


# ---------------------------------------
# TRAINING FUNCTION
# ---------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, scaler, epoch):

    model.train()
    total_loss = 0.0

    optimizer.zero_grad(set_to_none=True)

    total_batches = len(loader)
    accumulation_steps = GRADIENT_ACCUMULATION_STEPS

    for batch_index, (images, captions) in enumerate(loader):

        images = images.to(DEVICE, non_blocking=True)
        captions = captions.to(DEVICE, non_blocking=True)

        # Decoder receives all tokens except the last.
        decoder_input = captions[:, :-1]

        # Targets contain all tokens except the first.
        targets = captions[:, 1:]

        # Handle the final incomplete accumulation group.
        group_start = (batch_index // accumulation_steps) * accumulation_steps
        group_size = min(
            accumulation_steps,
            total_batches - group_start
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(USE_AMP and DEVICE.type == "cuda")
        ):
            predictions = model(images, decoder_input)

            loss = criterion(
                predictions.reshape(-1, VOCAB_SIZE),
                targets.reshape(-1)
            )

            scaled_loss = loss / group_size

        scaler.scale(scaled_loss).backward()

        should_update = (
            (batch_index + 1) % accumulation_steps == 0
            or batch_index + 1 == total_batches
        )

        if should_update:
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()

        if (batch_index + 1) % 1000 == 0:
            print(
                f"Epoch [{epoch}] "
                f"Batch [{batch_index + 1}/{total_batches}] "
                f"Loss: {loss.item():.4f}"
            )

    return total_loss / total_batches


# ---------------------------------------
# VALIDATION FUNCTION
# ---------------------------------------

def validate(model, loader, criterion):

    model.eval()
    total_loss = 0.0

    with torch.no_grad():

        for images, captions in loader:

            images = images.to(DEVICE, non_blocking=True)
            captions = captions.to(DEVICE, non_blocking=True)

            decoder_input = captions[:, :-1]
            targets = captions[:, 1:]

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(USE_AMP and DEVICE.type == "cuda")
            ):
                predictions = model(images, decoder_input)

                loss = criterion(
                    predictions.reshape(-1, VOCAB_SIZE),
                    targets.reshape(-1)
                )

            total_loss += loss.item()

    return total_loss / len(loader)


# ---------------------------------------
# ONE-BATCH GPU TEST
# ---------------------------------------

def test_one_batch():

    print("\n--- ONE-BATCH GPU TEST ---")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)

    try:
        images, captions = next(iter(train_loader))

        images = images.to(DEVICE)
        captions = captions.to(DEVICE)

        decoder_input = captions[:, :-1]
        targets = captions[:, 1:]

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(USE_AMP and DEVICE.type == "cuda")
        ):
            predictions = model(images, decoder_input)

            loss = criterion(
                predictions.reshape(-1, VOCAB_SIZE),
                targets.reshape(-1)
            )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        optimizer.zero_grad(set_to_none=True)

        print("Forward pass: SUCCESS")
        print("Backward pass: SUCCESS")
        print("Optimizer update: SUCCESS")
        print("Loss:", round(loss.item(), 4))

        if DEVICE.type == "cuda":
            peak_memory = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3)
            print("Peak GPU memory:", round(peak_memory, 2), "GB")

        print("\nOne-batch test completed successfully.")

    except torch.cuda.OutOfMemoryError:
        print("\nGPU OUT OF MEMORY!")
        print("The complete training configuration needs adjustment.")
        optimizer.zero_grad(set_to_none=True)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    except Exception as error:
        print("\nTEST FAILED:", error)
        optimizer.zero_grad(set_to_none=True)



# ---------------------------------------
# CHECKPOINT SAVING
# ---------------------------------------

def save_checkpoint(
    epoch, val_loss, best_val_loss,
    epochs_without_improvement, is_best=False
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "epochs_without_improvement": epochs_without_improvement,
        "vocab_size": VOCAB_SIZE
    }

    # Save the latest completed training state
    torch.save(checkpoint, LAST_CHECKPOINT)
    print("Latest checkpoint saved:", LAST_CHECKPOINT)

    # Save the best model only when validation improves
    if is_best:
        torch.save(checkpoint, BEST_CHECKPOINT)
        print("Best model checkpoint saved:", BEST_CHECKPOINT)

# ---------------------------------------
# FULL TRAINING LOOP
# ---------------------------------------

def train_model():

    start_epoch = 1
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    # Resume from the saved checkpoint
    if LAST_CHECKPOINT.exists() or BEST_CHECKPOINT.exists():

        checkpoint_path = (
            LAST_CHECKPOINT
            if LAST_CHECKPOINT.exists()
            else BEST_CHECKPOINT
        )

        print("\nLoading latest training checkpoint...")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )
        if checkpoint["vocab_size"] != VOCAB_SIZE:
            raise ValueError("Checkpoint vocabulary size mismatch.")

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

        best_val_loss = checkpoint["best_val_loss"]

        epochs_without_improvement = checkpoint.get(
            "epochs_without_improvement", 0
        )

        start_epoch = checkpoint["epoch"] + 1

        print("Resumed from epoch:", checkpoint["epoch"])
        print("Best validation loss:", best_val_loss)

    else:
        print("No checkpoint found. Starting from epoch 1.")

    print("\n========== TRAINING STARTED ==========")

    if "--one-epoch" in sys.argv:
        final_epoch = min(start_epoch, EPOCHS)
    else:
        final_epoch = EPOCHS

    for epoch in range(start_epoch, final_epoch + 1):

        print(f"\n========== EPOCH {epoch}/{EPOCHS} ==========")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            epoch
        )

        val_loss = validate(
            model,
            dev_loader,
            criterion
        )

        scheduler.step(val_loss)

        print("\n--- EPOCH RESULTS ---")
        print(f"Epoch: {epoch}/{EPOCHS}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation loss: {val_loss:.4f}")

        print(
            "CNN learning rate:",
            optimizer.param_groups[0]["lr"]
        )

        print(
            "Transformer learning rate:",
            optimizer.param_groups[1]["lr"]
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            epochs_without_improvement = 0

            save_checkpoint(
                epoch,
                val_loss,
                best_val_loss,
                epochs_without_improvement,
                is_best=True
           )

            print("New best validation loss!")

        else:

            epochs_without_improvement += 1
            save_checkpoint(
                epoch,
                val_loss,
                best_val_loss,
                epochs_without_improvement,
                is_best=False
           )

            print("No improvement in validation loss.")
            print(
                f"Early stopping counter: "
                f"{epochs_without_improvement}/{PATIENCE}"
            )

            if epochs_without_improvement >= PATIENCE:

                print("\nEARLY STOPPING TRIGGERED!")
                print("Validation loss did not improve.")
                print("Stopping training.")

                break

    print("\n========== TRAINING COMPLETED ==========")
    print("Best validation loss:", best_val_loss)
    print("Best checkpoint:", BEST_CHECKPOINT)


# ---------------------------------------
# MAIN EXECUTION
# ---------------------------------------

if __name__ == "__main__":

    if "--test-one-batch" in sys.argv:
        test_one_batch()

    elif "--one-epoch" in sys.argv or "--train" in sys.argv:
        train_model()

    else:
        print("No training started.")
        print("Use --test-one-batch for GPU testing.")
        print("Use --one-epoch for one epoch.")
        print("Use --train for full training.")

