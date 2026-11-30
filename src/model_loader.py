
"""Pre-trained PGAN model loader."""

import torch

from config.settings import MODEL_SOURCE, MODEL_VARIANT


def get_device():
    """Detect the available computation device."""

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def load_model():
    """Load the pre-trained PGAN model."""

    device = get_device()

    print(f"[INFO] Loading {MODEL_VARIANT}...")
    print(f"[INFO] Device: {device}")

    try:
        model = torch.hub.load(
            MODEL_SOURCE,
            "PGAN",
            model_name=MODEL_VARIANT,
            pretrained=True,
            useGPU=(device.type == "cuda")
        )

        print("[INFO] PGAN loaded successfully.")

        return model, device

    except Exception as error:
        raise RuntimeError(
            f"PGAN model loading failed: {error}"
        ) from error
