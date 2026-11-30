
"""Project configuration."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Directories
OUTPUT_DIR = BASE_DIR / "outputs"
ASSETS_DIR = BASE_DIR / "assets"

# Pre-trained model
MODEL_NAME = "PGAN"
MODEL_SOURCE = "facebookresearch/pytorch_GAN_zoo:hub"
MODEL_VARIANT = "celebAHQ-512"

# Image configuration
IMAGE_SIZE = 512
LATENT_DIM = 512
IMAGE_FORMAT = "PNG"

# Generation configuration
DEFAULT_NUM_IMAGES = 4
MIN_NUM_IMAGES = 1
MAX_NUM_IMAGES = 16

# Create directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
