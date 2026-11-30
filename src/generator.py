
"""Synthetic face generation using PGAN."""

import torch

from config.settings import MAX_NUM_IMAGES, MIN_NUM_IMAGES


def generate_faces(model, num_images=4, seed=42):
    """
    Generate synthetic faces using the pre-trained PGAN.

    Args:
        model: Loaded PGAN model.
        num_images: Number of images to generate.
        seed: Random seed.

    Returns:
        Generated image tensors.
    """

    if not MIN_NUM_IMAGES <= num_images <= MAX_NUM_IMAGES:
        raise ValueError(
            f"Number of images must be between "
            f"{MIN_NUM_IMAGES} and {MAX_NUM_IMAGES}."
        )

    # Set random seed
    torch.manual_seed(int(seed))

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    try:
        # Create random latent noise vectors
        noise, _ = model.buildNoiseData(int(num_images))

        # Generate images
        with torch.no_grad():
            generated_images = model.test(noise)

        return generated_images

    except Exception as error:
        raise RuntimeError(
            f"Face generation failed: {error}"
        ) from error
