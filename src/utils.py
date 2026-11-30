
"""Image processing and saving utilities."""

from pathlib import Path

import numpy as np
from PIL import Image


def tensor_to_image(image_tensor):
    """Convert a PGAN tensor into a PIL RGB image."""

    image_tensor = image_tensor.detach().cpu().float()

    # Convert pixel range from [-1, 1] to [0, 255]
    image_tensor = image_tensor.clamp(-1, 1)
    image_tensor = (image_tensor + 1.0) / 2.0
    image_tensor = image_tensor * 255.0

    # Convert CHW format to HWC
    image_array = image_tensor.permute(1, 2, 0).numpy()

    image_array = np.clip(
        image_array, 0, 255
    ).astype(np.uint8)

    return Image.fromarray(image_array).convert("RGB")


def convert_batch_to_images(generated_images):
    """Convert a batch of tensors into PIL images."""

    return [
        tensor_to_image(image)
        for image in generated_images
    ]


def save_image(image, output_path):
    """Save a generated image."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    image.save(output_path, format="PNG")

    return output_path
