import numpy as np
from PIL import Image


def overlay(image, scores, color=(255, 0, 0), strength=0.7):
    """Blend `color` into `image` per patch, in proportion to the (h, w) scores clipped at their 99th percentile."""
    heat = np.clip(scores / (np.percentile(scores, 99) + 1e-12), 0, 1)
    mask = Image.fromarray(np.uint8(255 * strength * heat)).resize(image.size, Image.NEAREST)
    return Image.composite(Image.new("RGB", image.size, color), image, mask)
