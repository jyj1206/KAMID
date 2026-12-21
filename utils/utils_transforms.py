import cv2
import numpy as np
from torchvision import transforms

_RGB_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def get_transforms(split='train'):
    if split not in ('train', 'val', 'validation', 'test'):
        raise ValueError(f"Unsupported split: {split}")
    return transforms.Compose([transforms.ToTensor()])


def _luminance(rgb):
    return (rgb * _RGB_LUMA).sum(axis=-1, keepdims=True)


def sample_paired_transform(settings, rng, sharp_crop):
    brightness, contrast, saturation = (
        np.float32(rng.uniform(*settings[name])) for name in ('brightness', 'contrast', 'saturation')
    )
    bright_crop = np.clip(sharp_crop.astype(np.float32) * (brightness / 255), 0, 1)
    pivot = np.float32(_luminance(bright_crop).mean())

    def transform(image):
        image = np.clip(image.astype(np.float32) * (brightness / 255), 0, 1)
        image = np.clip(pivot + contrast * (image - pivot), 0, 1)
        grey = _luminance(image)
        return np.clip(grey + saturation * (image - grey), 0, 1)

    return transform


def reblur_augmented_crop(image, region, flipped_kernel, transform=None):
    """Blur only the requested crop and its true full-image kernel support."""
    y, x = region
    height, width = image.shape[:2]
    y1, x1 = min(y.stop, height), min(x.stop, width)
    radius = flipped_kernel.shape[0] // 2
    top, left = max(y.start - radius, 0), max(x.start - radius, 0)
    bottom, right = min(y1 + radius, height), min(x1 + radius, width)
    halo = image[top:bottom, left:right]
    halo = halo.astype(np.float32) / 255 if transform is None else transform(halo)
    blurred = cv2.filter2D(halo, -1, flipped_kernel, borderType=cv2.BORDER_REPLICATE)
    return blurred[y.start - top : y1 - top, x.start - left : x1 - left]
