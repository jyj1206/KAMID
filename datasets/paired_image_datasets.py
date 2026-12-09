import random
import cv2
import numpy as np
import torch

from torch.utils.data import Dataset
from pathlib import Path


class PairedImageDataset(Dataset):
    def __init__(self, root_dir=None, split="train", patch_size=None, transform=None, gt_dir="GT", lq_dir="LQ", records=None):
        super().__init__()

        self.root_path = Path(root_dir) if root_dir is not None else Path(".")
        self.records = records
        self.split = split
        self.patch_size = patch_size
        self.transform = transform

        self.gt_dir = self.root_path / self.split / gt_dir
        self.lq_dir = self.root_path / self.split / lq_dir

        self.image_paths = (
            [(Path(row["hq_path"]), Path(row["lq_path"])) for row in records]
            if records is not None else self._get_image_paths()
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        rng = random
        if isinstance(idx, tuple):
            idx, crop_seed = idx
            rng = random.Random(crop_seed)

        sharp_path, blur_path = self.image_paths[idx]

        sharp_image = self._load_image(sharp_path)
        blur_image = self._load_image(blur_path)

        if sharp_image.shape != blur_image.shape:
            raise ValueError(f"HQ/LQ image size mismatch: {sharp_path.name}, {blur_path.name}")

        mask = np.ones(sharp_image.shape[:2], dtype=np.float32)
        if self.patch_size:
            if self.records is not None:
                height, width = sharp_image.shape[:2]
                pad_h = max(0, self.patch_size - height)
                pad_w = max(0, self.patch_size - width)
                padding = ((0, pad_h), (0, pad_w), (0, 0))
                sharp_image = np.pad(sharp_image, padding, mode="reflect")
                blur_image = np.pad(blur_image, padding, mode="reflect")
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)))

            height, width = sharp_image.shape[:2]
            if min(height, width) < self.patch_size:
                raise ValueError(f"Patch size {self.patch_size} exceeds image size {(height, width)}")
            top = rng.randint(0, height - self.patch_size)
            left = rng.randint(0, width - self.patch_size)
            region = (slice(top, top + self.patch_size), slice(left, left + self.patch_size))
            sharp_image = np.ascontiguousarray(sharp_image[region])
            blur_image = np.ascontiguousarray(blur_image[region])
            mask = np.ascontiguousarray(mask[region])

        if self.transform:
            sharp_image = self.transform(sharp_image)
            blur_image = self.transform(blur_image)

        if self.records is not None:
            row = self.records[idx]
            return {
                "hq": sharp_image,
                "lq": blur_image,
                "mask": torch.from_numpy(mask).unsqueeze(0),
                "cluster_id": row["cluster_id"],
                "image_id": row["image_id"],
                "filename": blur_path.name,
            }
        return sharp_image, blur_image

    def _get_image_paths(self):
        if not self.gt_dir.is_dir():
            raise FileNotFoundError(f"GT directory not found: {self.gt_dir}")

        if not self.lq_dir.is_dir():
            raise FileNotFoundError(f"LQ directory not found: {self.lq_dir}")

        sharp_paths = {
            path.stem: path
            for path in sorted(self.gt_dir.glob("*.png"))
        }

        blur_paths = sorted(self.lq_dir.glob("*.png"))

        if not blur_paths:
            raise FileNotFoundError(f"No images found in {self.lq_dir}")

        image_paths = []

        for blur_path in blur_paths:
            sharp_name = blur_path.stem

            if sharp_name not in sharp_paths:
                raise FileNotFoundError(
                    f"Matching GT not found for {blur_path.name}"
                )

            sharp_path = sharp_paths[sharp_name]

            image_paths.append((sharp_path, blur_path))

        return image_paths

    def _load_image(self, path):
        image = cv2.imread(str(path))

        if image is None:
            raise FileNotFoundError(f"Failed to load image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return image
