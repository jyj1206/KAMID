import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.utils_io import list_lq_pngs, read_opencv_rgb
from utils.utils_transforms import reblur_augmented_crop, sample_paired_transform


class PairedImageDataset(Dataset):
    def __init__(
        self,
        root_dir=None,
        split="train",
        patch_size=None,
        transform=None,
        gt_dir="GT",
        lq_dir="LQ",
        records=None,
        *,
        synthetic_pair_rotation=False,
        original_pair_rotation=False,
        clean_blur_cache=None,
        noise_sigma=None,
        photometric=None,
        photometric_kernels=None,
        online_blur_kernels=None,
        synthetic_hq_reflection=False,
    ):
        super().__init__()

        self.root_path = Path(root_dir) if root_dir is not None else Path(".")
        self.records = records
        self.split = split
        self.patch_size = patch_size
        self.transform = transform

        self.synthetic_hq_reflection = synthetic_hq_reflection
        self.synthetic_pair_rotation = synthetic_pair_rotation
        self.original_pair_rotation = original_pair_rotation
        self.clean_blur_cache = None if clean_blur_cache is None else Path(clean_blur_cache)
        self.noise_sigma = noise_sigma
        self.online_blur_kernels = (
            None
            if online_blur_kernels is None
            else np.ascontiguousarray(np.asarray(online_blur_kernels, dtype=np.float32)[:, ::-1, ::-1])
        )
        self.photometric = photometric
        self.photometric_kernels = None

        if photometric is not None:
            if photometric_kernels is None:
                raise ValueError('Paired photometric training requires the C4 online-noise kernel bank.')
            if not 0 <= photometric['probability'] <= 1:
                raise ValueError('Photometric probability must be between 0 and 1.')
            if self.clean_blur_cache is None and photometric['probability'] != 1.0:
                raise ValueError(
                    'Photometric reblurring without a clean cache must run for every synthetic sample.'
                )
            bank = np.asarray(photometric_kernels, dtype=np.float32)
            self.photometric_kernels = np.ascontiguousarray(bank[:, ::-1, ::-1])

        if (
            synthetic_pair_rotation
            or original_pair_rotation
            or clean_blur_cache is not None
            or photometric is not None
            or online_blur_kernels is not None
        ) and (records is None or not patch_size):
            raise ValueError('Synthetic augmentation requires training records and a crop size.')

        self.gt_dir = self.root_path / self.split / gt_dir
        self.lq_dir = self.root_path / self.split / lq_dir

        self.image_paths = (
            [(Path(row["hq_path"]), Path(row["lq_path"])) for row in records]
            if records is not None
            else self._get_image_paths()
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        rng = random
        crop_seed = None
        if isinstance(idx, tuple):
            idx, crop_seed = idx
            rng = random.Random(crop_seed)

        sharp_path, blur_path = self.image_paths[idx]
        row = self.records[idx] if self.records is not None else None
        source = row.get('source') if row else None
        synthetic = source == 'synthetic' or (source == 'div2k' and self.photometric is not None)
        use_clean_blur = synthetic and self.clean_blur_cache is not None
        online_clean_blur = synthetic and self.online_blur_kernels is not None
        use_synthetic_blur = (
            use_clean_blur or online_clean_blur or (synthetic and self.photometric is not None)
        )

        rng_photo = None
        reflect_hq = False
        if synthetic and self.photometric is not None:
            photo_seed = random.getrandbits(64) if crop_seed is None else int(crop_seed) ^ 0x8A5CD789635D2DFF
            photo_sampler = np.random.default_rng(photo_seed)
            if photo_sampler.random() < self.photometric['probability']:
                rng_photo = photo_sampler
                if self.synthetic_hq_reflection:
                    reflect_hq = random.Random(photo_seed ^ 0xA6BC2F981E13D759).getrandbits(1)

        sharp_image = read_opencv_rgb(sharp_path)
        if reflect_hq:
            sharp_image = np.ascontiguousarray(sharp_image[:, ::-1])

        if rng_photo is not None or online_clean_blur:
            blur_image = sharp_image
        elif use_clean_blur:
            clean_path = self.clean_blur_cache / f'{blur_path.stem}.npy'
            blur_image = np.load(clean_path, mmap_mode='r', allow_pickle=False)
            if blur_image.dtype != np.float32:
                raise ValueError(f'Expected an unquantized float32 blur: {clean_path}')
        else:
            blur_image = read_opencv_rgb(blur_path)

        if row is not None:
            rotation = row.get('image_rotation_id', 0)
            if rotation:
                sharp_image = np.ascontiguousarray(np.rot90(sharp_image, rotation))
                blur_image = np.rot90(blur_image, rotation)

        if sharp_image.shape != blur_image.shape:
            raise ValueError(f"HQ/LQ image size mismatch: {sharp_path.name}, {blur_path.name}")

        source_sharp_image = sharp_image
        height, width = sharp_image.shape[:2]
        mask = np.ones((height, width), dtype=np.float32)

        if self.patch_size:
            pad_h = max(0, self.patch_size - height) if row is not None else 0
            pad_w = max(0, self.patch_size - width) if row is not None else 0
            padding = ((0, pad_h), (0, pad_w), (0, 0))
            height, width = height + pad_h, width + pad_w
            if min(height, width) < self.patch_size:
                raise ValueError(f"Patch size {self.patch_size} exceeds image size {(height, width)}")

            top = rng.randint(0, height - self.patch_size)
            left = rng.randint(0, width - self.patch_size)
            region = (slice(top, top + self.patch_size), slice(left, left + self.patch_size))

            rotate_pair = (synthetic and self.synthetic_pair_rotation) or (
                row is not None and row.get('source') == 'original' and self.original_pair_rotation
            )
            rotation_draw = rng.randrange(4) if rotate_pair or use_synthetic_blur else 0
            pair_rotation = rotation_draw if rotate_pair else 0
            if pad_h or pad_w:
                sharp_image = np.pad(sharp_image, padding, mode="reflect")
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)))
            sharp_image = sharp_image[region]
            mask = mask[region]

            if rng_photo is not None:
                paired_transform = sample_paired_transform(self.photometric, rng_photo, sharp_image[mask > 0])
                sharp_image = paired_transform(sharp_image)
                clean_crop = reblur_augmented_crop(
                    source_sharp_image,
                    region,
                    self.photometric_kernels[row['cluster_id']],
                    paired_transform,
                )
            elif online_clean_blur:
                clean_crop = reblur_augmented_crop(
                    source_sharp_image, region, self.online_blur_kernels[row['cluster_id']]
                )
            elif use_clean_blur:
                clean_crop = blur_image[region]

            if use_synthetic_blur:
                if self.noise_sigma is not None:
                    noise_rng = np.random.default_rng(rng.getrandbits(64))
                    sigma = noise_rng.uniform(*self.noise_sigma)
                    clean_crop = clean_crop + noise_rng.normal(0, sigma, clean_crop.shape)
                blur_image = np.floor(np.clip(clean_crop, 0, 1) * 255 + 0.5).astype(np.uint8)
                if pad_h or pad_w:
                    blur_image = np.pad(blur_image, padding, mode="reflect")
            else:
                if pad_h or pad_w:
                    blur_image = np.pad(blur_image, padding, mode="reflect")
                blur_image = blur_image[region]

            sharp_image = np.ascontiguousarray(np.rot90(sharp_image, pair_rotation))
            blur_image = np.ascontiguousarray(np.rot90(blur_image, pair_rotation))
            mask = np.ascontiguousarray(np.rot90(mask, pair_rotation))
        else:
            pair_rotation = 0
            blur_image = np.ascontiguousarray(blur_image)

        if self.transform:
            sharp_image = self.transform(sharp_image)
            blur_image = self.transform(blur_image)

        if row is not None:
            cluster = row["cluster_id"]
            if pair_rotation:
                kernel_id, rotation_id = divmod(cluster, 4)
                cluster = 4 * kernel_id + (rotation_id + pair_rotation) % 4
            return {
                "hq": sharp_image,
                "lq": blur_image,
                "mask": torch.from_numpy(mask).unsqueeze(0),
                "cluster_id": cluster,
                "image_id": row["image_id"],
                "filename": blur_path.name,
            }
        return sharp_image, blur_image

    def _get_image_paths(self):
        if not self.gt_dir.is_dir():
            raise FileNotFoundError(f"GT directory not found: {self.gt_dir}")

        blur_paths = list_lq_pngs(self.lq_dir)

        sharp_paths = {path.stem: path for path in sorted(self.gt_dir.glob("*.png"))}

        image_paths = []

        for blur_path in blur_paths:
            sharp_name = blur_path.stem

            if sharp_name not in sharp_paths:
                raise FileNotFoundError(f"Matching GT not found for {blur_path.name}")

            sharp_path = sharp_paths[sharp_name]

            image_paths.append((sharp_path, blur_path))

        return image_paths
