from pathlib import Path

from utils.utils_transforms import get_transforms

from .paired_image_datasets import PairedImageDataset


def build_paired_dataset(hq_dir, lq_dir, patch_size=None, transform=None):
    hq_dir = Path(hq_dir).resolve()
    lq_dir = Path(lq_dir).resolve()

    if hq_dir.parent != lq_dir.parent:
        raise ValueError("HQ and LQ directories must share the same split directory.")

    if transform is None:
        transform = get_transforms("validation")

    split_dir = hq_dir.parent
    return PairedImageDataset(
        root_dir=split_dir.parent,
        split=split_dir.name,
        patch_size=patch_size,
        transform=transform,
        gt_dir=hq_dir.name,
        lq_dir=lq_dir.name,
    )


build_dataset = build_paired_dataset
