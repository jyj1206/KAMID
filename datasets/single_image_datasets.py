import cv2

from pathlib import Path
from torch.utils.data import Dataset


class SingleImageDataset(Dataset):
    def __init__(self, root_dir, split="test", transform=None, lq_dir="LQ"):
        super().__init__()

        self.root_path = Path(root_dir)
        self.split = split
        self.transform = transform

        self.lq_dir = self.root_path / self.split / lq_dir

        self.image_paths = self._get_image_paths()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]

        image = self._load_image(image_path)
        filename = image_path.name

        if self.transform:
            image = self.transform(image)

        return image, filename

    def _get_image_paths(self):
        if not self.lq_dir.is_dir():
            raise FileNotFoundError(f"LQ directory not found: {self.lq_dir}")

        image_paths = sorted(self.lq_dir.glob("*.png"))

        if not image_paths:
            raise FileNotFoundError(f"No images found in {self.lq_dir}")

        return image_paths

    def _load_image(self, path):
        image = cv2.imread(str(path))

        if image is None:
            raise FileNotFoundError(f"Failed to load image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return image