from pathlib import Path

from torch.utils.data import Dataset

from utils.utils_io import list_lq_pngs, read_opencv_rgb


class SingleImageDataset(Dataset):
    def __init__(self, root_dir, split="test", transform=None, lq_dir="LQ"):
        super().__init__()

        self.root_path = Path(root_dir)
        self.split = split
        self.transform = transform

        self.lq_dir = self.root_path / self.split / lq_dir

        self.image_paths = list_lq_pngs(self.lq_dir)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]

        image = read_opencv_rgb(image_path)
        filename = image_path.name

        if self.transform:
            image = self.transform(image)

        return image, filename
