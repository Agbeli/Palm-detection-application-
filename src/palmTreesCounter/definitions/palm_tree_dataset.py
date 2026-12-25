from torch.utils.data import Dataset
import os
from PIL import Image
import torch


class PalmTreeDataset(Dataset):
    def __init__(self, dataframe, img_dir,  target_size: tuple, transforms=None, train=True):
        self.data = dataframe
        self.img_dir = img_dir
        self.transforms = transforms
        self.target_size = target_size
        self.train = train

        # One item per image, holding every box in that image. Faster R-CNN treats any
        # unlabelled area as background, so each image must carry all of its boxes
        # (for training), and mAP needs every ground-truth box too (for evaluation).
        self.filenames = self.data['filename'].unique().tolist()
        self.groups = {name: group for name, group in self.data.groupby('filename')}

    def __len__(self):
        return len(self.filenames)

    def _scale_boxes(self, rows):
        width, height = self.target_size
        xmin = rows['xmin'] / rows['width'] * width
        xmax = rows['xmax'] / rows['width'] * width
        ymin = rows['ymin'] / rows['height'] * height
        ymax = rows['ymax'] / rows['height'] * height
        boxes = torch.tensor(list(zip(xmin, ymin, xmax, ymax)), dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([1 if c == 'Palm' else 2 for c in rows['class']], dtype=torch.int64)
        return boxes, labels

    def _load_image(self, filename):
        img = Image.open(os.path.join(self.img_dir, filename))
        # JPEGs: decode directly at a reduced scale (>= target size) instead of the full
        # ~18 MP photo. Much faster, and the result is resized to target_size anyway.
        img.draft("RGB", self.target_size)
        img = img.convert("RGB")
        img = img.resize(self.target_size, Image.BILINEAR)
        if self.transforms:
            img = self.transforms(img)
        return img

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        img = self._load_image(filename)
        boxes, labels = self._scale_boxes(self.groups[filename])
        return img, {'boxes': boxes, 'labels': labels}
