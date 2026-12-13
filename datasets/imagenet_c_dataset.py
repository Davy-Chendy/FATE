"""ImageNet-C streams and the clean ImageNet validation subset for EATA."""

import random
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from datasets.vfm_image_transforms import build_imagenet_eval_transform


class ImageNetStream(ImageFolder):
    def __init__(self, root, transform):
        super().__init__(root, transform)
        self.original_samples = self.samples

    def set_dataset_size(self, subset_size):
        indices = list(range(len(self.targets)))
        random.shuffle(indices)
        self.set_specific_subset(indices[:subset_size])

    def set_specific_subset(self, indices):
        self.samples = [self.original_samples[i] for i in indices]
        self.targets = [target for _, target in self.samples]


def prepare_test_data(args, use_transforms=True):
    clean = args.corruption == "original"
    root = (
        Path(args.data) / "val" if clean else Path(args.data_corruption) / args.corruption / str(args.level)
    )
    transform = build_imagenet_eval_transform(getattr(args, "model", "dinov3"), corruption=not clean)
    dataset = ImageNetStream(root, transform if use_transforms else None)
    loader = DataLoader(
        dataset,
        batch_size=args.test_batch_size,
        shuffle=args.if_shuffle,
        num_workers=getattr(args, "workers", 1),
        pin_memory=True,
    )
    return dataset, loader
