"""ImageNet natural-shift datasets with targets mapped to ImageNet-1K indices."""

from __future__ import annotations

from pathlib import Path

from torchvision import datasets, transforms

from datasets.vfm_image_transforms import build_imagenet_eval_transform

IMAGENET_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)


def imagenet_class_to_idx(imagenet_root: Path) -> dict[str, int]:
    # Keep the 1,000-class ordering when evaluating a 200-class subset.
    classes = (Path(__file__).resolve().parents[1] / "configs/imagenet1k.txt").read_text().splitlines()
    if len(classes) != 1000:
        raise RuntimeError(
            f"Expected 1000 ImageNet validation classes in configs/imagenet1k.txt, found {len(classes)}"
        )
    return {name: index for index, name in enumerate(classes)}


class MappedImageFolder(datasets.ImageFolder):
    def __init__(
        self,
        root: Path,
        source_class_to_idx: dict[str, int],
        *,
        transform=None,
        vfm_id: str = "dinov3",
    ):
        super().__init__(
            str(root), transform=transform or build_imagenet_eval_transform(vfm_id, corruption=False)
        )
        missing = sorted(set(self.classes) - set(source_class_to_idx))
        if missing:
            raise RuntimeError(f"Classes absent from ImageNet-1K mapping: {missing[:10]}")
        remap = {local_index: source_class_to_idx[name] for name, local_index in self.class_to_idx.items()}
        self.samples = [(path, remap[target]) for path, target in self.samples]
        self.imgs = self.samples
        self.targets = [target for _, target in self.samples]
