"""Image classification transforms keyed by VFM id."""

from __future__ import annotations

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BEIT_MEAN = (0.5, 0.5, 0.5)
BEIT_STD = (0.5, 0.5, 0.5)


def normalize_for_vfm(vfm_id: str | None) -> transforms.Normalize:
    if vfm_id == "beit_base_patch16":
        return transforms.Normalize(mean=BEIT_MEAN, std=BEIT_STD)
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def eval_resize_for_vfm(vfm_id: str | None, target_size: int = 224) -> int:
    if vfm_id == "beit_base_patch16":
        return int(target_size / 0.9)
    return 256


def build_imagenet_eval_transform(
    vfm_id: str | None,
    *,
    target_size: int = 224,
    corruption: bool = False,
) -> transforms.Compose:
    steps = []
    if not corruption:
        steps.append(
            transforms.Resize(
                eval_resize_for_vfm(vfm_id, target_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            )
        )
    steps.extend(
        [
            transforms.CenterCrop(target_size),
            transforms.ToTensor(),
            normalize_for_vfm(vfm_id),
        ]
    )
    return transforms.Compose(steps)


def build_imagenet_train_transform(vfm_id: str | None, *, target_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                target_size,
                scale=(0.08, 1.0),
                ratio=(0.75, 1.3333333333333333),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize_for_vfm(vfm_id),
        ]
    )
