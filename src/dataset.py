"""
Dataset preparation, data augmentation transforms, and DataLoader helpers.
"""

import os
from typing import Dict, Optional, Tuple
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_data_transforms(image_size: int = 224) -> Dict[str, transforms.Compose]:
    """
    Returns image transformation pipelines with data augmentation for training
    and deterministic transforms for validation/testing.
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    return {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            normalize
        ]),
        "val": transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize
        ]),
        "test": transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize
        ])
    }


def get_dataloaders(data_dir: str,
                    batch_size: int = 32,
                    num_workers: int = 2,
                    image_size: int = 224) -> Tuple[Dict[str, DataLoader], Dict[str, int], list]:
    """
    Creates DataLoaders for train, validation, and test splits from an ImageFolder directory structure:
    data_dir/
      ├── train/
      │   ├── apple/
      │   └── ...
      ├── validation/ (or val/)
      └── test/
    """
    data_transforms = get_data_transforms(image_size)

    # Detect directory naming conventions
    train_dir = os.path.join(data_dir, "train")

    val_dir = os.path.join(data_dir, "validation")
    if not os.path.exists(val_dir):
        val_dir = os.path.join(data_dir, "val")
    if not os.path.exists(val_dir):
        val_dir = os.path.join(data_dir, "test")

    test_dir = os.path.join(data_dir, "test")
    if not os.path.exists(test_dir):
        test_dir = val_dir

    image_datasets = {}
    dataloaders = {}
    dataset_sizes = {}

    if os.path.exists(train_dir):
        image_datasets["train"] = datasets.ImageFolder(train_dir, data_transforms["train"])
        dataloaders["train"] = DataLoader(
            image_datasets["train"], batch_size=batch_size, shuffle=True, num_workers=num_workers
        )
        dataset_sizes["train"] = len(image_datasets["train"])

    if os.path.exists(val_dir):
        image_datasets["val"] = datasets.ImageFolder(val_dir, data_transforms["val"])
        dataloaders["val"] = DataLoader(
            image_datasets["val"], batch_size=batch_size, shuffle=False, num_workers=num_workers
        )
        dataset_sizes["val"] = len(image_datasets["val"])

    if os.path.exists(test_dir):
        image_datasets["test"] = datasets.ImageFolder(test_dir, data_transforms["test"])
        dataloaders["test"] = DataLoader(
            image_datasets["test"], batch_size=batch_size, shuffle=False, num_workers=num_workers
        )
        dataset_sizes["test"] = len(image_datasets["test"])

    # Extract detected class names
    if "train" in image_datasets:
        class_names = image_datasets["train"].classes
    elif "val" in image_datasets:
        class_names = image_datasets["val"].classes
    else:
        class_names = []

    return dataloaders, dataset_sizes, class_names
