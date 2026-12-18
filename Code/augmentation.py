import torch
from torchvision.transforms import v2


def augment(batch):
    """Randomly flip and rotate half training images."""
    flip = v2.RandomHorizontalFlip(p=0.5)
    rotate = v2.RandomApply([v2.RandomRotation(degrees=10)], p=0.5)
    new_images = []
    for image in batch:
        if torch.rand(1).item() < 0.5:
            image = flip(image)
            image = rotate(image)
        new_images.append(image)
    return torch.stack(new_images)