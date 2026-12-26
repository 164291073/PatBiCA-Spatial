"""Original paired-eye preprocessing, augmentation and random seeding."""
import random
from typing import Tuple
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pad_resize(image: Image.Image, size: int) -> Image.Image:
    return ImageOps.pad(
        image.convert("RGB"),
        (size, size),
        method=Image.Resampling.BICUBIC,
        color=(0, 0, 0),
        centering=(0.5, 0.5),
    )


class PairTransform:
    """Joint geometry, pair-consistent photometry, deterministic evaluation."""

    def __init__(self, size: int, train: bool):
        self.size = size
        self.train = train
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def _jitter(self, image: Image.Image, params: Tuple[float, float, float, float]):
        brightness, contrast, saturation, hue = params
        image = ImageEnhance.Brightness(image).enhance(brightness)
        image = ImageEnhance.Contrast(image).enhance(contrast)
        image = ImageEnhance.Color(image).enhance(saturation)
        if abs(hue) > 1e-7:
            from torchvision.transforms import functional as TF
            image = TF.adjust_hue(image, hue)
        return image

    def _to_tensor(self, image: Image.Image) -> torch.Tensor:
        from torchvision.transforms import functional as TF
        x = TF.to_tensor(image)
        return TF.normalize(x, self.mean, self.std)

    def __call__(
        self, left: Image.Image, right: Image.Image
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Mirror the right eye into a common anatomical coordinate system.
        left, right = pad_resize(left, self.size), pad_resize(ImageOps.mirror(right), self.size)

        if self.train:
            from torchvision.transforms import functional as TF, InterpolationMode
            if random.random() < 0.5:
                left, right = TF.hflip(left), TF.hflip(right)

            angle = random.uniform(-15.0, 15.0)
            translate = (
                int(random.uniform(-0.04, 0.04) * self.size),
                int(random.uniform(-0.04, 0.04) * self.size),
            )
            scale = random.uniform(0.92, 1.08)
            shear = (random.uniform(-4.0, 4.0), random.uniform(-4.0, 4.0))
            left = TF.affine(
                left, angle, translate, scale, shear, interpolation=InterpolationMode.BILINEAR, fill=0
            )
            right = TF.affine(
                right, angle, translate, scale, shear, interpolation=InterpolationMode.BILINEAR, fill=0
            )

            if random.random() < 0.65:
                params = (
                    random.uniform(0.85, 1.15),
                    random.uniform(0.85, 1.15),
                    random.uniform(0.90, 1.10),
                    random.uniform(-0.02, 0.02),
                )
                left, right = self._jitter(left, params), self._jitter(right, params)

            if random.random() < 0.15:
                left = left.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 0.7)))
            if random.random() < 0.15:
                right = right.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 0.7)))

        return self._to_tensor(left), self._to_tensor(right)
