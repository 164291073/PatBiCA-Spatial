"""Patient-level bilateral baselines. Transform and seeds are shared with BiCA v6."""
import random
from typing import Tuple
from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torch import nn
import torch.nn.functional as F

BACKBONES = {
    'resnet50': 'resnet50.a1_in1k',
    'densenet121': 'densenet121.ra_in1k',
    'efficientnet_b3': 'efficientnet_b3.ra2_in1k',
    'convnext_base': 'convnext_base.fb_in22k_ft_in1k_384',
    'swin_large': 'swin_large_patch4_window12_384.ms_in22k_ft_in1k',
}
LABELS = list('NDGCAHMO')
SEEDS = (42,43,44)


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



def weight_file(key):
    base=Path(os.environ.get('BICA_WEIGHTS','weights')).expanduser()
    p=base/(BACKBONES[key]+'.safetensors')
    return p if p.is_file() else None


class MeanBaseline(nn.Module):
    def __init__(self,key,pretrained):
        super().__init__()
        import timm
        opts={}
        local=weight_file(key)
        if pretrained and local:
            opts['pretrained_cfg_overlay']=dict(file=str(local.resolve()),url='',hf_hub_id=None)
        self.encoder=timm.create_model(BACKBONES[key],pretrained=pretrained,num_classes=0,**opts)
        if key in ('swin_large','convnext_base') and hasattr(self.encoder,'set_grad_checkpointing'):
            self.encoder.set_grad_checkpointing(enable=True)
        self.head=nn.Sequential(nn.LayerNorm(self.encoder.num_features),nn.Dropout(.2),
                                nn.Linear(self.encoder.num_features,len(LABELS)))
        with torch.no_grad():
            self.head[-1].bias.fill_(-2.5)
            self.head[-1].bias[0]=0

    def logits(self,left,right):
        features=self.encoder(torch.cat([left,right],0))
        a,b=self.head(features).float().chunk(2,dim=0)
        return (a+b)*.5

    def forward(self,left,right,y=None):
        logits=self.logits(left,right)
        if y is None:
            return logits.sigmoid()
        return F.binary_cross_entropy_with_logits(logits,y.float())
