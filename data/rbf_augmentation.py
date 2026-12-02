
from __future__ import annotations

import math

import random

import numpy as np
import torch
from PIL import Image, ImageOps

from config import PreprocessingConfig
from config.data_config import IMAGENET_MEAN, IMAGENET_STD
from data.dataloader import SpiralImageTransform, validate_image_tensor


class SpiralRBFTrainTransform:


    def __init__(
        self,
        config: PreprocessingConfig | None = None,
        *,
        enabled: bool = True,
        rotation_degrees: float = 10.0,
        horizontal_flip_probability: float = 0.5,
        vertical_flip_probability: float = 0.0,
        noise_std: float = 0.01,
    ) -> None:
        self.config = config or PreprocessingConfig()
        values = (rotation_degrees, horizontal_flip_probability,
                  vertical_flip_probability, noise_std)
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("Augmentation parameters must be finite")
        if rotation_degrees < 0 or rotation_degrees > 180:
            raise ValueError("rotation_degrees must be in [0, 180]")
        if not 0 <= horizontal_flip_probability <= 1:
            raise ValueError("horizontal_flip_probability must be in [0, 1]")
        if not 0 <= vertical_flip_probability <= 1:
            raise ValueError("vertical_flip_probability must be in [0, 1]")
        if noise_std < 0:
            raise ValueError("noise_std must be nonnegative")

        self.enabled = bool(enabled)
        self.rotation_degrees = float(rotation_degrees)
        self.horizontal_flip_probability = float(horizontal_flip_probability)
        self.vertical_flip_probability = float(vertical_flip_probability)
        self.noise_std = float(noise_std)
        self.base = SpiralImageTransform(self.config)

    def __call__(self, source: Image.Image) -> torch.Tensor:
        image = self.base.prepare_image(source)

        if self.enabled:
            if random.random() < self.horizontal_flip_probability:
                image = ImageOps.mirror(image)
            if random.random() < self.vertical_flip_probability:
                image = ImageOps.flip(image)
            if self.rotation_degrees > 0:
                angle = random.uniform(-self.rotation_degrees, self.rotation_degrees)
                image = image.rotate(
                    angle,
                    resample=Image.Resampling.BILINEAR,
                    expand=False,
                    fillcolor=(255, 255, 255),
                )

        values = np.array(image, dtype=np.float32, copy=True) / 255.0
        tensor = torch.from_numpy(values).permute(2, 0, 1).contiguous()
        if self.enabled and self.noise_std > 0:
            tensor = (tensor + torch.randn_like(tensor) * self.noise_std).clamp_(0.0, 1.0)

        mean = tensor.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = tensor.new_tensor(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - mean) / std
        validate_image_tensor(tensor, self.config.image_size)
        return tensor

    def metadata(self) -> dict:
        return {
            "enabled": self.enabled,
            "scope": "training_images_only",
            "rotation_degrees": self.rotation_degrees,
            "horizontal_flip_probability": self.horizontal_flip_probability,
            "vertical_flip_probability": self.vertical_flip_probability,
            "vertical_flip_policy": "disabled_by_default_to_preserve_drawing_orientation",
            "gaussian_noise_std_pixel_scale_0_1": self.noise_std,
            "parameter_source": "configurable_project_defaults_not_numeric_values_recovered_from_thesis",
        }
