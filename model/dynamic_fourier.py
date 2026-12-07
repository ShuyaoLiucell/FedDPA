import random
import numpy as np

from PIL import Image

import torch


class DynamicFourierAug:
    """
    Dynamic Fourier Augmentation (FedDPA)

    Features
    --------
    1. Low-frequency perturbation
    2. Dynamic decay
    3. Client-specific domain factor
    """

    def __init__(
            self,
            total_rounds,
            alpha_max=0.08,
            alpha_min=0.01,
            radius=20,
            gamma=1.0,
            prob=0.5
    ):

        self.total_rounds = total_rounds

        self.alpha_max = alpha_max

        self.alpha_min = alpha_min

        self.radius = radius

        self.gamma = gamma

        self.prob = prob

    ####################################################################
    # Dynamic perturbation coefficient
    ####################################################################

    def get_alpha(
            self,
            round_idx,
            domain_factor=1.0
    ):

        progress = round_idx / self.total_rounds

        alpha = self.alpha_min + \
                (self.alpha_max - self.alpha_min) * \
                ((1 - progress) ** self.gamma)

        alpha *= domain_factor

        return alpha

    ####################################################################
    # Fourier augmentation
    ####################################################################

    def __call__(
            self,
            image,
            round_idx,
            domain_factor=1.0
    ):

        if random.random() > self.prob:

            return image

        if isinstance(image, torch.Tensor):

            img = (
                image.permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            img = (img * 255).astype(np.uint8)

        elif isinstance(image, Image.Image):

            img = np.array(image)

        else:

            raise TypeError(
                "Unsupported image type."
            )

        ############################################################
        # FFT
        ############################################################

        fft = np.fft.fft2(
            img,
            axes=(0, 1)
        )

        fft = np.fft.fftshift(fft)

        h, w = img.shape[:2]

        cx = h // 2

        cy = w // 2

        ############################################################
        # Dynamic alpha
        ############################################################

        alpha = self.get_alpha(
            round_idx,
            domain_factor
        )

        ############################################################
        # Low-frequency perturbation
        ############################################################

        noise = np.random.normal(

            loc=1.0,

            scale=alpha,

            size=(
                2 * self.radius,
                2 * self.radius,
                img.shape[2]
            )

        )

        fft[
            cx-self.radius:cx+self.radius,
            cy-self.radius:cy+self.radius
        ] *= noise

        ############################################################
        # Inverse FFT
        ############################################################

        fft = np.fft.ifftshift(fft)

        img_back = np.fft.ifft2(
            fft,
            axes=(0, 1)
        )

        img_back = np.abs(img_back)

        img_back = np.clip(
            img_back,
            0,
            255
        ).astype(np.uint8)

        img_back = torch.from_numpy(
            img_back
        ).float() / 255.

        img_back = img_back.permute(
            2,
            0,
            1
        )

        return img_back