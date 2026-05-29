"""Based on https://gist.github.com/alper111/8233cdb0414b4cb5853f2f730ab95a49"""

import logging

import torch
import torch.nn as nn
import torchvision

log = logging.getLogger("rich")


class VGGPerceptualLoss(nn.Module):
    IMAGENET_RESIZE = (224, 224)
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(self, resize=False, normalized=True):
        """
        Args:
            resize: Whether to resize the input images to the ImageNet shape.
            normalized: True if the input images are already normalized to [-1, 1].
        """
        super(VGGPerceptualLoss, self).__init__()
        self.resize = resize

        features = torchvision.models.vgg16(pretrained=True).features
        self.blocks = nn.ModuleList(
            [
                features[:4].eval(),
                features[4:9].eval(),
                features[9:16].eval(),
                features[16:23].eval(),
            ]
        )
        for bl in self.blocks:
            for p in bl.parameters():
                p.requires_grad = False
        for param in self.parameters():
            param.requires_grad = False

        self.transform = torch.nn.functional.interpolate

        if normalized:  # Accept [-1, 1] and apply Imagen normalization
            mean = (torch.tensor(self.IMAGENET_MEAN) - 0.5) / 0.5
            std = torch.tensor(self.IMAGENET_STD) / 0.5
        else:
            mean = torch.tensor(self.IMAGENET_MEAN)
            std = torch.tensor(self.IMAGENET_STD)
        self.register_buffer("mean", mean.view(1, 3, 1, 1))
        self.register_buffer("std", std.view(1, 3, 1, 1))

    def forward(self, input, target, feature_layers=[], style_layers=[0, 1, 2, 3]):
        if input.shape[1] != 3:
            input = input.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)

        input = (input - self.mean) / self.std
        target = (target - self.mean) / self.std
        if self.resize:
            input = self.transform(input, mode="bilinear", size=self.IMAGENET_RESIZE, align_corners=False)
            target = self.transform(target, mode="bilinear", size=self.IMAGENET_RESIZE, align_corners=False)

        loss = 0.0
        x = input
        y = target
        _, c, h, w = x.shape
        for i, block in enumerate(self.blocks):
            x = block(x)
            y = block(y)
            if i in feature_layers:
                loss += torch.nn.functional.l1_loss(x, y)
            if i in style_layers:
                act_x = x.reshape(x.shape[0], x.shape[1], -1)
                act_y = y.reshape(y.shape[0], y.shape[1], -1)
                gram_x = act_x @ act_x.permute(0, 2, 1) / (c * h * w)
                gram_y = act_y @ act_y.permute(0, 2, 1) / (c * h * w)
                loss += torch.nn.functional.mse_loss(gram_x, gram_y)  # L2 loss
        return loss
