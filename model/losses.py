import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):

        pred = torch.sigmoid(pred)

        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        intersection = (pred * target).sum()

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            pred.sum() + target.sum() + self.smooth
        )

        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    BCE + Dice Loss
    """

    def __init__(self,
                 bce_weight=0.5,
                 dice_weight=0.5):

        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()

        self.dice = DiceLoss()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):

        loss_bce = self.bce(pred, target)

        loss_dice = self.dice(pred, target)

        loss = (
            self.bce_weight * loss_bce
            +
            self.dice_weight * loss_dice
        )

        return loss


class PrototypeAlignmentLoss(nn.Module):
    """
    Prototype Alignment Loss

    L_proto = || f - p_g ||_2^2
    """

    def __init__(self):
        super().__init__()

    def forward(self,
                feature,
                prototype):

        return F.mse_loss(
            feature,
            prototype
        )


class TotalLoss(nn.Module):
    """
    FedDPA Total Loss

    L = L_seg + λ L_proto
    """

    def __init__(self,
                 lambda_proto=0.1):

        super().__init__()

        self.seg_loss = BCEDiceLoss()

        self.proto_loss = PrototypeAlignmentLoss()

        self.lambda_proto = lambda_proto

    def forward(self,
                pred,
                mask,
                feature,
                global_proto):

        seg = self.seg_loss(
            pred,
            mask
        )

        proto = self.proto_loss(
            feature,
            global_proto
        )

        total = (
            seg
            +
            self.lambda_proto * proto
        )

        return total, seg, proto