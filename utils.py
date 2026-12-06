import os
import random
import numpy as np
import torch


# =====================================================
# Dice Score
# =====================================================
def dice_score(pred, target, smooth=1.0):

    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)

    intersection = (pred * target).sum()

    dice = (
        2.0 * intersection + smooth
    ) / (
        pred.sum() + target.sum() + smooth
    )

    return dice.item()


# =====================================================
# Average Meter
# =====================================================
class AverageMeter:

    def __init__(self):

        self.reset()

    def reset(self):

        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):

        self.val = val
        self.sum += val * n
        self.count += n

        self.avg = self.sum / self.count


# =====================================================
# EMA Update
# =====================================================
def ema_update(global_model,
               local_models,
               momentum=0.7):

    global_dict = global_model.state_dict()

    keys = global_dict.keys()

    for k in keys:

        if "bn" in k:
            continue

        avg = 0

        for model in local_models:
            avg += model[k]

        avg /= len(local_models)

        global_dict[k] = (
            momentum * global_dict[k]
            +
            (1 - momentum) * avg
        )

    global_model.load_state_dict(global_dict)

    return global_model


# =====================================================
# Prototype Update
# =====================================================
def update_global_prototype(local_features):

    """
    local_features:

    [
        tensor(256),
        tensor(256),
        tensor(256)
    ]
    """

    proto = torch.stack(local_features)

    proto = proto.mean(dim=0)

    return proto.detach()


# =====================================================
# Normalize Aggregation Weight
# =====================================================
def normalize_weights(scores):

    scores = np.array(scores)

    scores = scores + 1e-8

    scores = scores / scores.sum()

    return scores.tolist()


# =====================================================
# Save Best Model
# =====================================================
def save_checkpoint(model,
                    path):

    os.makedirs(
        os.path.dirname(path),
        exist_ok=True
    )

    torch.save(
        model.state_dict(),
        path
    )


# =====================================================
# Random Seed
# =====================================================
def seed_everything(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False