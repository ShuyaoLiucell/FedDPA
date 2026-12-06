import torch
import torch.nn.functional as F


class PrototypeMemory:
    """
    Global Prototype Memory

    Maintain a global prototype for feature alignment.
    """

    def __init__(
            self,
            feature_dim=256,
            momentum=0.9,
            device="cuda"
    ):

        self.momentum = momentum

        self.device = device

        self.prototype = torch.zeros(
            feature_dim,
            device=device
        )

        self.initialized = False

    ########################################################
    # Update Prototype
    ########################################################

    @torch.no_grad()
    def update(self, features):

        """
        features:
            (B,C)
        """

        feature_mean = features.mean(dim=0)

        feature_mean = F.normalize(
            feature_mean,
            dim=0
        )

        if not self.initialized:

            self.prototype.copy_(feature_mean)

            self.initialized = True

        else:

            self.prototype = (

                self.momentum * self.prototype +

                (1 - self.momentum) * feature_mean

            )

            self.prototype = F.normalize(
                self.prototype,
                dim=0
            )

    ########################################################
    # Prototype Loss
    ########################################################

    def loss(self, features):

        """
        Prototype Alignment Loss

        features:
            (B,C)
        """

        proto = self.prototype.unsqueeze(0)

        loss = F.mse_loss(
            features,
            proto.expand_as(features)
        )

        return loss

    ########################################################
    # Get Prototype
    ########################################################

    def get(self):

        return self.prototype