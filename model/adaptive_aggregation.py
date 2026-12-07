import copy
import torch


class AdaptiveAggregator:
    """
    Adaptive Aggregation for FedDPA

    Features
    --------
    1. Dice-aware weighting
    2. EMA aggregation
    3. FedBN
    """

    def __init__(
            self,
            ema=0.3,
            eps=1e-8,
            use_fedbn=True
    ):

        self.ema = ema
        self.eps = eps
        self.use_fedbn = use_fedbn

    ########################################################
    # Compute aggregation weights
    ########################################################

    def compute_weights(self, dice_scores):

        scores = torch.tensor(
            dice_scores,
            dtype=torch.float32
        )

        weights = scores / (scores.sum() + self.eps)

        return weights.tolist()

    ########################################################
    # Aggregate
    ########################################################

    def aggregate(
            self,
            global_model,
            local_models,
            dice_scores
    ):

        weights = self.compute_weights(
            dice_scores
        )

        global_dict = copy.deepcopy(
            global_model.state_dict()
        )

        local_dicts = [
            model.state_dict()
            for model in local_models
        ]

        ####################################################
        # Weighted aggregation
        ####################################################

        for key in global_dict.keys():

            ###############################
            # FedBN
            ###############################

            if self.use_fedbn and "bn" in key.lower():
                continue

            avg_param = torch.zeros_like(
                global_dict[key]
            )

            for w, state in zip(
                    weights,
                    local_dicts):

                avg_param += w * state[key]

            ###############################
            # EMA
            ###############################

            global_dict[key] = (

                (1 - self.ema) * global_dict[key]

                +

                self.ema * avg_param

            )

        global_model.load_state_dict(
            global_dict
        )

        return weights