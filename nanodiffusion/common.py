from collections import defaultdict


class DummyWandb:
    def log(self, *args, **kwargs):
        pass


class RunningMean:
    stash = defaultdict(float)
    
    def update(self, key, value):
        pass

    def clear(self):
        self.stash.clear()


class EMA:
    def __init__(self, ema_coefficient):
        self.ema_coefficient = ema_coefficient

    def init_model(self, model_state_dict):
        self.ema_model_state_dict = model_state_dict

    def update(self, model_state_dict):
        for key in model_state_dict.keys():
            self.ema_model_state_dict[key] = (
                self.ema_coefficient * self.ema_model_state_dict[key]
                + (1.0 - self.ema_coefficient) * model_state_dict[key]
            )

    def state_dict(self):
        return self.ema_model_state_dict
