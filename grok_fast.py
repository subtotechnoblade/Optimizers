import keras
from keras import ops

from gradient_filter import GradientFilter


@keras.saving.register_keras_serializable(package="Optimizers")
class Grokfast_EMA(GradientFilter):
    """Adds a slow moving average of past gradients to the current gradient.

    From "Grokfast: Accelerated Grokking by Amplifying Slow Gradients", https://arxiv.org/abs/2405.20233
    With gradient accumulation, the average moves on every micro-batch.
    """

    def __init__(self, base_optimizer, alpha=0.99, lamb=5.0, name=None):
        super().__init__(base_optimizer, name=name or "Grokfast_EMA_" + base_optimizer.name)
        self.alpha = alpha
        self.lamb = lamb

    def build(self, variables):
        if self.built:
            return
        super().build(variables)
        self._ema_grads = [self.add_variable_from_reference(var, "ema_grad") for var in variables]

    def filter_gradient(self, gradient, variable):
        ema = self._ema_grads[self._get_variable_index(variable)]
        # The average starts at the first gradient, as in the authors' code.
        ema.assign(ops.where(ops.equal(self._iterations, 0),
                             gradient,
                             self.alpha * ema + (1 - self.alpha) * gradient))
        return gradient + self.lamb * ema

    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha, "lamb": self.lamb})
        return config
