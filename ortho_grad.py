import math

import keras
from keras import ops

from gradient_filter import GradientFilter


@keras.saving.register_keras_serializable(package="Optimizers")
class Orthograd(GradientFilter):
    """Removes the part of each gradient that points along the weights.

    From "Grokking at the Edge of Numerical Stability", https://arxiv.org/abs/2501.04697
    """

    def __init__(self, base_optimizer, name=None):
        super().__init__(base_optimizer, name=name or "Orthograd_" + base_optimizer.name)

    def filter_gradient(self, gradient, variable):
        if math.prod(variable.shape) == 1:  # one number has no orthogonal direction
            return gradient
        g = ops.reshape(gradient, (-1,))
        w = ops.reshape(ops.cast(variable, gradient.dtype), (-1,))

        g_ortho = g - w * (ops.sum(w * g) / (ops.sum(w * w) + 1e-30))
        # keep the original gradient's length
        g_ortho = g_ortho * (ops.norm(g) / (ops.norm(g_ortho) + 1e-30))
        return ops.reshape(g_ortho, gradient.shape)
