import math
import re

import keras
from keras import ops


@keras.saving.register_keras_serializable(package="Optimizers")
class Muon(keras.optimizers.Optimizer):
    """Muon for hidden weight matrices, Adam or Nadam for everything else.

    Based on https://kellerjordan.github.io/posts/muon/

    One Muon step for a weight matrix W with gradient g:
        1. m = beta * m + (1 - beta) * g            momentum
        2. u = beta * m + (1 - beta) * g            Nesterov look-ahead (or just u = m)
        3. u = orthogonalize(u)                     push every singular value towards 1
        4. W = W - lr * scale * u

    2D and 4D weights use Muon, which means Dense and Conv2D kernels in most models.
    Biases, norms, embeddings, 3D attention kernels and anything matching `exclude_layers`
    use Adam or Nadam. Always list your input and output layers in `exclude_layers`.

    scaling:
        "moonlight": 0.2 * sqrt(max(fan_in, fan_out)), so Adam-sized learning rates work.
        "keller":    sqrt(max(1, fan_out / fan_in)), the original. Use lr around 0.02.
    """

    def __init__(self,
                 learning_rate=1e-3,
                 adam_lr_ratio=1.0,
                 use_nadam=True,
                 weight_decay=0.004,
                 exclude_layers=None,
                 exclude_embeddings=True,
                 nesterov=True,
                 adam_beta_1=0.9,
                 adam_beta_2=0.995,
                 muon_beta=0.95,
                 muon_a=3.4445,
                 muon_b=-4.7750,
                 muon_c=2.0315,
                 ns_steps=5,
                 scaling="moonlight",
                 epsilon=1e-8,
                 name="Muon",
                 **kwargs):
        if scaling not in ("moonlight", "keller"):
            raise ValueError(f'scaling must be "moonlight" or "keller", got {scaling!r}')
        # Keras applies the weight decay itself, before update_step.
        super().__init__(learning_rate=learning_rate, weight_decay=weight_decay, name=name, **kwargs)
        self.adam_lr_ratio = adam_lr_ratio
        self.use_nadam = use_nadam
        self.exclude_layers = list(exclude_layers or [])
        self.exclude_embeddings = exclude_embeddings
        self.nesterov = nesterov
        self.adam_beta_1 = adam_beta_1
        self.adam_beta_2 = adam_beta_2
        self.muon_beta = muon_beta
        self.muon_a = muon_a
        self.muon_b = muon_b
        self.muon_c = muon_c
        self.ns_steps = ns_steps
        self.scaling = scaling
        self.epsilon = epsilon

    def _uses_muon(self, variable):
        if len(variable.shape) not in (2, 4):
            return False
        if "bias" in variable.path.split("/")[-1]:  # attention biases are 2D
            return False
        if self.exclude_embeddings and "embedding" in variable.path.lower():
            return False
        return not any(re.search(pattern, variable.path) for pattern in self.exclude_layers)

    def build(self, variables):
        if self.built:
            return
        super().build(variables)
        self._momentums = []
        self._velocities = []  # None marks a Muon variable, since Muon has no second moment
        for var in variables:
            self._momentums.append(self.add_variable_from_reference(var, "momentum"))
            self._velocities.append(
                None if self._uses_muon(var) else self.add_variable_from_reference(var, "velocity"))

    def update_step(self, gradient, variable, learning_rate):
        index = self._get_variable_index(variable)
        m, v = self._momentums[index], self._velocities[index]
        # Embedding gradients arrive sparse, and reshape makes them dense.
        gradient = ops.cast(ops.reshape(gradient, variable.shape), variable.dtype)
        lr = ops.cast(learning_rate, variable.dtype)

        if v is None:
            update = self._muon_update(gradient, m)
        else:
            update = self._adam_update(gradient, m, v)
            lr = lr * self.adam_lr_ratio
        self.assign_sub(variable, lr * update)

    def _muon_update(self, gradient, m):
        beta = self.muon_beta
        self.assign(m, beta * m + (1 - beta) * gradient)
        update = beta * m + (1 - beta) * gradient if self.nesterov else ops.convert_to_tensor(m)

        # Keras keeps the output size last: Dense is (in, out), Conv2D is (h, w, in, out).
        # Flattening everything else gives a (fan_in, fan_out) matrix.
        shape = gradient.shape
        fan_in, fan_out = math.prod(shape[:-1]), shape[-1]
        update = self._orthogonalize(ops.reshape(update, (fan_in, fan_out)))

        if self.scaling == "moonlight":
            scale = 0.2 * math.sqrt(max(fan_in, fan_out))
        else:
            scale = math.sqrt(max(1.0, fan_out / fan_in))
        return ops.reshape(update, shape) * scale

    def _orthogonalize(self, x):
        """Newton-Schulz iteration, which avoids computing an SVD."""
        tall = x.shape[0] > x.shape[1]
        if tall:  # work on the smaller of the two square matrices
            x = ops.transpose(x)
        x = x / (ops.sqrt(ops.sum(ops.square(x))) + 1e-7)
        for _ in range(self.ns_steps):
            a = ops.matmul(x, ops.transpose(x))
            b = self.muon_b * a + self.muon_c * ops.matmul(a, a)
            x = self.muon_a * x + ops.matmul(b, x)
        return ops.transpose(x) if tall else x

    def _adam_update(self, gradient, m, v):
        beta_1, beta_2 = self.adam_beta_1, self.adam_beta_2
        step = ops.cast(self.iterations + 1, gradient.dtype)
        correction_1 = 1 - ops.power(ops.cast(beta_1, gradient.dtype), step)
        correction_2 = 1 - ops.power(ops.cast(beta_2, gradient.dtype), step)

        self.assign(m, beta_1 * m + (1 - beta_1) * gradient)
        self.assign(v, beta_2 * v + (1 - beta_2) * ops.square(gradient))

        direction = beta_1 * m + (1 - beta_1) * gradient if self.use_nadam else m
        return (direction / correction_1) / (ops.sqrt(v / correction_2) + self.epsilon)

    def _apply_weight_decay(self, variables):
        # Keras decays by learning_rate * weight_decay. Adam variables have their own
        # learning rate, so they need the same ratio on their decay.
        if self.weight_decay is None:
            return
        weight_decay = self.weight_decay
        super()._apply_weight_decay([v for v in variables if self._uses_muon(v)])
        self.weight_decay = weight_decay * self.adam_lr_ratio
        super()._apply_weight_decay([v for v in variables if not self._uses_muon(v)])
        self.weight_decay = weight_decay

    def get_config(self):
        config = super().get_config()
        config.update({
            "adam_lr_ratio": self.adam_lr_ratio,
            "use_nadam": self.use_nadam,
            "exclude_layers": self.exclude_layers,
            "exclude_embeddings": self.exclude_embeddings,
            "nesterov": self.nesterov,
            "adam_beta_1": self.adam_beta_1,
            "adam_beta_2": self.adam_beta_2,
            "muon_beta": self.muon_beta,
            "muon_a": self.muon_a,
            "muon_b": self.muon_b,
            "muon_c": self.muon_c,
            "ns_steps": self.ns_steps,
            "scaling": self.scaling,
            "epsilon": self.epsilon,
        })
        return config
