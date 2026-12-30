import keras
from keras import ops


class GradientFilter(keras.optimizers.Optimizer):
    """Changes the gradients, then hands them to another optimizer.

    The wrapped optimizer runs its own full `apply`, so its step counter, learning rate
    schedule, weight decay and clipping all work the same as when it is used alone.
    Set those options on the wrapped optimizer, not on this one.
    """

    def __init__(self, base_optimizer, name=None):
        if isinstance(base_optimizer, keras.optimizers.LossScaleOptimizer):
            raise ValueError("Put LossScaleOptimizer around this wrapper, not inside it.")
        super().__init__(learning_rate=0.0, name=name)
        self.base_optimizer = base_optimizer

    def filter_gradient(self, gradient, variable):
        raise NotImplementedError

    def build(self, variables):
        if self.built:
            return
        super().build(variables)
        self.base_optimizer.build(variables)

    def apply(self, grads, trainable_variables=None):
        grads = list(grads)
        if trainable_variables is None:
            if not self.built:
                raise ValueError("Pass trainable_variables on the first call to apply().")
            trainable_variables = self._trainable_variables
        trainable_variables = list(trainable_variables)
        if len(grads) != len(trainable_variables):
            raise ValueError(f"Got {len(grads)} gradients for {len(trainable_variables)} variables.")
        if not self.built:
            self.build(trainable_variables)

        # Embedding gradients arrive sparse, and reshape makes them dense.
        grads = [None if g is None else self.filter_gradient(ops.reshape(g, v.shape), v)
                 for g, v in zip(grads, trainable_variables)]
        self.base_optimizer.apply(grads, trainable_variables)
        self._iterations.assign_add(1)  # counts calls to this wrapper

    def scale_loss(self, loss):
        return self.base_optimizer.scale_loss(loss)

    @property
    def variables(self):
        return self._variables + self.base_optimizer.variables

    @property
    def iterations(self):
        return self.base_optimizer.iterations

    @property
    def learning_rate(self):
        return self.base_optimizer.learning_rate

    @learning_rate.setter
    def learning_rate(self, learning_rate):
        self.base_optimizer.learning_rate = learning_rate

    def finalize_variable_values(self, var_list):
        self.base_optimizer.finalize_variable_values(var_list)

    def get_config(self):
        return {"name": self.name,
                "base_optimizer": keras.saving.serialize_keras_object(self.base_optimizer)}

    @classmethod
    def from_config(cls, config, custom_objects=None):
        config = dict(config)
        base = keras.saving.deserialize_keras_object(config.pop("base_optimizer"), custom_objects=custom_objects)
        return cls(base, **config)
