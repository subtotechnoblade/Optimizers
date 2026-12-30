"""Run from the repo root:  python -m unittest discover -s tests -v"""
import inspect
import os
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import keras
import numpy as np

from adam import Adam
from grok_fast import Grokfast_EMA
from muon import Muon
from nadam import Nadam
from ortho_grad import Orthograd


def reference_update(grad, m, beta=0.95, steps=5, nesterov=True, scaling="keller"):
    """NumPy copy of the published update, with the output size first as in PyTorch.

    https://github.com/KellerJordan/Muon and, for "moonlight", https://github.com/MoonshotAI/Moonlight
    """
    m = m + (1 - beta) * (grad - m)
    u = grad + beta * (m - grad) if nesterov else m
    x = u.reshape(len(u), -1)
    rows, cols = x.shape
    if rows > cols:
        x = x.T
    x = x / (np.linalg.norm(x) + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
    if rows > cols:
        x = x.T
    scale = max(1, rows / cols) ** 0.5 if scaling == "keller" else 0.2 * max(rows, cols) ** 0.5
    return (x * scale).reshape(u.shape), m


def output_first(x):
    return np.moveaxis(x, -1, 0)


def output_last(x):
    return np.moveaxis(x, 0, -1)


SHAPES = {"tall dense": (32, 8), "wide dense": (8, 32), "square dense": (16, 16), "conv": (3, 3, 4, 6),
          "wide conv": (1, 1, 4, 16)}


class MuonTest(unittest.TestCase):
    def test_matches_the_published_update(self):
        for scaling in ("keller", "moonlight"):
            for nesterov in (True, False):
                for name, shape in SHAPES.items():
                    with self.subTest(scaling=scaling, nesterov=nesterov, shape=name):
                        rng = np.random.default_rng(0)
                        w = rng.normal(size=shape)
                        var = keras.Variable(w.astype("float32"), name="kernel")
                        opt = Muon(0.02, weight_decay=0.1, nesterov=nesterov, scaling=scaling)
                        m = np.zeros_like(output_first(w))
                        for _ in range(5):
                            g = rng.normal(size=shape)
                            opt.apply([keras.ops.convert_to_tensor(g, "float32")], [var])
                            u, m = reference_update(output_first(g), m, nesterov=nesterov, scaling=scaling)
                            w = w * (1 - 0.02 * 0.1) - 0.02 * output_last(u)
                        np.testing.assert_allclose(var.numpy(), w, atol=1e-5)

    def test_matches_the_muon_built_into_keras(self):
        builtin = getattr(keras.optimizers, "Muon", None)
        if builtin is None or "rms_rate" not in inspect.signature(builtin).parameters:
            self.skipTest("needs Keras 3.13 or newer")
        rng = np.random.default_rng(1)
        w = rng.normal(size=(12, 20)).astype("float32")
        ours, theirs = keras.Variable(w), keras.Variable(w)
        a, b = Muon(1e-2, weight_decay=0.004), keras.optimizers.Muon(1e-2, weight_decay=0.004)
        for _ in range(5):
            g = keras.ops.convert_to_tensor(rng.normal(size=w.shape), "float32")
            a.apply([g], [ours])
            b.apply([g], [theirs])
        np.testing.assert_allclose(ours.numpy(), theirs.numpy(), atol=1e-5)

    def test_singular_values_end_up_near_one(self):
        x = np.random.default_rng(0).normal(size=(64, 32)).astype("float32")
        s = np.linalg.svd(keras.ops.convert_to_numpy(Muon()._orthogonalize(x)), compute_uv=False)
        self.assertGreater(s.min(), 0.3)
        self.assertLess(s.max(), 1.3)

    def test_which_variables_use_muon(self):
        opt = Muon(exclude_layers=["out"])

        def uses(shape, name):
            return opt._uses_muon(keras.Variable(np.zeros(shape, "float32"), name=name))

        self.assertTrue(uses((4, 4), "kernel"))
        self.assertTrue(uses((3, 3, 4, 4), "kernel"))
        self.assertFalse(uses((4,), "bias"))
        self.assertFalse(uses((4, 4), "bias"))
        self.assertFalse(uses((4, 2, 2), "attention_kernel"))
        self.assertFalse(uses((9, 4), "embeddings"))
        self.assertFalse(uses((4, 4), "out_kernel"))

    def test_adam_variables_use_the_adam_ratio(self):
        g = np.array([0.5, -2.0, 1.0], "float32")
        for use_nadam, reference in ((False, Adam), (True, Nadam)):
            with self.subTest(use_nadam=use_nadam):
                a, b = (keras.Variable(np.ones(3, "float32")) for _ in range(2))
                muon = Muon(1e-2, adam_lr_ratio=0.1, use_nadam=use_nadam)
                plain = reference(1e-3)
                for i in range(5):
                    muon.apply([keras.ops.convert_to_tensor(g * (i + 1))], [a])
                    plain.apply([keras.ops.convert_to_tensor(g * (i + 1))], [b])
                np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-6)


    def test_config_round_trip(self):
        opt = Orthograd(Grokfast_EMA(Muon(
            0.02, adam_lr_ratio=0.1, use_nadam=False, weight_decay=0.01, exclude_layers=["a/"],
            exclude_embeddings=False, nesterov=False, adam_beta_1=0.8, adam_beta_2=0.99, muon_beta=0.9,
            muon_a=3.0, muon_b=-4.0, muon_c=2.0, ns_steps=3, scaling="keller", epsilon=1e-6),
            alpha=0.5, lamb=2.0))
        copy = keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(opt))
        self.assertEqual(copy.get_config(), opt.get_config())
        config = copy.base_optimizer.base_optimizer.get_config()
        for key, value in Muon().get_config().items():
            if key in inspect.signature(Muon).parameters and key != "name":
                self.assertNotEqual(config[key], value, key)


class AdamTest(unittest.TestCase):
    def test_adam_matches_keras_adamw(self):
        a, b = (keras.Variable(np.ones((3, 2), "float32")) for _ in range(2))
        ours = Adam(1e-2, weight_decay=0.1, epsilon=1e-12)
        theirs = keras.optimizers.AdamW(1e-2, beta_2=0.995, weight_decay=0.1, epsilon=1e-12)
        rng = np.random.default_rng(0)
        for _ in range(5):
            g = keras.ops.convert_to_tensor(rng.normal(size=(3, 2)), "float32")
            ours.apply([g], [a])
            theirs.apply([g], [b])
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-6)


class WeightDecayTest(unittest.TestCase):
    def test_decay_happens_exactly_once(self):
        for make in (Adam, Nadam, Muon, lambda **k: Orthograd(Muon(**k)), lambda **k: Grokfast_EMA(Adam(**k))):
            var = keras.Variable(np.ones((4, 4), "float32"))
            opt = make(learning_rate=0.1, weight_decay=0.5)
            opt.apply([keras.ops.zeros((4, 4))], [var])
            np.testing.assert_allclose(var.numpy(), 0.95, atol=1e-6, err_msg=opt.name)


    def test_excluded_variables_do_not_decay(self):
        a, b = (keras.Variable(np.ones((4, 4), "float32"), name=name) for name in ("kernel", "other"))
        opt = Muon(0.1, weight_decay=0.5)
        opt.exclude_from_weight_decay(var_names=["other"])
        opt.apply([keras.ops.zeros((4, 4))] * 2, [a, b])
        np.testing.assert_allclose(a.numpy(), 0.95, atol=1e-6)
        np.testing.assert_allclose(b.numpy(), 1.0)


class WrapperTest(unittest.TestCase):
    def test_options_belong_on_the_base_optimizer(self):
        for wrapper in (Orthograd, Grokfast_EMA):
            with self.assertRaises(TypeError):
                wrapper(Adam(), clipnorm=1.0)
            with self.assertRaises(ValueError):
                wrapper(keras.optimizers.LossScaleOptimizer(Adam()))
        var = keras.Variable(np.zeros(2, "float32"))
        Grokfast_EMA(keras.optimizers.SGD(1.0, clipnorm=1.0), lamb=0.0).apply(
            [keras.ops.convert_to_tensor([3.0, 4.0])], [var])
        np.testing.assert_allclose(var.numpy(), [-0.6, -0.8], atol=1e-6)

    def test_bad_calls_raise(self):
        a, b = (keras.Variable(np.zeros(2, "float32")) for _ in range(2))
        opt = Orthograd(Adam())
        with self.assertRaises(ValueError):
            opt.apply([keras.ops.ones(2)])
        with self.assertRaises(ValueError):
            opt.apply([keras.ops.ones(2)], [a, b])

    def test_grokfast_average_with_gradient_accumulation(self):
        var = keras.Variable(np.zeros(1, "float32"))
        opt = Grokfast_EMA(keras.optimizers.SGD(1.0, gradient_accumulation_steps=4), alpha=0.9)
        for g in (1.0, 2.0, 3.0, 4.0):
            opt.apply([keras.ops.convert_to_tensor([g])], [var])
        np.testing.assert_allclose(opt._ema_grads[0].numpy(), 1.561, atol=1e-5)

    def test_loss_scaling_on_the_base_optimizer(self):
        x, y = np.ones((8, 2), "float32"), np.ones((8, 1), "float32")
        weights = []
        for scale in (None, 1024.0):
            model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1, kernel_initializer="ones")])
            model.compile(Grokfast_EMA(keras.optimizers.SGD(0.1, loss_scale_factor=scale)), "mse")
            model.fit(x, y, epochs=2, verbose=0)
            weights.append(model.get_weights()[0])
        np.testing.assert_allclose(weights[0], weights[1], rtol=1e-4)

    def test_orthograd_gradient(self):
        rng = np.random.default_rng(0)
        w, g = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
        got = Orthograd(Adam()).filter_gradient(keras.ops.convert_to_tensor(g, "float32"),
                                                keras.Variable(w.astype("float32")))
        got = keras.ops.convert_to_numpy(got)
        self.assertAlmostEqual(float((got * w).sum()), 0, places=5)
        self.assertAlmostEqual(np.linalg.norm(got), np.linalg.norm(g), places=5)

    def test_grokfast_gradient(self):
        # SGD with a learning rate of 1 makes the weight equal to minus the summed gradients
        var = keras.Variable(np.zeros(2, "float32"))
        opt = Grokfast_EMA(keras.optimizers.SGD(1.0), alpha=0.9, lamb=2.0)
        ema, total = None, np.zeros(2)
        for i in range(4):
            g = np.array([1.0 + i, -2.0])
            opt.apply([keras.ops.convert_to_tensor(g, "float32")], [var])
            ema = g if ema is None else 0.9 * ema + 0.1 * g
            total -= g + 2.0 * ema
        np.testing.assert_allclose(var.numpy(), total, atol=1e-5)

    def test_wrapping_does_not_change_the_base_optimizer(self):
        class Unchanged(Orthograd):
            def filter_gradient(self, gradient, variable):
                return gradient

        rng = np.random.default_rng(0)
        w = rng.normal(size=(6, 6)).astype("float32")

        def make():
            schedule = keras.optimizers.schedules.ExponentialDecay(1e-2, 2, 0.5)
            return Adam(schedule, weight_decay=0.1)

        plain, wrapped = make(), Unchanged(make())
        a, b = keras.Variable(w), keras.Variable(w)
        for _ in range(5):
            g = keras.ops.convert_to_tensor(rng.normal(size=w.shape), "float32")
            plain.apply([g], [a])
            wrapped.apply([g], [b])
        self.assertEqual(int(wrapped.iterations), 5)
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-7)


def small_model():
    return keras.Sequential([
        keras.Input((8, 8, 1)),
        keras.layers.Conv2D(4, 3, name="in"),
        keras.layers.Conv2D(8, 3, activation="relu"),
        keras.layers.Flatten(),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(3, name="out")])


class ModelTest(unittest.TestCase):
    def test_fit_save_and_resume(self):
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(96, 8, 8, 1)).astype("float32"), rng.integers(0, 3, 96)
        makers = {
            "adam": lambda: Adam(1e-2), "nadam": lambda: Nadam(1e-2),
            "muon": lambda: Muon(1e-2, exclude_layers=["in/", "out/"]),
            "orthograd": lambda: Orthograd(Muon(1e-2, exclude_layers=["in/", "out/"])),
            "both": lambda: Orthograd(Grokfast_EMA(Adam(1e-3)))}
        for name, make in makers.items():
            with self.subTest(name):
                keras.utils.set_random_seed(0)
                model = small_model()
                model.compile(make(), keras.losses.SparseCategoricalCrossentropy(from_logits=True))
                history = model.fit(x, y, epochs=8, batch_size=32, verbose=0)
                self.assertLess(history.history["loss"][-1], history.history["loss"][0])

                with tempfile.TemporaryDirectory() as folder:
                    path = os.path.join(folder, "model.keras")
                    model.save(path)
                    loaded = keras.models.load_model(path)
                self.assertEqual(int(loaded.optimizer.iterations), 24)
                for m in (model, loaded):
                    m.fit(x, y, epochs=1, batch_size=96, verbose=0)
                for a, b in zip(model.get_weights(), loaded.get_weights()):
                    np.testing.assert_allclose(a, b, atol=1e-6)


class SpecialModelTest(unittest.TestCase):
    def test_embeddings_mixed_precision_and_jit(self):
        x, y = np.arange(64).reshape(16, 4) % 10, np.arange(16) % 3
        makers = {"muon": lambda: Muon(1e-2, exclude_layers=["out/"]),
                  "grokfast": lambda: Grokfast_EMA(Muon(1e-3, exclude_layers=["out/"])),
                  "orthograd": lambda: Orthograd(Adam(1e-2))}
        for policy, jit in (("float32", False), ("float32", True), ("mixed_float16", False)):
            for name, make in makers.items():
                with self.subTest(policy=policy, jit=jit, optimizer=name):
                    keras.utils.set_random_seed(0)
                    model = keras.Sequential([
                        keras.Input((4,), dtype="int32"),
                        keras.layers.Embedding(10, 8, dtype=policy), keras.layers.Flatten(dtype=policy),
                        keras.layers.Dense(16, activation="relu", dtype=policy),
                        keras.layers.Dense(3, name="out", dtype="float32")])
                    optimizer = make()
                    if policy == "mixed_float16":
                        optimizer = keras.optimizers.LossScaleOptimizer(optimizer)
                    model.compile(optimizer, keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                                  jit_compile=jit)
                    loss = model.fit(x, y, epochs=10, verbose=0).history["loss"]
                    self.assertLess(loss[-1], loss[0])


if __name__ == "__main__":
    unittest.main()
