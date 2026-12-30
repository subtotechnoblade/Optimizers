# Optimizers

Muon, Adam and Nadam written as Keras 3 optimizers, plus two gradient filters (OrthoGrad and Grokfast) that wrap any Keras optimizer. I started this project to learn how the published methods work.

| File | What it is |
|---|---|
| `muon.py` | Muon for hidden weight matrices, with Adam or Nadam for everything else |
| `adam.py`, `nadam.py` | Adam and Nadam with decoupled weight decay |
| `ortho_grad.py` | OrthoGrad: removes the part of each gradient that points along the weights |
| `grok_fast.py` | Grokfast-EMA: adds a slow moving average of past gradients |
| `gradient_filter.py` | The shared wrapper behind the two filters |

## Muon

Muon keeps a running average of the gradients, like SGD with momentum. Then it orthogonalizes the update, so every direction the gradients point in gets a step of roughly the same size. It does this with a few matrix multiplications (Newton-Schulz iteration) instead of an SVD.

```python
import keras
from muon import Muon

model = keras.Sequential([
    keras.Input((64,)),
    keras.layers.Dense(64, activation="relu", name="first"),
    keras.layers.Dense(512, activation="relu"),
    keras.layers.Dense(512, activation="relu"),
    keras.layers.Dense(10, name="last"),
])
model.compile(optimizer=Muon(1e-3, exclude_layers=["first/", "last/"]),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
```

- **Muon runs on 2D and 4D weights**, which means Dense and Conv2D kernels in most models. Biases, normalization layers, embeddings and 3D attention kernels use Nadam, or Adam with `use_nadam=False`. Add layers like LSTM, Conv2DTranspose and DepthwiseConv2D to `exclude_layers`.
- **List your first and last layers in `exclude_layers`.** Muon is meant for hidden layers. The names are regex patterns, so `"last/"` is safer than `"last"`.
- **`scaling="moonlight"`** (the default) sizes each step so that Adam-like learning rates work. **`scaling="keller"`** is the original version, which wants a learning rate around 0.02.
- `adam_lr_ratio` sets the Adam learning rate as a fraction of Muon's.

Newer versions of Keras include their own `keras.optimizers.Muon`. This one also handles Conv2D kernels and offers both scalings.

## OrthoGrad and Grokfast

These change the gradient, then pass it to the optimizer they wrap.

```python
import keras
from grok_fast import Grokfast_EMA
from ortho_grad import Orthograd

ortho_adam = Orthograd(keras.optimizers.Adam(1e-3))
grokfast_adam = Grokfast_EMA(keras.optimizers.Adam(1e-3), alpha=0.99, lamb=5.0)
```

Set options like `clipnorm` and `weight_decay` on the optimizer inside, not on the wrapper.

OrthoGrad only makes the *gradient* orthogonal to the weights. Adam, Muon, momentum and weight decay all change the update afterwards, so the final step is only exactly orthogonal with plain SGD.

## Install and test

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests compare Muon with a NumPy copy of the published update, and with the Muon built into Keras 3.13 or newer (skipped on older versions, including the pinned 3.9.0). They also compare Adam with Keras' AdamW, check that weight decay is applied only once, and check that a saved model resumes training correctly.

To train on MNIST, run `python -m results.mnist_test` from the main folder.

## What was wrong in the old version

- The Nesterov step in Muon used the momentum where it needed `muon_beta`, so the current gradient counted far too much.
- Step sizes were scaled by input size over output size instead of the other way around, because Keras stores its weights the opposite way from PyTorch.
- Convolution kernels were flattened to (height, everything else) instead of (everything else, output channels).
- Muon applied weight decay twice when used on its own.
- Wrapped optimizers never counted their steps, so Adam's bias correction was stuck at step 1. Wrapped Adam also skipped its weight decay.

I haven't shown that any of these train faster than AdamW, so I don't claim that.

## References

- [Muon](https://kellerjordan.github.io/posts/muon/), Jordan et al., 2024
- [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (Moonlight scaling), Liu et al., 2025
- [Grokking at the Edge of Numerical Stability](https://arxiv.org/abs/2501.04697) (OrthoGrad), Prieto et al., 2025
- [Grokfast](https://arxiv.org/abs/2405.20233), Lee et al., 2024
