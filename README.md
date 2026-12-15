<img src="assets/meanflow.gif" width="2000">

# MeanFlow

PyTorch implementation of [Mean Flows for One-step Generative Modeling](https://arxiv.org/pdf/2505.13447) (MeanFlow) and [Improved Mean Flows](https://arxiv.org/abs/2512.02012) (iMF).

> **Note:** Unofficial implementation, based on the papers above and the official JAX repo [imeanflow](https://github.com/Lyy-iiis/imeanflow).

> Contributions and feedback are welcome! Feel free to open an issue or pull request.

## Updates

**2026.12.15**
  - All configs default to 2,500 FM warmup steps to train both heads to predict instantaneous velocity before MeanFlow training begins. Set `fm_warmup_steps=0` to skip warmup.
  - Set `jvp_method="finite_difference"` to approximate `dudt` with two forward passes in place of the autograd JVP. This makes it easier to use Flash Attention and FSDP without custom Triton kernels. See [the MNIST example](configs/mnist_fd.py).

**2026.06.13**
  - MeanFlow and iMF training (`meanflow.mode`: `"meanflow"` / `"i-meanflow"`)
  - Dual-head DiT: `u` for MeanFlow, `v` for flow matching
  - CFG scale as model input with CFG distillation (`cfg_scale`; `None` to disable)
  - JVP under `no_grad` for `dudt` only; separate grad-enabled forward pass for optimization
  - Config-based training for MNIST, CIFAR-10, and ImageNet latent

## Usage

`i-meanflow` (`meanflow.mode: "i-meanflow"`) is more stable and recommended for your projects. `meanflow` mode is kept for reference.

```bash
pip install torch accelerate torchvision einops tqdm diffusers timm
```

```bash
# single GPU
python train.py --config configs/mnist.py

# custom run name
python train.py --config configs/cifar10.py --run_suffix exp1

# multi-GPU
accelerate launch --num_processes 2 train.py --config configs/mnist.py
```

### Finite-difference JVP

Use an `_fd.py` config to estimate `dudt` with two forward passes. This enables Flash Attention on supported GPUs with BF16 or FP16 and requires no custom Triton kernels.

```bash
# Single GPU
python train.py --config configs/mnist_fd.py

# Two GPUs
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 train.py --config configs/mnist_fd.py
```

To switch an existing config while keeping its training schedule, add this line after the `config` definition:

```python
config["meanflow"].update(jvp_method="finite_difference", jvp_dt=0.005)
```

The MNIST FD example runs for 10,000 steps. The original MNIST config runs for 200,000 steps.

### Training configs

| Dataset | Autograd JVP | Finite-difference JVP |
|---------|--------------|-----------------------|
| MNIST | `configs/mnist.py` | `configs/mnist_fd.py` |
| CIFAR-10 | `configs/cifar10.py` | `configs/cifar10_fd.py` |
| ImageNet (latent, VAE) | `configs/imagenet_latent.py` | `configs/imagenet_latent_fd.py` |

Common config fields: `n_steps`, `batch_size`, `grad_clip`, `mixed_precision`, `meanflow.mode`, `meanflow.cfg_scale`.

The example configs start with 2,500 FM-only steps, included in `n_steps`. Both heads learn the same velocity at `r=t` and `w=1` in one forward pass, skipping CFG targets and JVP. Set `fm_warmup_steps=0` to disable this independently of learning-rate warmup.

Training logs are saved to `logs/{run_name}/`:

```
logs/{run_name}/
├── config.py
├── train.log      # loss, FM/MF loss, MF_V_MSE, grad norm, LR
├── images/
└── ckpts/
```

## Examples

**MNIST** — 10k steps, 1-step sample:

![MNIST](assets/mnist_10k.png)

**MNIST** — 6k steps, 1-step CFG (w=2.0):

![MNIST-cfg](assets/mnist_6k_cfg2.png)

**CIFAR-10** — 200k steps, 1-step CFG (w=2.0):

![CIFAR-10-cfg](assets/cfg_200k_cfg2.png)

## TODO

- [x] Basic training and inference
- [x] Multi-GPU via Accelerate
- [x] Classifier-Free Guidance
- [x] Latent image training
- [x] Improved MeanFlow (iMF)
- [x] Finite-difference JVP + Flash Attention

## JVP and Flash Attention

- `autograd` (default) computes the JVP with Flash Attention disabled.
- `finite_difference` estimates the JVP with two forward passes and enables Flash Attention on supported GPUs with FP16 or BF16. No custom Triton kernels are required.

## Acknowledgement

Building upon [Just-a-DiT](https://github.com/ArchiMickey/Just-a-DiT) and [EzAudio](https://github.com/haidog-yaqub/EzAudio).

iMF support is based on the official JAX repo [imeanflow](https://github.com/Lyy-iiis/imeanflow). Thanks to the authors for releasing their code.

## Research projects built on this repository

- [MeanAudio](https://github.com/xiquan-li/MeanAudio): fast text-to-audio generation with Mean Flows. See [the paper](https://arxiv.org/abs/2508.06098).
- [MeanVC](https://github.com/ASLP-lab/MeanVC): lightweight streaming zero-shot voice conversion. See [the paper](https://arxiv.org/abs/2510.08392).

## Like This Project?

If you find this repo helpful, consider dropping a ⭐, it really helps!

## Citation

If you find this repository useful in your research or projects, please consider citing the original MeanFlow papers as well as this implementation.

### MeanFlow

```bibtex
@article{geng2025meanflow,
  title={Mean Flows for One-step Generative Modeling},
  author={Geng, Zhengyang and Shechtman, Eli and Kolter, J. Zico and He, Kaiming},
  journal={arXiv preprint arXiv:2505.13447},
  year={2025}
}
```

### Improved MeanFlow

```bibtex
@article{geng2025improved,
  title={Improved Mean Flows: On the Challenges of Fastforward Generative Models},
  author={Geng, Zhengyang and Lu, Yiyang and Wu, Zongze and Shechtman, Eli and Kolter, J. Zico and He, Kaiming},
  journal={arXiv preprint arXiv:2512.02012},
  year={2025}
}
```

### This Repository

```bibtex
@misc{meanflow_pytorch,
  title={MeanFlow: Unofficial PyTorch Implementation},
  author={haidog-yaqub},
  year={2025},
  howpublished={\url{https://github.com/haidog-yaqub/MeanFlow}},
}
```
