# Third-party sources and distribution scope

Project code: MIT, [LICENSE](../LICENSE). Compact ACT/diffusion code is an independent adaptation; references below are credited, not claimed as exact reproductions. Installed libraries and model weights retain their own licenses. This repository does not vendor their runtime source or pretrained weights.

| Source | License | Used for |
|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco/blob/main/LICENSE) | Apache-2.0 | Physics and official Windows bindings |
| [robosuite](https://github.com/ARISE-Initiative/robosuite/blob/master/LICENSE) | MIT and bundled asset notices | Panda, assets, OSC, rendering; custom task derives from Lift |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-style and bundled third-party notices | Optimization/inference |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3/blob/master/LICENSE) | MIT | Actual PPO implementation |
| [LeRobot](https://github.com/huggingface/lerobot/blob/main/LICENSE) | Apache-2.0 | Native dataset writer and authentic SmolVLA |
| [ACT](https://github.com/tonyzhaozh/act) | See upstream MIT license | CVAE/action-chunk architectural reference |
| [Diffusion Policy](https://github.com/real-stanford/diffusion_policy/blob/main/LICENSE) | MIT | Conditional action-diffusion reference |
| [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) | MIT | Point-cloud diffusion architecture reference |
| [SmolVLA base](https://huggingface.co/lerobot/smolvla_base) | Apache-2.0 model card | Pinned authentic pretrained base |
| [SmolVLM2 500M](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) | Apache-2.0 model card | Base VLM configuration/tokenizer, pinned revision |
| [ONNX](https://github.com/onnx/onnx) / [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Apache-2.0 / MIT | FP32 temporal-denoiser export and runtime |

The VLA environment's robosuite wheel only changes dependency metadata. Upstream runtime/assets/license files remain byte-identical; the build manifest records both wheel hashes. Do not use that wheel to claim support for excluded Mink whole-body IK. The GitHub presentation distributes project source and a compact self-trained V2 EMA checkpoint; it excludes the full dataset, VLA base/cache/adapter and installed third-party runtimes. Further dataset/weights distribution must retain upstream asset/model license notices and the dataset/model cards.

Dependency inventories are pinned in both requirements locks; the official version/license audit is `docs/upstream_audit.json`. Installation fetches normal upstream distributions with their bundled notices. No access token or secret is required for these public sources.

## V5 series speech evaluations

| Source | Terms | Public evidence in this repository |
| --- | --- | --- |
| [eSpeak NG](https://github.com/espeak-ng/espeak-ng) | GPL-3.0-or-later | Synthesis recipe and metrics. The executable and generated audio are kept in the local environment. |
| [Vosk models](https://alphacephei.com/vosk/models) | Apache-2.0 for the two pinned small English and Dutch models | Model names and checksums. Reproduction fetches the models from upstream. |
| [Speech Commands v0.02](https://arxiv.org/abs/1804.03209), Pete Warden and Google | CC BY 4.0 | Test selection metadata and derived V5.1 metrics. |
| [Timers and Such v1.0](https://zenodo.org/records/4623772), Loren Lugosch | CC0 | Test selection metadata and derived V5.1 metrics. |
| [GRABO](https://www.esat.kuleuven.be/psi/speech/downloads), KU Leuven | Use subject to keeping speakers unidentifiable and unrecognisable in derived products | V5.2 contains pseudonymous case indices, semantic ranks and aggregated scores. Audio, voice samples and acoustic weights are excluded from the repository. |
