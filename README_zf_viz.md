# zf_viz.py — Zeiler & Fergus visualization for the vizdoom PPO agent

Implements the diagnostic tools from Zeiler & Fergus, *Visualizing and
Understanding Convolutional Networks* (ECCV 2014), applied to
`vizdoom_clone_project_vibecoded`'s CNN policy instead of an ImageNet
classifier.

## What each technique shows, mapped to the paper

| Paper section | Technique | What it answers here |
|---|---|---|
| §2.1 (Fig. 1, 2, 4) | **Deconvnet** | "What input pattern caused this feature-map channel to fire?" Reconstructs a chosen conv-layer channel's activation back to pixel space. |
| §4.2 (Fig. 6) | **Occlusion sensitivity** | "Which part of the screen is the agent actually using?" Slides a gray patch over the frame and tracks how each action's probability / the value estimate changes. |
| — (not in paper) | **Saliency / guided backprop** | Gradient-based alternative to deconvnet — cheaper, useful as a cross-check on a network this shallow. |

One deliberate deviation from the paper: the original deconvnet inverts
**max-pooling** using stored switches. This project's `NatureCNN` (three
strided convs, no pooling at all — see `visualize_PPO_model.py` in the repo)
has nothing to invert there, so that step is simply skipped; the rectify +
transposed-conv steps are implemented exactly as described.

"Class probability" in the paper becomes **action probability** (from the
policy head) and **value estimate** (from the critic head), since this is
an RL policy/value network, not a softmax classifier.

![Guided backprop on a trained agent](renders/zf_viz_guided_basic.png)

All the pictures here come from one trained agent (`ppo_basic.zip`) on
`basic.wad`. In this frame the monster is to the right, and the agent gives
`MOVE_RIGHT` a 97% probability. Guided backprop lights up around the monster.

## Setup

Copy `zf_viz.py` into the root of the sibling ViZDoom project
(`vizdoom_vbcd_proj_v2`, the newer checkout of
`vizdoom_clone_project_vibecoded`). It only needs `torch`, `numpy`, and
`matplotlib` — all already in that project's `requirements.txt`. `stable-baselines3` / `vizdoom` / `gymnasium` are
imported lazily, only if you use `--model` / `--live`.

Commands below run from that repo's root, with its virtualenv.

## Quick check (no trained model, no vizdoom needed)

```
.venv\Scripts\python.exe zf_viz.py --technique all
```

Runs everything against a fresh untrained network and a random noise frame
— confirms the shapes line up before you point it at anything real. Output
goes to `viz_out/zf_*.png`.

## Capture real frames

Run this from the sibling project's root. It plays the trained agent for 200
steps and saves the 4-frame stacks the network sees:

```python
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from levels import get_level

level = get_level("basic")
env = VecFrameStack(DummyVecEnv([level.make_env]), n_stack=4)
model = PPO.load(level.model_path, device="cpu")

obs, frames = env.reset(), []
for _ in range(200):
    frames.append(obs[0].transpose(2, 0, 1))  # (84, 84, 4) -> (4, 84, 84)
    action, _ = model.predict(obs, deterministic=False)
    obs, _, _, _ = env.step(action)
env.close()

np.save("frames.npy", np.stack(frames))  # for --frames
np.save("frame.npy", frames[5])          # for --image
```

If it stops with "the ViZDoom engine ... did not start within 30s", run it
again: the engine occasionally hangs on launch.

`--live basic` and `--live deadly_corridor` were meant to grab a frame without
this step, but **they currently fail**: they import `envs/basic_env.py` and
`envs/deadly_corridor_env.py`, which the sibling project no longer has.

## Against a trained model

```
.venv\Scripts\python.exe zf_viz.py --model models/latest/ppo_basic.zip --image frame.npy --technique all --out viz_out/basic
```

- `--model` loads the real trained `CnnPolicy` (same loading path as
  `visualize_PPO_model.py`'s `--model` flag) so the action count and
  weights are correct instead of the untrained defaults.
- `--image` is one saved frame, or a 4-frame stack as captured above.
- Swap `--technique all` for `deconv`, `occlusion`, `saliency`, or `guided`
  to run just one.

## Deconvnet on a specific channel

```
.venv\Scripts\python.exe zf_viz.py --model models/latest/ppo_basic.zip --image frame.npy \
    --technique deconv --layer 2 --channel 10 --out viz_out/basic
```

`--layer` is 0, 1, or 2 (the three conv layers). `--channel` picks which of
that layer's feature maps (32 / 64 / 64 channels respectively) to
reconstruct. Without `--frames`, it reconstructs from the single `--image`
frame's strongest activation location for that channel.

### Top-9 grid (matches paper Fig. 2 exactly)

The paper's headline visualization is the *top 9 activations across many
images* for one feature map, not just one frame. To reproduce that, use
`frames.npy` from [Capture real frames](#capture-real-frames)
(shape `(N, 4, 84, 84)`):

```
.venv\Scripts\python.exe zf_viz.py --model models/latest/ppo_basic.zip \
    --frames frames.npy --technique deconv --layer 2 --channel 10 --top-k 9 \
    --out viz_out/basic
```

This scans every frame for its strongest activation of that channel, keeps
the top 9, and reconstructs each — directly comparable to Fig. 2 in the
paper. It also prints that it is "using a random noise frame"; ignore that
here, since the grid is built from `--frames`.

<img src="renders/zf_viz_deconv_top9_basic.png" width="520" alt="Top 9 reconstructions for layer 2, channel 10">

Layer 2, channel 10, over 200 frames. The textured square is the part of the
screen that one activation can see; the flat area around it had no influence.

## Occlusion sensitivity

```
.venv\Scripts\python.exe zf_viz.py --model models/latest/ppo_basic.zip --image frame.npy \
    --technique occlusion --patch-size 8 --stride 4 --out viz_out/basic
```

![Occlusion sensitivity for the value estimate and each action](renders/zf_viz_occlusion_basic.png)

One panel for the value estimate, then one per action, overlaid on the input
frame — the analogue of Fig. 6's `(d)` and `(e)` panels. Each pixel shows the
output **when the patch covers that spot**: blue is low, red is high. So for
the action the agent prefers, blue marks what it relies on. Each panel has its
own color scale, so don't compare colors between panels.

Here the actions are 0 nothing, 1 `ATTACK`, 2 `MOVE_RIGHT`, 3 `MOVE_LEFT`.
Covering the area around the monster makes `MOVE_RIGHT` collapse (blue) and
`MOVE_LEFT` take over (red).

Smaller `--patch-size` / `--stride` gives a finer-grained but slower map.

## Saliency / guided backprop

```
.venv\Scripts\python.exe zf_viz.py --model models/latest/ppo_basic.zip --image frame.npy \
    --technique guided --action 2 --out viz_out/basic
```

`--action` picks which action's logit to backprop from (default: whatever
the policy's current argmax action is). `guided` (guided backprop) usually
gives a visually cleaner map than `saliency` (vanilla gradient) — try both.

| Vanilla saliency | Guided backprop |
|---|---|
| ![Vanilla saliency](renders/zf_viz_saliency_basic.png) | ![Guided backprop](renders/zf_viz_guided_basic.png) |

## Extending

Everything in `zf_viz.py` operates on plain `nn.Module` pieces
(`WrappedPolicy.cnn` + a `head` callable), not on stable-baselines3 types
directly, so it'll work on any Conv2d/ReLU-only conv stack (no pooling) —
including, per this project's stated end goal, other open-source model
architectures beyond this one, as long as you write a loader function like
`load_sb3_policy()` for the new model's format.
