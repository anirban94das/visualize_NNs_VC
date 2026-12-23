# visualize_NNs_VC_

A toy project for visualizing and diagnosing neural networks. It has two
families of standalone, drag-and-drop scripts, plus one self-contained
project in its own folder:

1. **[ZFNet-style diagnostics](#1-zfnet-style-cnn-diagnostics)** — Zeiler &
   Fergus (2014) deconvnet reconstruction, occlusion sensitivity, and
   saliency/guided backprop, adapted from an ImageNet classifier to an RL
   policy/value network (`zf_viz.py`, `visualize_cnn_diagnostics.py`).
2. **[`visualtorch` architecture renders](#2-visualtorch-architecture-diagrams)**
   — draw a model's module graph as an image (`visualize_PPO_model.py`,
   `visualize_gemma_model.py`, `visualize_qwen_moe_model.py`).
3. **[LLM viewer](#3-llm-viewer-in-progress)** (in progress) — watch a small
   language model pick each next word (`llm_viewer/`).

<table>
<tr>
<td align="center" width="33%"><a href="#1-zfnet-style-cnn-diagnostics"><img src="renders/zf_viz_guided_basic.png" width="270"></a><br><sub>What a Doom agent looks at</sub></td>
<td align="center" width="33%"><a href="#2-visualtorch-architecture-diagrams"><img src="renders/gemma_layer_render_graph_web.jpg" width="270"></a><br><sub>One Gemma 3n decoder layer</sub></td>
<td align="center" width="33%"><a href="#3-llm-viewer-in-progress"><img src="llm_viewer/images/top5_candidates.png" width="270"></a><br><sub>GPT-2's candidates for each next token</sub></td>
</tr>
</table>

Both script families were originally written against
`vizdoom_clone_project_vibecoded`'s PPO `CnnPolicy` (a `NatureCNN` — three
strided `Conv2d`+`ReLU` pairs, no pooling — feeding policy/value heads); the
transformer scripts extend the architecture-render idea to HuggingFace
`transformers` models. See `CLAUDE.md` for the full architecture notes and
`README_zf_viz.md` for `zf_viz.py`'s complete flag reference.

---

## 1. ZFNet-style CNN diagnostics

| Paper section | Technique | What it answers here |
|---|---|---|
| §2.1 (Fig. 1, 2, 4) | **Deconvnet** | "What input pattern caused this feature-map channel to fire?" Reconstructs a chosen conv-layer channel's activation back to pixel space. |
| §4.2 (Fig. 6) | **Occlusion sensitivity** | "Which part of the screen is the agent actually using?" Slides a gray patch over the frame and tracks how much each action's probability / the value estimate drops. |
| — (not in paper) | **Saliency / guided backprop** | Gradient-based alternative to deconvnet — a cheaper cross-check on a network this shallow. |

"Class probability" in the paper becomes **action probability** (policy
head) and **value estimate** (critic head), since this is an RL
policy/value network, not a softmax classifier. The target `NatureCNN` has
no max-pooling, so the paper's per-layer "unpool → rectify → filter"
collapses to "rectify → filter" throughout.

These are from `visualize_cnn_diagnostics.py`, with a trained PPO agent on
`basic.wad`. For the same techniques drawn by `zf_viz.py`, see
[`README_zf_viz.md`](README_zf_viz.md).

<table>
<tr>
<td align="center"><img src="renders/cnn_diagnostics_deconv_basic.png" width="400"><br><sub>Deconvnet reconstruction</sub></td>
<td align="center"><img src="renders/cnn_diagnostics_occlusion_basic.png" width="400"><br><sub>Occlusion sensitivity</sub></td>
</tr>
<tr>
<td align="center"><img src="renders/cnn_diagnostics_saliency_basic.png" width="400"><br><sub>Vanilla saliency</sub></td>
<td align="center"><img src="renders/cnn_diagnostics_guided_basic.png" width="400"><br><sub>Guided backprop</sub></td>
</tr>
</table>

```
python zf_viz.py --technique all                                     # shape sanity-check, no model needed
python visualize_cnn_diagnostics.py                                  # same, with the other script
python zf_viz.py --model models/latest/ppo_basic.zip --image frame.npy --technique all
```

`frame.npy` is a saved game frame;
[how to capture one](README_zf_viz.md#capture-real-frames). The options that
grab a frame directly (`--live` in `zf_viz.py`, `--env` in
`visualize_cnn_diagnostics.py`) currently fail: they import
`envs/basic_env.py` and `envs/deadly_corridor_env.py`, which the sibling
project no longer has.

## 2. `visualtorch` architecture diagrams

Each script wraps its target model (or one representative sub-module) so
`forward()` takes a single tensor in and returns a single tensor out, then
renders the module graph with [`visualtorch`](https://github.com/hiddenstateresearch/visualtorch).
Click a transformer graph to open it at full resolution.

### PPO `CnnPolicy` (NatureCNN → action head)

The original of the three; renders the actor branch used by the ZFNet
diagnostics above.

<table>
<tr>
<td align="center"><img src="renders/ppo_actor_render_basic.png" width="400"><br><sub>basic.wad</sub></td>
<td align="center"><img src="renders/ppo_actor_render_deadly_corridor.png" width="400"><br><sub>deadly_corridor.wad</sub></td>
</tr>
</table>

```
python visualize_PPO_model.py --model models/latest/ppo_basic.zip --style flow
```

### Gemma 3n E4B (text decoder)

An untrained `Gemma3nTextModel` built from `transformers`' config — no
download or real weights needed. The full 35-layer E4B backbone
instantiates and runs a forward pass fine, but `visualtorch` OOMs trying to
render that many unrolled skip-connections (AltUp ×4, LAuReL, per-layer
inputs), so the default scope is **one decoder layer**; `--tiny` shrinks
width/depth enough to render the full backbone instead.

<table>
<tr>
<td align="center"><a href="renders/gemma_layer_render_graph.png"><img src="renders/gemma_layer_render_graph_web.jpg" width="400"></a><br><sub>One E4B decoder layer (graph style)</sub></td>
<td align="center"><img src="renders/gemma_layer_render_flow.png" width="400"><br><sub>One E4B decoder layer (flow style)</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><a href="renders/gemma_backbone_tiny_render_graph.png"><img src="renders/gemma_backbone_tiny_render_graph_web.jpg" width="600"></a><br><sub>Full backbone, shrunk to 2 layers (--tiny)</sub></td>
</tr>
</table>

```
python visualize_gemma_model.py --style graph                # one decoder layer (default)
python visualize_gemma_model.py --scope backbone --tiny       # full depth, shrunk width
```

### Qwen3-MoE (decoder layer)

Same recipe applied to a `Qwen3MoeDecoderLayer`. In this `transformers`
version the MoE block (`gate` + `experts`) stores every expert's weights as
raw `nn.Parameter` tensors sliced with `F.linear` rather than per-expert
submodules, so `visualtorch` always draws exactly two leaf nodes for the
whole MoE block — regardless of expert count (8 in the reduced config below,
128 with `--real`).

<table>
<tr>
<td align="center"><a href="renders/qwen_moe_layer_real_render_graph.png"><img src="renders/qwen_moe_layer_real_render_graph_web.jpg" width="400"></a><br><sub>One real-dims layer (128 experts, top-8)</sub></td>
<td align="center"><a href="renders/qwen_moe_layer_reduced_render_graph.png"><img src="renders/qwen_moe_layer_reduced_render_graph_web.jpg" width="400"></a><br><sub>One reduced-config layer</sub></td>
</tr>
<tr>
<td align="center"><img src="renders/qwen_moe_layer_reduced_render_flow.png" width="400"><br><sub>Reduced-config layer (flow style)</sub></td>
<td align="center"><a href="renders/qwen_moe_backbone_reduced_render_graph.png"><img src="renders/qwen_moe_backbone_reduced_render_graph_web.jpg" width="400"></a><br><sub>Reduced backbone (2 layers)</sub></td>
</tr>
</table>

```
python visualize_qwen_moe_model.py --style graph              # reduced config, one layer (default)
python visualize_qwen_moe_model.py --real --style graph       # true Qwen3-MoE dims
```

### Known `visualtorch` (1.2.1) limitations these scripts work around

- No way to pass an explicit input tensor — only `input_shape`, which is
  filled with `torch.rand()` (floats). Token-ID models derive valid ids from
  the traced float tensor instead: `input_ids = (x * 0).long() + k`.
- Render styles are `graph` / `flow` / `lenet` (no `layered`). `graph` is
  the only legible style for transformers; `flow` suits the CNN case.
- Full transformer backbones trace and run fine but blow up PIL's canvas
  allocation on render — hence rendering one representative layer instead.

## 3. LLM viewer (in progress)

`llm_viewer/` is building towards a live view of what happens inside a small
language model as it picks each next word. So far, GPT-2 small continues a
sentence one token at a time and shows the 5 candidates it rated highest at
each step. The first one is always added to the text:

![GPT-2 small's five most likely next tokens at each of five steps](llm_viewer/images/top5_candidates.png)

The same run in the terminal:

```
> python generate.py "The capital of France is" --tokens 5
Input tokens: ['The', ' capital', ' of', ' France', ' is']
  1. ' the' 8.5%  ' now' 4.8%  ' a' 4.6%  ' France' 3.2%  ' Paris' 3.2%
  2. ' capital' 17.0%  ' city' 3.4%  ' French' 2.4%  ' most' 2.2%  ' largest' 2.2%
  3. ' of' 92.7%  ',' 1.9%  ' city' 1.4%  ' and' 0.6%  '.' 0.6%
  4. ' the' 28.3%  ' France' 20.3%  ' a' 5.8%  ' Europe' 1.4%  ' French' 1.3%
  5. ' French' 13.7%  ' Republic' 5.2%  ' European' 3.6%  ' United' 3.5%  ' world' 3.2%

The capital of France is the capital of the French
```

The "logit lens" shows what the model would say if it stopped after each
layer. Here the early layers just repeat the last word, and the model's
final answer takes over from layer 8:

```
> python logit_lens.py "The capital of France is the capital" --tokens 1
'The capital of France is the capital'
  layer 12   92.7%  ' of'
  layer 11   99.8%  ' of'
  layer 10   88.9%  ' of'
  layer  9   58.9%  ' of'
  layer  8   54.3%  ' of'
  layer  7   67.7%  ' city'
  layer  6   78.1%  ' city'
  layer  5   74.2%  ' city'
  layer  4   78.8%  ' capital'
  layer  3   97.8%  ' capital'
  layer  2   99.7%  ' capital'
  layer  1  100.0%  ' capital'

The capital of France is the capital of
```

Next is a small mixture-of-experts model, showing which experts handle each
word. See
[`llm_viewer/README.md`](llm_viewer/README.md) for how it works and all the
milestones.

Unlike the scripts above, it has its own virtualenv, pinned dependencies and
tests. From `llm_viewer/`, with Python 3.12 on Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe generate.py "The capital of France is" --tokens 10
.venv\Scripts\python.exe logit_lens.py "The capital of France is" --tokens 3
.venv\Scripts\python.exe -m unittest -v
```

The first run downloads GPT-2 small (about 530 MB) into the Hugging Face
cache. It uses the GPU when one is available and the CPU otherwise.

---

## Requirements

`llm_viewer/` has its own `requirements.txt`. For the standalone scripts:

| To run | You need |
|---|---|
| ZFNet diagnostics, untrained network | `torch`, `numpy`, `matplotlib` |
| `visualize_PPO_model.py`, untrained network | `torch`, `matplotlib`, `visualtorch` |
| Gemma / Qwen renders | `torch`, `visualtorch`, `transformers` |
| Any script with a real PPO model (`--model`) | also `stable-baselines3` |
| Capturing real ViZDoom frames | the sibling project itself, with its virtualenv |

These are expected to come from the sibling
`vizdoom_clone_project_vibecoded` project's virtualenv rather than one in
this repo.

See `CLAUDE.md` for the full internal architecture of each script family.
