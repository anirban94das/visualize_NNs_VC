# LLM Network Viewer

A live view of what happens inside a small language model as it picks each next
word. A personal learning project. Read this file at the start of each session.
Everything lives in `llm_viewer/` under the repo root; the other scripts in the
repo are separate tools.

## Current state (2026-12-23)

Milestone 1 is done and tested. Next is milestone 2.

1. ~~Generate one token at a time, show the top 5 candidates~~ (`generate.py`)
2. Each layer's best guess at the next word (the "logit lens")
3. A grid, words across and layers up, brighter where a layer changed the result more
4. Lines to the earlier words each word drew on. Attention weights alone don't
   prove cause: check by removing a word and seeing whether the answer changes
5. A short video of the view
6. Later: a 1B to 2B Gemma model, with features labelled by Gemma Scope

Finish and test each milestone before starting the next.

## Commands

From `llm_viewer/`:

```powershell
# One-time setup (Python 3.12)
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

.venv\Scripts\python.exe generate.py "The capital of France is" --tokens 10
.venv\Scripts\python.exe -m unittest -v
```

The first run downloads GPT-2 small (about 530 MB) into the Hugging Face cache,
outside the repo.

## How it works

- `generate_steps` in `generate.py` runs the model on the whole text, turns the
  last position's scores into probabilities, yields the top 5, adds the first
  one to the text and repeats. It always takes the most likely token, so the
  same text gives the same result.
- It rereads the whole text at every step instead of using the usual cache of
  earlier work. That is slower, but each run then holds every word at every
  layer, which the grid needs.
- A token is a word or a piece of one, and usually includes the space before it.
- GPT-2 small reads at most 1024 tokens, counting the new ones.

## Measured on the development PC (RTX 3060, 6 GB)

- GPT-2 small: 12 layers, 124 million parameters, 50,257 tokens.
- About 12 ms per token on a short sentence. At the full 1024 tokens, PyTorch
  reserved 2.8 GB of GPU memory at most.
- The tests check that the tokens equal those of Transformers' own `generate()`
  (3 sentences, 20 tokens each) and that the probabilities match a separate
  calculation.

## Working rules

- Explain each step in plain words, including why it works.
- No abstractions, settings or error handling the current step doesn't need.
- Say what is measured and what is only an analogy or a layout choice.
- The view must run in its own window and not slow the model down. Test that the
  output is the same with the view on and off.
- Read layers with PyTorch forward hooks. Don't draw every neuron.
- Check that a model fits in 6 GB before choosing it.
- Say what couldn't be run on the development PC.
- No absolute paths in docs. Don't commit videos or model files.
