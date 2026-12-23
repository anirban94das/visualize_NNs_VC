# LLM Network Viewer

A live view of what happens inside a small language model as it picks each next
word. A personal learning project. Read this file at the start of each session.
Everything lives in `llm_viewer/` under the repo root; the other scripts in the
repo are separate tools.

## Current state (2026-12-23)

Milestones 1 and 2 are done and tested. Next is milestone 3.

1. ~~Generate one token at a time, show the top 5 candidates~~ (`generate.py`)
2. ~~Each layer's best guess at the next word (the "logit lens")~~ (`logit_lens.py`)
3. The same on a mixture-of-experts model, Granite 3.1 1B-A400M, plus which
   experts each word was sent to. Its weights are 2.7 GB at 16 bits; measure
   the memory it really uses first
4. A grid, words across and layers up, brighter where a layer changed the result more
5. Lines to the earlier words each word drew on. Attention weights alone don't
   prove cause: check by removing a word and seeing whether the answer changes
6. A short video of the view
7. Later: a 1B to 2B Gemma model, with features labelled by Gemma Scope

Finish and test each milestone before starting the next.

## Commands

From `llm_viewer/`:

```powershell
# One-time setup (Python 3.12)
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

.venv\Scripts\python.exe generate.py "The capital of France is" --tokens 10
.venv\Scripts\python.exe logit_lens.py "The capital of France is" --tokens 3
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
- `watch_layers` in `logit_lens.py` puts a forward hook on each layer to keep
  its latest output. `layer_guesses` then runs GPT-2's own last two steps
  (`ln_f`, `lm_head`) on every layer instead of only the last. That works
  because each layer adds to the same 768 numbers per token.
- The last layer's guess is the model's real answer. The earlier ones are a
  reading aid: those layers were never trained to be read this way, so a
  confident early guess isn't proof the model "believed" it.
- A token is a word or a piece of one, and usually includes the space before it.
- GPT-2 small reads at most 1024 tokens, counting the new ones.

## Measured on the development PC (RTX 3060, 6 GB)

- GPT-2 small: 12 layers, 124 million parameters, 50,257 tokens.
- About 12 ms per token on a short sentence. At the full 1024 tokens, PyTorch
  reserved 2.8 GB of GPU memory at most.
- With the logit lens on, about 15 ms per token instead of 13 (medians, 5 to
  24 tokens of text).
- The tests check that the tokens equal those of Transformers' own `generate()`
  (3 sentences, 20 tokens each) and that the probabilities match a separate
  calculation. For the lens, they check that the output is identical with it on
  and off, that the last layer's guess is the model's answer, and that all 12
  layers match a separate calculation.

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
