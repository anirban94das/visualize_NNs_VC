# LLM viewer

Watch a small language model pick each next word. A personal learning project,
built in milestones; the first two are done.

![GPT-2 small's five most likely next tokens at each of five steps](images/top5_candidates.png)

GPT-2 small reads the text, gives every token in its vocabulary a probability,
and the most likely one is added to the text. Then it reads the longer text and
does it again. A token is a word or a piece of one.

The first step shows why this is worth watching: "Paris" is only the fifth
candidate, at 3.2%.

## Run it

With Python 3.12 on Windows, from this folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe generate.py "The capital of France is" --tokens 5
```

The first run downloads GPT-2 small (about 530 MB) into the Hugging Face cache.
It uses the GPU when one is available and the CPU otherwise. The output is text;
the picture above was drawn separately from the same numbers:

```
Input tokens: ['The', ' capital', ' of', ' France', ' is']
  1. ' the' 8.5%  ' now' 4.8%  ' a' 4.6%  ' France' 3.2%  ' Paris' 3.2%
  2. ' capital' 17.0%  ' city' 3.4%  ' French' 2.4%  ' most' 2.2%  ' largest' 2.2%
  3. ' of' 92.7%  ',' 1.9%  ' city' 1.4%  ' and' 0.6%  '.' 0.6%
  4. ' the' 28.3%  ' France' 20.3%  ' a' 5.8%  ' Europe' 1.4%  ' French' 1.3%
  5. ' French' 13.7%  ' Republic' 5.2%  ' European' 3.6%  ' United' 3.5%  ' world' 3.2%

The capital of France is the capital of the French
```

The same text always gives the same result, because the most likely token is
always chosen. The text and the new tokens together can be at most 1024 tokens.

## See each layer's guess

```powershell
.venv\Scripts\python.exe logit_lens.py "The capital of France is the capital" --tokens 1
```

GPT-2 small is a stack of 12 layers, and normally only the last one's result is
turned into a next token. The "logit lens" does that for every layer, to show
what the model would say if it stopped there:

```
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
```

Read it from the bottom up. Layer 12 is the model's real answer. The others are
a reading aid: those layers were never trained to be read this way.

## Test it

```powershell
.venv\Scripts\python.exe -m unittest -v
```

The tests check that the chosen tokens match those of Transformers' own
`generate()`, that the probabilities match a separate calculation, and that
watching the layers doesn't change the output.

## Milestones

- [x] Generate one token at a time and show the top 5 candidates
- [x] Each layer's best guess at the next word (the "logit lens")
- [ ] The same on a small mixture-of-experts model, plus which experts each word was sent to
- [ ] A grid, words across and layers up, brighter where a layer changed the result more
- [ ] Lines to the earlier words each word drew on
- [ ] A short video of the view
- [ ] Later: a 1B to 2B Gemma model, with features labelled by Gemma Scope

[`CLAUDE.md`](CLAUDE.md) has the design notes, measurements and working rules.
