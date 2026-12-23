"""Milestone 2: as GPT-2 small picks each next token, show what every layer
would have picked (the "logit lens").

    python logit_lens.py "The capital of France is" --tokens 3
"""

import argparse

import torch

from generate import generate_steps, load_model


def watch_layers(model):
    """Keep each layer's latest output. Returns (outputs, hooks).

    PyTorch calls a forward hook each time a layer finishes. Ours only looks:
    it returns nothing, so the model carries on with its own numbers.
    outputs[i] has one row of 768 numbers per token in the text.
    """
    layers = model.transformer.h
    outputs = [None] * len(layers)

    def save_to(i):
        def hook(layer, inputs, output):
            outputs[i] = output[0]
        return hook

    return outputs, [layer.register_forward_hook(save_to(i)) for i, layer in enumerate(layers)]


@torch.inference_mode()
def layer_guesses(model, outputs):
    """Return each layer's best guess at the next token as (token id, probability)."""
    # Only the last token's row is about the token that comes next.
    rows = torch.stack([output[-1] for output in outputs])
    # GPT-2 finishes by rescaling the last layer's row (ln_f) and scoring every
    # token against it (lm_head). Every layer adds to the same 768 numbers, so
    # the same two steps can be tried on the earlier layers too.
    scores = model.lm_head(model.transformer.ln_f(rows))
    best = scores.softmax(dim=-1).max(dim=-1)
    return list(zip(best.indices.tolist(), best.values.tolist()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--tokens", type=int, default=3)
    args = parser.parse_args()

    tokenizer, model = load_model()
    token_ids = tokenizer.encode(args.text)
    outputs, _ = watch_layers(model)

    # generate_steps pauses after each token, so outputs belongs to that step.
    for top5 in generate_steps(model, token_ids, args.tokens):
        print(f"\n{tokenizer.decode(token_ids)!r}")
        guesses = layer_guesses(model, outputs)
        # Last layer first, so that up the screen is up the network.
        for number, (token, p) in reversed(list(enumerate(guesses, 1))):
            print(f"  layer {number:2}  {p:6.1%}  {tokenizer.decode([token])!r}")
        token_ids.append(top5[0][0])

    print("\n" + tokenizer.decode(token_ids))


if __name__ == "__main__":
    main()
