"""Milestone 1: GPT-2 small continues a sentence one token at a time, and shows
the 5 candidates it rated highest at each step.

    python generate.py "The capital of France is" --tokens 10
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "openai-community/gpt2"


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    # eval() turns off dropout, which randomly blanks numbers during training.
    return tokenizer, model.to(device).eval()


@torch.inference_mode()
def generate_steps(model, token_ids, n_tokens):
    """Yield the top 5 as [(token id, probability), ...], once per new token.

    The first candidate is always the one that gets added to the text.
    """
    ids = torch.tensor([token_ids], device=model.device)
    for _ in range(n_tokens):
        # The model scores every token in its vocabulary at every position.
        # Only the last position is about the token that comes next.
        scores = model(ids).logits[0, -1]
        # Softmax turns the scores into probabilities that add up to 1.
        top = scores.softmax(dim=-1).topk(5)
        yield list(zip(top.indices.tolist(), top.values.tolist()))

        chosen = top.indices[0]
        if chosen == model.config.eos_token_id:
            return
        # Add the choice to the text and let the model read it all again.
        ids = torch.cat([ids, chosen.view(1, 1)], dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--tokens", type=int, default=10)
    args = parser.parse_args()

    tokenizer, model = load_model()
    token_ids = tokenizer.encode(args.text)
    print("Input tokens:", [tokenizer.decode([t]) for t in token_ids])

    for step, top5 in enumerate(generate_steps(model, token_ids, args.tokens), 1):
        # repr() keeps spaces visible: ' the' and 'the' are different tokens.
        shown = "  ".join(f"{tokenizer.decode([t])!r} {p:.1%}" for t, p in top5)
        print(f"{step:3}. {shown}")
        token_ids.append(top5[0][0])

    print("\n" + tokenizer.decode(token_ids))


if __name__ == "__main__":
    main()
