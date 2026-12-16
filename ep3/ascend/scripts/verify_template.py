"""Verify chat template alignment and greedy generation for an EP2 SFT checkpoint before GRPO.

Compares native Pocket prompt boundary (`<|im_start|>assistant\\n`) vs legacy non-thinking prefix
(`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`) on a sanity math prompt so students confirm
which template mode matches their EP2 checkpoint.
"""

import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--mode", choices=["both", "legacy", "pocket"], default="both")
    args = parser.parse_args()

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.float32, attn_implementation="eager"
    ).eval()

    prompt_msgs = [
        {"role": "user", "content": "What is 15 + 27? Answer concisely with the final number in \\boxed{}."}
    ]
    native = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    legacy = native + "<think>\n\n</think>\n\n"

    cases = []
    if args.mode in ("both", "pocket"):
        cases.append(("pocket (no <think> prefix)", native))
    if args.mode in ("both", "legacy"):
        cases.append(("legacy (qwen3_nothinking prefix)", legacy))

    for label, text in cases:
        ids = tok(text, return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            out = model.generate(**ids, max_new_tokens=64, do_sample=False)
        reply = tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"=== {label} ===")
        print(f"Prompt tail : {text[-48:]!r}")
        print(f"Reply ({out.shape[1] - ids.input_ids.shape[1]} tok): {reply!r}")
        assert reply.strip(), f"Empty reply under mode {label}"


if __name__ == "__main__":
    main()
