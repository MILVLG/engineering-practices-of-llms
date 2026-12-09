"""Check the real masked prefix against Pocket's native generation prompt."""
from pathlib import Path
import sys
from datasets import load_from_disk
from transformers import AutoTokenizer


def verify(cache, model):
    ds = load_from_disk(cache)["train"]
    tokenizer = AutoTokenizer.from_pretrained(model)
    checked = 0
    for i in range(0, len(ds), max(1, len(ds) // 384)):
        row = ds[i]
        ids, labels = row["input_ids"], row["labels"]
        if len(ids) >= 4096:  # truncation may cut the original prompt
            continue
        start = next(j for j, token in enumerate(labels) if token != -100)
        assert labels[start:] == ids[start:], i
        prefix = tokenizer.decode(ids[:start], clean_up_tokenization_spaces=False)
        role_header = "<|im_start|>assistant\n"
        assert prefix.endswith(role_header), (i, repr(prefix[-60:]))
        turns = prefix[:-len(role_header)].split("<|im_start|>")[1:]
        messages = []
        for turn in turns:
            role, content = turn.split("\n", 1)
            assert role in ("user", "system") and content.endswith("<|im_end|>\n"), i
            messages.append(dict(role=role, content=content[:-len("<|im_end|>\n")]))
        native = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        assert list(native) == ids[:start], i
        checked += 1
    assert checked > 0
    print(f"Verified {checked} masked training prefixes against {Path(model).name}")


if __name__ == "__main__":
    verify(*sys.argv[1:])
