"""Emit an inference-only template for checkpoints trained with the old MindSpeed recipe."""
import sys
from pathlib import Path
from transformers import AutoTokenizer


def legacy_template(model):
    tokenizer = AutoTokenizer.from_pretrained(model)
    native = (Path(model) / "chat_template.jinja").read_text()
    marker = "{{- '<|im_start|>assistant\\n' }}"
    if native.count(marker) != 1 or marker not in native.rsplit("if add_generation_prompt", 1)[-1]:
        raise ValueError("Unexpected generation prompt in checkpoint chat template")
    modified = native.replace(marker, "{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}")
    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    def ids(template):
        text = tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(text, add_special_tokens=False)
    assert ids(modified) == ids(native) + tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    return modified


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(legacy_template(sys.argv[1]))
