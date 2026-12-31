"""Windows 和 Linux 的本地 llama.cpp 后端，直接映射 Q4_K_M 权重。"""
import json


def load_weights(path, device):
    try:
        import llama_cpp
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError("请在项目虚拟环境中按 requirements.txt 安装 llama-cpp-python") from exc
    gpu = device == "cuda"
    if gpu and not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("当前 llama.cpp 不支持 GPU 卸载，取消 PRA_DEVICE 或设为 cpu")
    model = llama_cpp.Llama(model_path=str(path), n_ctx=8192, n_batch=256,
                            n_gpu_layers=-1 if gpu else 0, use_mmap=True, verbose=False)
    # GGUF general.file_type 15 即 llama.cpp 的 MOSTLY_Q4_K_M。
    if model.metadata.get("general.architecture") != "qwen3" or model.metadata.get("general.file_type") != "15":
        model.close()
        raise ValueError("请选择 Qwen3 的 Q4_K_M.gguf 权重")
    return model


def _grammar(schema):
    from llama_cpp import LlamaGrammar

    # 避免为每个字符串展开数百个语法节点。长度等约束仍由 Pydantic 校验。
    def compact(value):
        if isinstance(value, dict):
            return {k: compact(v) for k, v in value.items() if k not in ("minLength", "maxLength")}
        if isinstance(value, list):
            return [compact(v) for v in value]
        return value

    rules = compact(schema.model_json_schema())
    return LlamaGrammar.from_json_schema(json.dumps(rules), verbose=False)


def generate(model, messages, max_tokens, schema=None, *, think_tokens=0):
    # 思考阶段允许自然语言，仅对最终答案启用 JSON 语法约束。
    prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    prompt += "<|im_start|>assistant\n"
    thought = 0
    if think_tokens:
        prompt += "<think>\n"
        tokens = model.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
        budget = min(think_tokens, model.n_ctx() - len(tokens) - max_tokens - 4)
        if budget <= 0:
            raise ValueError("本次资料超过本地模型上下文，请缩短输入或减少候选资料")
        draft = model.create_completion(prompt=tokens, max_tokens=budget, temperature=0.6,
                                        top_p=0.95, top_k=20, min_p=0, repeat_penalty=1.0,
                                        stop=["</think>", "<|im_end|>"])
        thought = draft["usage"]["completion_tokens"]
        prompt += draft["choices"][0]["text"].partition("</think>")[0].rstrip() + "\n</think>\n\n"
    tokens = model.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
    if len(tokens) + max_tokens > model.n_ctx():
        raise ValueError("本次资料超过本地模型上下文，请缩短输入或减少候选资料")
    output = model.create_completion(prompt=tokens, max_tokens=max_tokens, grammar=_grammar(schema) if schema else None,
                                     temperature=0, repeat_penalty=1.0, stop=["<|im_end|>"])
    result = output["choices"][0]["text"].strip()
    if not result:
        raise RuntimeError("模型未返回文字")
    return result, output["usage"]["completion_tokens"], thought
