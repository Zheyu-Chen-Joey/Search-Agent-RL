"""用 transformers 批量生成（W23 写查询、W24 作答共用）。

加载方式复现 AdaAgent 的读者：bitsandbytes NF4、double quant、bf16 计算、关闭思考模式。
`a` 需要有：model、revision、load_4bit、adapter、seed、batch_size、max_new_tokens、greedy、temperature、n。
"""

from __future__ import annotations


def chat_prompts(tok, conversations: list[list[dict]]) -> list[str]:
    out = []
    for msgs in conversations:
        try:
            out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def gen_transformers(a, texts: list[str]):
    """逐批生成；每批完成就交给调用方写盘（中断后可以用 --resume 接着跑）。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"torch_dtype": "auto", "device_map": "auto", "revision": a.revision}
    if a.load_4bit:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    ge = model.generation_config.eos_token_id
    eos_ids = set(ge if isinstance(ge, list) else [ge]) | {tok.convert_tokens_to_ids("<|im_end|>")}
    if tok.eos_token_id is not None:
        eos_ids.add(tok.eos_token_id)
    prompts = chat_prompts(tok, texts)
    for i in range(0, len(prompts), a.batch_size):
        batch = prompts[i : i + a.batch_size]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        gen_kw = {"max_new_tokens": a.max_new_tokens, "pad_token_id": tok.pad_token_id}
        if a.greedy:
            gen_kw["do_sample"] = False
        else:
            gen_kw.update(do_sample=True, temperature=a.temperature, top_p=1.0, num_return_sequences=a.n)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kw)
        gen_ids = out[:, enc["input_ids"].shape[1] :]
        seqs = tok.batch_decode(gen_ids, skip_special_tokens=True)
        fin = [any(t in eos_ids for t in row) for row in gen_ids.tolist()]  # 有结束符 = 没被截断
        per = 1 if a.greedy else a.n
        yield (
            i,
            [seqs[j : j + per] for j in range(0, len(seqs), per)],
            [fin[j : j + per] for j in range(0, len(fin), per)],
        )
