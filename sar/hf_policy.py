"""transformers 实现的策略：批量生成（左填充、停止串）、可挂 LoRA。

    pol = HFPolicy("Qwen/Qwen3-8B", revision=..., load_4bit=True)            # 推理
    pol = HFPolicy(..., lora={"r": 16, "alpha": 32, "targets": [...]})          # 训练：新建 LoRA
    pol = HFPolicy(..., adapter="checkpoints/r1")                               # 评测：加载已有 LoRA
关闭 Qwen3 自带的思考（enable_thinking=False），推理写在 Search-R1 模板的 <think> 里。
"""

from __future__ import annotations

from .prompt import STOP_STRINGS


class HFPolicy:
    def __init__(
        self,
        model: str,
        revision: str | None = None,
        load_4bit: bool = False,
        adapter: str | None = None,
        lora: dict | None = None,
        gen_batch: int = 8,
        seed: int = 0,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"dtype": torch.bfloat16, "device_map": "cuda:0", "revision": revision}
        if load_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        m = AutoModelForCausalLM.from_pretrained(model, **kw)
        if adapter:
            from peft import PeftModel

            m = PeftModel.from_pretrained(m, adapter, is_trainable=lora is not None)
        elif lora:
            from peft import LoraConfig, get_peft_model

            # 不用 prepare_model_for_kbit_training：它把嵌入层和 lm_head 转成 fp32（8B 多占约 2.4 GB）。
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.enable_input_require_grads()
            m = get_peft_model(
                m,
                LoraConfig(
                    r=lora["r"],
                    lora_alpha=lora["alpha"],
                    lora_dropout=lora.get("dropout", 0.0),
                    target_modules=lora["targets"],
                    task_type="CAUSAL_LM",
                ),
            )
        self.model = m
        self.gen_batch = gen_batch
        ge = m.generation_config.eos_token_id
        self.eos = set(ge if isinstance(ge, list) else [ge]) | {self.tok.convert_tokens_to_ids("<|im_end|>")}
        self.pad = self.tok.pad_token_id
        self.name = f"{model}@{(revision or 'main')[:7]}" + ("-nf4" if load_4bit else "-bf16")

    # ---- Policy 接口
    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.encode(text)

    def _cut(self, row: list[int], max_new: int) -> tuple[list[int], bool]:
        out = []
        for t in row:
            if t == self.pad and t not in self.eos:
                break
            out.append(t)
            if t in self.eos:
                return out, True
        text = self.decode(out)
        ended = any(text.rstrip().endswith(s) for s in STOP_STRINGS) or len(out) < max_new
        return out, ended

    def generate(self, contexts: list[list[int]], max_new_tokens: int, sample: bool, temperature: float = 1.0):
        torch = self.torch
        res = []
        self.model.eval()
        for i in range(0, len(contexts), self.gen_batch):
            batch = contexts[i : i + self.gen_batch]
            T = max(len(x) for x in batch)
            ids = torch.full((len(batch), T), self.pad, dtype=torch.long)
            att = torch.zeros((len(batch), T), dtype=torch.long)
            for j, x in enumerate(batch):
                ids[j, T - len(x) :] = torch.tensor(x)
                att[j, T - len(x) :] = 1
            kw = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.pad,
                "stop_strings": STOP_STRINGS,
                "tokenizer": self.tok,
            }
            kw.update(
                {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
                if sample
                else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
            )
            for row in self._generate_safe(ids, att, kw)[:, T:].tolist():
                res.append(self._cut(row, max_new_tokens))
        return res

    def _generate_safe(self, ids, att, kw):
        """显存不够时把这一批对半拆开重试（并把以后的 gen_batch 也减半），而不是让显存溢出到共享内存。

        重试必须放在 except 块外面：except 块里异常的 traceback 还引用着失败那次前向的中间张量，
        在里面 empty_cache 收不回显存，重试会一路拆到 1 条仍然 OOM（R1 第 100 步验证时就是这样退出的）。
        """
        import gc

        torch = self.torch
        try:
            with torch.no_grad():
                return self.model.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=True, **kw).cpu()
        except torch.cuda.OutOfMemoryError:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        if len(ids) == 1:
            raise torch.cuda.OutOfMemoryError("单条生成也放不下（显存上限内）")
        h = len(ids) // 2
        self.gen_batch = max(1, min(self.gen_batch, h))
        self.oom_splits = getattr(self, "oom_splits", 0) + 1
        print(f"[hf_policy] 生成显存不够：这一批 {len(ids)} 条拆成两半，gen_batch → {self.gen_batch}", flush=True)
        a, b = self._generate_safe(ids[:h], att[:h], kw), self._generate_safe(ids[h:], att[h:], kw)
        L = max(a.shape[1], b.shape[1])
        pad = lambda x: torch.nn.functional.pad(x, (0, L - x.shape[1]), value=self.pad)  # noqa: E731
        return torch.cat([pad(a), pad(b)])
