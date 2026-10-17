import os
import re
import time
from typing import Callable, List

import torch
import pynvml

from prisem.data_utils import PairExample, serialize_for_llm
import prisem.energy_utils as energy_utils

# HF/OpenAI imports are loaded lazily in the builder functions.

PROMPT_TEMPLATE = (
    "You are an entity matching system.\n"
    "Question: Do the two entity descriptions refer to the same real-world entity?\n"
    "Return exactly one token: 'Yes' or 'No'.\n\n"
    "Entity A:\n{left}\n\nEntity B:\n{right}"
    "Respond with exactly one word:"
    "Yes or No"
    "Do not provide reasoning or explanation."
)

JELLYFISH_PROMPT_TEMPLATE = (
    "You are tasked with determining whether two records listed below describe the same entity.\n"
    "Return exactly one token: 'Yes' or 'No'.\n\n"
    "Record A:\n{left}\n\nRecord B:\n{right}\n\nAnswer:"
)


def fmt_safe(s: str) -> str:
    return s.replace("{", "{{").replace("}", "}}")


def llm_answer_to_label(answer: str) -> int:
    return 1 if re.search(r"^\s*yes\b", (answer or "").strip().lower()) else 0


def build_llm_ask(args) -> Callable[[str, str], str]:
    if args.llm_backend == "openai":
        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError("Install openai or use --llm_backend hf.") from exc
        api_key = os.getenv(args.openai_key_env)
        if not api_key:
            raise RuntimeError(f"Missing {args.openai_key_env} environment variable.")
        client = OpenAI(api_key=api_key)

        def ask_openai(left: str, right: str) -> str:
            prompt = PROMPT_TEMPLATE.format(left=left, right=right)
            r = client.chat.completions.create(
                model=args.openai_model,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4,
            )
            return (r.choices[0].message.content or "").strip()

        return ask_openai

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, AutoModelForImageTextToText

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(
        args.hf_dtype, torch.bfloat16
    )
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch_dtype,
    ) if args.hf_4bit else None
    if "gpt-oss" in args.hf_model.lower():
        quant = None
    hf_token = os.getenv(args.hf_token_env)
    auth = {"token": hf_token} if hf_token else {}
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, use_fast=True, **auth)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_model,
        device_map=args.hf_device_map,
        torch_dtype=torch_dtype,
        quantization_config=quant,
        **auth,
    )
    if "minimax-m3" in args.hf_model.lower():
        model = AutoModelForImageTextToText.from_pretrained(
        args.hf_model,
        device_map=args.hf_device_map,
        torch_dtype=torch_dtype,
        quantization_config=quant,
        **auth,
        )
    model.eval()

    print(f"Loaded HuggingFace model {args.hf_model} on device {model.device}.")

    def ask_hf(left: str, right: str) -> str:
        left_s = serialize_for_llm(left)
        right_s = serialize_for_llm(right)
        # infer template from hf model
        if "jellyfish" in args.hf_model.lower():
            user = JELLYFISH_PROMPT_TEMPLATE.format(left=fmt_safe(left_s), right=fmt_safe(right_s))
        else:
            user = PROMPT_TEMPLATE.format(left=fmt_safe(left_s), right=fmt_safe(right_s))
        if hasattr(tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": "You are an entity matching system."},
                {"role": "user", "content": user},
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        else:
            text = user
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=6,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(gen, skip_special_tokens=True).strip()

    return ask_hf


def predict_llm_pairs(args, examples: List[PairExample]) -> List[int]:
    torch.cuda.synchronize()
    energy_utils.energy_info['pre_llm_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['pre_llm_inference'] = time.time()
    ask = build_llm_ask(args)
    preds: List[int] = []
    for i, ex in enumerate(examples, 1):
        try:
            torch.cuda.synchronize()
            pair_energy_start = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
            pair_time_start = time.time()
            answer = ask(ex.left, ex.right)
            torch.cuda.synchronize()
            pair_energy_end = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
            pair_time_end = time.time()
            energy_utils.llm_pair_inference_energy.append((pair_energy_end - pair_energy_start))
            energy_utils.llm_pair_inference_time.append(pair_time_end - pair_time_start)
        except Exception:
            time.sleep(2.0)
            answer = ask(ex.left, ex.right)
        preds.append(llm_answer_to_label(answer))
        if args.sleep > 0:
            time.sleep(args.sleep)
        if i % args.print_every == 0:
            print(f"[llm {i}/{len(examples)}] answer={answer!r}", flush=True)
    torch.cuda.synchronize()
    energy_utils.energy_info['post_llm_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['post_llm_inference'] = time.time()
    return preds
