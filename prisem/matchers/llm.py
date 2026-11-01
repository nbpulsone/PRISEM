import os
import re
import time
import warnings
from typing import Callable, List, Sequence, Tuple

import torch
import pynvml

from prisem.data_utils import PairExample, serialize_for_llm
import prisem.energy_utils as energy_utils

# HF/OpenAI imports are loaded lazily in the builder functions.

PROMPT_TEMPLATE = (
    "You are an entity matching system. For each numbered pair of entity "
    "descriptions, determine whether they refer to the same real-world entity.\n"
    "Return exactly one line per pair in the format '<number>: Yes' or "
    "'<number>: No'. Do not provide reasoning or explanation.\n\n{pairs}"
)

JELLYFISH_PROMPT_TEMPLATE = (
    "You are tasked with determining whether each numbered pair of records "
    "below describes the same entity.\n"
    "Return exactly one line per pair in the format '<number>: Yes' or "
    "'<number>: No'. Do not provide reasoning or explanation.\n\n{pairs}\n\nAnswers:"
)


def normalize_llm_answer(answer: str, args) -> str:
    answer = (answer or "").strip()
    if "gemma" in args.hf_model.lower():
        answer = re.sub(r"^thought\s*\n", "", answer, count=1, flags=re.IGNORECASE).strip()
    label = re.match(r"^(yes|no)(?=\b|assistant)", answer, flags=re.IGNORECASE)
    return label.group(1).capitalize() if label else answer


def llm_answer_to_label(answer: str) -> int:
    normalized = answer.strip().lower()
    if normalized == "yes":
        return 1
    if normalized == "no":
        return 0
    raise ValueError(f"Unrecognized LLM answer after normalization: {answer!r}")


def parse_batch_answers(answer: str, expected_count: int) -> List[str]:
    answers = {}
    for line in answer.splitlines():
        match = re.fullmatch(
            r"\s*(?:[-*]\s*)?(?:pair\s*)?(\d+)\s*[:.)-]\s*(yes|no)\s*",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            pair_number = int(match.group(1))
            if pair_number in answers:
                raise ValueError(f"Duplicate LLM answer for pair {pair_number}.")
            answers[pair_number] = match.group(2).capitalize()

    expected_numbers = set(range(1, expected_count + 1))
    missing = sorted(expected_numbers - set(answers))
    if missing:
        unexpected = sorted(set(answers) - expected_numbers)
        raise ValueError(
            "LLM returned an incomplete batch response "
            f"(missing pairs: {missing}, unexpected pairs: {unexpected}): {answer!r}"
        )
    unexpected = sorted(set(answers) - expected_numbers)
    if unexpected:
        warnings.warn(
            f"Ignoring unexpected LLM answers for pairs {unexpected}.",
            RuntimeWarning,
            stacklevel=2,
        )
    return [answers[i] for i in range(1, expected_count + 1)]


def format_batch_pairs(
    pairs: Sequence[Tuple[str, str]], args, tokenizer=None
) -> str:
    entries = []
    for i, (left, right) in enumerate(pairs, 1):
        if tokenizer is None:
            left_s, right_s = left, right
        else:
            left_s = serialize_for_llm(left)
            right_s = serialize_for_llm(right)
        entries.append(
            f"Pair {i}:\nRecord A:\n{left_s}\n\nRecord B:\n{right_s}"
        )

    template = (
        JELLYFISH_PROMPT_TEMPLATE
        if "jellyfish" in args.hf_model.lower()
        else PROMPT_TEMPLATE
    )
    user = template.format(pairs="\n\n".join(entries))
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": "You are an entity matching system."},
            {"role": "user", "content": user},
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    return user


def get_llm_generation_kwargs(args, tokenizer):
    generation_kwargs = {
        "max_new_tokens": 32,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
    }
    model_name = args.hf_model.lower()
    if "gemma" in model_name:
        return generation_kwargs
    if "jellyfish" in model_name:
        eot_token_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot_token_id != tokenizer.unk_token_id and eot_token_id != tokenizer.eos_token_id:
            generation_kwargs["eos_token_id"] = [tokenizer.eos_token_id, eot_token_id]
            return generation_kwargs
    generation_kwargs["eos_token_id"] = tokenizer.eos_token_id
    return generation_kwargs


def build_openai_ask(args) -> Callable[[Sequence[Tuple[str, str]]], List[str]]:
    try:
        from openai import OpenAI
    except Exception as exc:
        raise RuntimeError("Install openai or use --llm_backend hf.") from exc
    api_key = os.getenv(args.openai_key_env)
    if not api_key:
        raise RuntimeError(f"Missing {args.openai_key_env} environment variable.")
    client = OpenAI(api_key=api_key)

    def ask_openai(pairs: Sequence[Tuple[str, str]]) -> List[str]:
        prompt = format_batch_pairs(pairs, args)
        r = client.chat.completions.create(
            model=args.openai_model,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max(4, 8 * len(pairs)),
        )
        answer = (r.choices[0].message.content or "").strip()
        return parse_batch_answers(answer, len(pairs))

    return ask_openai

def get_llm_quant(args, torch_dtype):
    from transformers import BitsAndBytesConfig, FineGrainedFP8Config
    
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch_dtype,
    ) if args.hf_4bit else None
    
    if "gpt-oss" in args.hf_model.lower():
        quant = None

    if "mistral" in args.hf_model.lower():
        quant = FineGrainedFP8Config()
    
    return quant

def get_llm_tokenizer(args, auth):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, use_fast=True, **auth)

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer

def get_llm_model(args, torch_dtype, quant, auth):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    
    if "minimax-m3" in args.hf_model.lower() or "mistral" in args.hf_model.lower():
        model = AutoModelForImageTextToText.from_pretrained(
        args.hf_model,
        device_map=args.hf_device_map,
        torch_dtype=torch_dtype,
        quantization_config=quant,
        **auth,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.hf_model,
            device_map=args.hf_device_map,
            torch_dtype=torch_dtype,
            quantization_config=quant,
            **auth,
        )

    return model

def build_llm_ask(args) -> Callable[[Sequence[Tuple[str, str]]], List[str]]:
    if args.llm_backend == "openai":
        return build_openai_ask(args)

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(
        args.hf_dtype, torch.bfloat16
    )

    quant = get_llm_quant(args, torch_dtype)

    hf_token = os.getenv(args.hf_token_env)
    auth = {"token": hf_token} if hf_token else {}

    tokenizer = get_llm_tokenizer(args, auth)

    model = get_llm_model(args, torch_dtype, quant, auth)
    generation_kwargs = get_llm_generation_kwargs(args, tokenizer)

    model.eval()

    print(f"Loaded HuggingFace model {args.hf_model} on device {model.device}.")

    def ask_hf(pairs: Sequence[Tuple[str, str]]) -> List[str]:
        text = format_batch_pairs(pairs, args, tokenizer)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                **{**generation_kwargs, "max_new_tokens": max(32, 8 * len(pairs))},
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(gen, skip_special_tokens=True).strip()
        return parse_batch_answers(answer, len(pairs))

    return ask_hf


def predict_llm_pairs(args, examples: List[PairExample]) -> List[int]:
    torch.cuda.synchronize()
    energy_utils.energy_info['pre_llm_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['pre_llm_inference'] = time.time()
    ask = build_llm_ask(args)
    preds: List[int] = []
    if args.llm_batch_size < 1:
        raise ValueError("--llm_batch_size must be greater than zero.")
    for batch_start in range(0, len(examples), args.llm_batch_size):
        batch = examples[batch_start:batch_start + args.llm_batch_size]
        torch.cuda.synchronize()
        batch_energy_start = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
        batch_time_start = time.time()
        answers = ask([(ex.left, ex.right) for ex in batch])
        torch.cuda.synchronize()
        batch_energy_end = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
        batch_time_end = time.time()
        batch_energy = batch_energy_end - batch_energy_start
        energy_utils.llm_batch_inference_energy.append(batch_energy)
        energy_per_pair = batch_energy / len(batch)
        time_per_pair = (batch_time_end - batch_time_start) / len(batch)
        energy_utils.llm_pair_inference_energy.extend([energy_per_pair] * len(batch))
        energy_utils.llm_pair_inference_time.extend([time_per_pair] * len(batch))

        for answer in answers:
            answer = normalize_llm_answer(answer, args)
            preds.append(llm_answer_to_label(answer))
        batch_end = batch_start + len(batch)
        crossed_print_interval = (
            args.print_every > 0
            and batch_end // args.print_every > batch_start // args.print_every
        )
        if crossed_print_interval or batch_end == len(examples):
            print(
                f"[llm {batch_end}/{len(examples)}] answers={answers!r}",
                flush=True,
            )
        if args.sleep > 0:
            time.sleep(args.sleep)
    torch.cuda.synchronize()
    energy_utils.energy_info['post_llm_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['post_llm_inference'] = time.time()
    return preds
