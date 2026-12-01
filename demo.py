import argparse
import os
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "./defence_slm_lora"
SYSTEM_PROMPT = (
    "You are an assistant for Indian defence procurement and policy documents. "
    "Be concise and factual."
)


def load_model(adapter_dir: str, offline: bool = False):
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    device_map = "auto" if use_cuda else None

    print(f"Loading base model ({BASE_MODEL_ID}) on {'GPU (FP16)' if use_cuda else 'CPU (FP32)'}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, local_files_only=offline)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=dtype,
        device_map=device_map,
        local_files_only=offline
    )

    print(f"Attaching LoRA adapter from '{adapter_dir}'...")
    model = PeftModel.from_pretrained(base_model, adapter_dir, local_files_only=offline)
    model.eval()
    return tokenizer, model


def run_inference(tokenizer, model, mode: str, text: str):
    if mode == "acronym":
        instruction = (
            "Expand the Indian defence procurement acronym or term in the sentence "
            "below and give a one-line meaning."
        )
        max_new_tokens = 50
    else:
        instruction = (
            "Summarise the following Indian defence policy passage in 120 words or less "
            "without adding any facts not present in the source."
        )
        max_new_tokens = 130

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{instruction}\n\n{text}"}
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    print(f"\n[Mode: {mode} | Generating live...]\n")

    start_time = time.time()
    with torch.no_grad():
        if mode == "summarise":
            with model.disable_adapter():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    streamer=streamer,
                    pad_token_id=tokenizer.eos_token_id
                )
        else:
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                streamer=streamer,
                pad_token_id=tokenizer.eos_token_id
            )
    elapsed = time.time() - start_time
    gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    tps = len(gen_tokens) / elapsed if elapsed > 0 else 0.0
    print(f"\n[Done | {elapsed:.2f}s | {tps:.2f} tok/s]\n" + "-" * 50)


def interactive_loop(tokenizer, model):
    print("\n=== Offline Defence SLM Assistant Ready ===")
    print("Commands: '1' = Acronym Expansion | '2' = Summarise | 'q' = Quit\n")
    while True:
        choice = input("Select mode [1/2/q]: ").strip().lower()
        if choice == "q":
            break
        if choice not in {"1", "2"}:
            print("Invalid choice. Enter 1, 2, or q.")
            continue
        mode = "acronym" if choice == "1" else "summarise"
        text = input(f"Enter input text ({mode}): ").strip()
        if text:
            run_inference(tokenizer, model, mode, text)


def main():
    parser = argparse.ArgumentParser(description="Offline Indian Defence SLM Demo")
    parser.add_argument("--adapter", default=ADAPTER_DIR, help="Path to LoRA adapter directory")
    parser.add_argument("--offline", action="store_true", help="Enforce strict offline mode")
    parser.add_argument("--mode", choices=["acronym", "summarise"], help="Run a single query")
    parser.add_argument("--text", type=str, help="Input text for single-query mode")
    args = parser.parse_args()

    tokenizer, model = load_model(args.adapter, offline=args.offline)
    if args.mode and args.text:
        run_inference(tokenizer, model, args.mode, args.text)
    else:
        interactive_loop(tokenizer, model)


if __name__ == "__main__":
    main()