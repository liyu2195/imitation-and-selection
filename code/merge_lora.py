# Merge a LoRA adapter into its base model and save the whole model with the base's tokenizer (Claude for Liang, 10 Dec 2026).
# Used by the multi-stage order arm: an RL adapter is merged so that full fine-tuning (cot_sft.py --full 1) can start from it.
# Usage: python merge_lora.py --base <model id or folder> --adapter <adapter folder> --out <folder>
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print("merged", a.adapter, "into", a.base, "->", a.out, flush=True)

if __name__ == "__main__":
    main()
