import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from triage.constants import BASE_MODEL, FINAL_EXPERIMENT, OUTPUTS_DIR, adapter_dir

# Fusionne l'adaptateur LoRA dans les poids du modele de base, pour le servir avec vLLM.
# Sur un GPU sans kernels LoRA rapides (Turing, RTX 2060), servir l'adaptateur a part est
# environ 20 fois plus lent ; le modele fusionne a la vitesse du modele de base.


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter", default=str(adapter_dir(FINAL_EXPERIMENT)), help="dossier ou depot HF de l'adaptateur"
    )
    parser.add_argument("--output", default=str(OUTPUTS_DIR / "merged" / FINAL_EXPERIMENT))
    args = parser.parse_args()

    # Sur CPU en bf16 (dtype d'origine de Qwen3) : ~3,4 Go de RAM, le GPU reste libre pour vLLM.
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    output = Path(args.output)
    model.save_pretrained(output, safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(output)
    print(f"Modele fusionne : {output}")


if __name__ == "__main__":
    main()
