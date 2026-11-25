import argparse
import sys

import numpy as np
import pandas as pd

from triage.api.config import Settings, load_decision_rule
from triage.api.model import VllmTriageModel, decide
from triage.constants import FINAL_EXPERIMENT, LABELS, PRIORITY_PREFIX, RANK, SHORT
from triage.evaluation.saved_scores import TRIAGE_EVAL_DIR
from triage.utils import hf_dataset

# Compare les log-probabilites servies par vLLM a celles de l'evaluation (transformers),
# pour verifier que les metriques du rapport s'appliquent bien a l'API deployee.


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-url", default="http://localhost:8001")
    parser.add_argument("-n", type=int, default=100, help="nombre de questions du test a comparer")
    args = parser.parse_args()

    # Scores sauvegardes par evaluate_sft pour le modele livre (mode brut, celui de la regle de decision).
    saved = pd.read_csv(TRIAGE_EVAL_DIR / "scores.csv")
    saved = saved[saved["experience"] == FINAL_EXPERIMENT].set_index("id").head(args.n)
    sft = hf_dataset.load_sft().set_index("id")
    prompts, hf_labels = sft.loc[saved.index, "prompt"], sft.loc[saved.index, "priorite"]

    model = VllmTriageModel(Settings(api_key="parity", vllm_url=args.vllm_url))
    rows = []
    for row_id, prompt in prompts.items():
        context = model.tokenizer(prompt + PRIORITY_PREFIX, add_special_tokens=False)["input_ids"]
        served = model.label_logprobs(context)
        reference = {label: saved.loc[row_id, f"raw_{SHORT[label]}"] for label in LABELS}
        # Decision complete de l'API (regle de cout) des deux cotes.
        rule = load_decision_rule()
        rows.append(
            {
                "id": row_id,
                "annote": hf_labels.loc[row_id],
                "niveau_vllm": decide(served, rule, 0.5)[0],
                "niveau_eval": decide(reference, rule, 0.5)[0],
                "ecart_max": max(abs(served[label] - reference[label]) for label in LABELS),
                # Meme niveau le plus probable des deux cotes ?
                "meme_argmax": max(served, key=served.get) == max(reference, key=reference.get),
            }
        )
    result = pd.DataFrame(rows)
    print(f"{len(result)} questions du test, modele {FINAL_EXPERIMENT}")
    print(f"ecart absolu de log-probabilite : median {result.ecart_max.median():.3f}, max {result.ecart_max.max():.3f}")
    print(f"meme niveau le plus probable : {result.meme_argmax.mean() * 100:.1f} %")
    print(f"ecarts > 0,5 : {int((result.ecart_max > 0.5).sum())}")
    if not result.meme_argmax.all():
        print("desaccords :", ", ".join(result.loc[~result.meme_argmax, "id"]))
    print(f"ecart moyen : {np.mean(result.ecart_max):.3f}")
    print(f"meme decision finale (regle de cout) : {(result.niveau_vllm == result.niveau_eval).mean() * 100:.1f} %")
    for side in ["eval", "vllm"]:
        gap = result[f"niveau_{side}"].map(RANK) - result["annote"].map(RANK)
        print(
            f"  {side} : accuracy {(gap == 0).mean() * 100:.1f}, sous-triage {(gap > 0).mean() * 100:.1f}, "
            f"sur-triage {(gap < 0).mean() * 100:.1f}"
        )


if __name__ == "__main__":
    main()
