import math
import threading
from dataclasses import dataclass

from triage.api.config import Settings, load_decision_rule
from triage.constants import LABELS, PRIORITY_PREFIX, SHORT, build_prompt, level_prefix


class PromptTooLong(ValueError):
    pass


@dataclass
class Decision:
    niveau: str
    probabilites: dict[str, float]
    niveau_plus_probable: str
    a_revoir: bool
    motifs_revue: list[str]
    tokens_prompt: int


def decide(logprobs: dict, rule: dict, review_threshold: float) -> tuple[str, dict, str, bool, list]:
    """Regle de decision au cout (decision_rule.json) : niveau de cout attendu minimal."""
    labels, temperature, alpha = rule["labels"], rule["temperature"], rule["alpha"]
    scaled = [logprobs[label] / temperature for label in labels]
    top = max(scaled)
    weights = [math.exp(s - top) for s in scaled]
    proba = [w / sum(weights) for w in weights]
    # Le poids alpha s'applique aux cases de sous-triage (triangle superieur).
    cost = [[c * alpha if j > i else c for j, c in enumerate(row)] for i, row in enumerate(rule["cost_matrix"])]
    expected = [sum(proba[i] * cost[i][j] for i in range(len(labels))) for j in range(len(labels))]
    level = labels[expected.index(min(expected))]
    most_likely = labels[proba.index(max(proba))]
    reasons = []
    if max(proba) < review_threshold:
        reasons.append(f"probabilite maximale {max(proba):.2f} < {review_threshold}")
    if level != most_likely:
        reasons.append(f"niveau releve par la regle de cout ({SHORT[most_likely]} le plus probable)")
    return level, dict(zip(labels, proba)), most_likely, bool(reasons), reasons


class TriageModel:
    """Modele de base + adaptateur LoRA, charge une seule fois."""

    def __init__(self, settings: Settings):
        from triage.utils import modeling

        self.modeling = modeling
        self.settings = settings
        self.rule = load_decision_rule()
        self.tokenizer = modeling.load_tokenizer(settings.base_model, padding_side="left")
        self.model = modeling.load_model(settings.adapter, settings.base_model)
        self.lock = threading.Lock()  # un seul GPU : une requete a la fois

    def triage(self, cas: str, question: str) -> Decision:
        context = self.modeling.encode_context(self.tokenizer, build_prompt(question.strip(), cas.strip()))
        if len(context) > self.settings.max_prompt_tokens:
            raise PromptTooLong(f"{len(context)} tokens, maximum {self.settings.max_prompt_tokens}")
        with self.lock:
            logprobs = self.modeling.label_logprobs(self.model, self.tokenizer, context)
        level, proba, most_likely, review, reasons = decide(logprobs, self.rule, self.settings.review_threshold)
        return Decision(level, proba, most_likely, review, reasons, len(context))

    def explain(self, cas: str, question: str, level: str) -> str:
        """Reponse generee apres le niveau decide (force dans le prompt)."""
        prompt = build_prompt(question.strip(), cas.strip()) + level_prefix(level)
        with self.lock:
            texts, _ = self.modeling.generate(
                self.model, self.tokenizer, [prompt], self.settings.max_new_tokens, batch_size=1, verbose=False
            )
        return texts[0]


class VllmTriageModel:
    """Meme interface que TriageModel, mais le modele tourne dans un serveur vLLM (API OpenAI).

    Le niveau reste lu dans les log-probabilites, comme a l'evaluation : vLLM renvoie la
    log-probabilite de chaque token du prompt (prompt_logprobs), on somme celles de " <niveau>]".
    Ce conteneur n'a besoin que du tokenizer, pas de torch ni du GPU.
    """

    def __init__(self, settings: Settings):
        import httpx
        from transformers import AutoTokenizer

        self.settings = settings
        self.rule = load_decision_rule()
        self.tokenizer = AutoTokenizer.from_pretrained(settings.base_model)
        self.client = httpx.Client(base_url=settings.vllm_url.rstrip("/"), timeout=settings.vllm_timeout)
        # Tokens de chaque niveau, calcules une fois (memes que dans utils/modeling.label_logprobs).
        self.continuations = {
            label: self.tokenizer(f" {label}]", add_special_tokens=False)["input_ids"] for label in LABELS
        }

    def _completions(self, payload: dict) -> list[dict]:
        response = self.client.post("/v1/completions", json={"model": self.settings.vllm_model, **payload})
        response.raise_for_status()
        # vLLM peut renvoyer les choix dans le desordre : on les remet dans l'ordre des prompts.
        return sorted(response.json()["choices"], key=lambda choice: choice["index"])

    def label_logprobs(self, context: list[int]) -> dict[str, float]:
        # Un seul appel pour les 3 niveaux : vLLM reutilise le contexte commun (prefix caching).
        prompts = [context + self.continuations[label] for label in LABELS]
        choices = self._completions({"prompt": prompts, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0})
        scores = {}
        for label, prompt, choice in zip(LABELS, prompts, choices):
            # prompt_logprobs[i] : {token_id: {"logprob": ...}} pour le token i du prompt (None pour le premier).
            positions = choice["prompt_logprobs"][len(context) :]
            scores[label] = sum(pos[str(token)]["logprob"] for pos, token in zip(positions, prompt[len(context) :]))
        return scores

    def triage(self, cas: str, question: str) -> Decision:
        prompt = build_prompt(question.strip(), cas.strip()) + PRIORITY_PREFIX
        context = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(context) > self.settings.max_prompt_tokens:
            raise PromptTooLong(f"{len(context)} tokens, maximum {self.settings.max_prompt_tokens}")
        logprobs = self.label_logprobs(context)
        level, proba, most_likely, review, reasons = decide(logprobs, self.rule, self.settings.review_threshold)
        return Decision(level, proba, most_likely, review, reasons, len(context))

    def explain(self, cas: str, question: str, level: str) -> str:
        """Reponse generee apres le niveau decide, memes reglages que utils/modeling.generate."""
        prompt = build_prompt(question.strip(), cas.strip()) + level_prefix(level)
        choice = self._completions(
            {
                "prompt": prompt,
                "max_tokens": self.settings.max_new_tokens,
                "temperature": 0,
                "repetition_penalty": 1.1,
                # Le modele enchaine parfois un nouveau "### Cas clinique" : on coupe.
                "stop": ["\n### "],
            }
        )[0]
        return choice["text"].strip()


def default_model_factory(settings: Settings):
    """vLLM si VLLM_URL est defini, sinon le modele charge en local avec transformers."""
    return VllmTriageModel(settings) if settings.vllm_url else TriageModel(settings)
