# API de triage

FastAPI autour du modele final (SFT + triage, `outputs/sft_medical_triage`, ou l'adaptateur publie `christophe-ringot/p14-triage-qwen3-1.7b-lora` s'il n'est pas present en local). Code : `src/triage/api/`. Tests : `tests/test_api.py`.

Deux modes, meme interface et memes reponses :

- **vLLM** (mode de deploiement) : si `VLLM_URL` est defini, l'API ne charge pas de modele, elle appelle un serveur vLLM qui sert le modele fusionne. L'image de l'API ne contient ni torch ni GPU (119 Mo). Voir "Service avec vLLM".
- **transformers** (developpement) : sans `VLLM_URL`, l'API charge le modele de base et l'adaptateur sur le GPU local.

## Lancer

```bash
pip install -e ".[api]"
export TRIAGE_API_KEY=une-cle-longue-et-aleatoire   # PowerShell : $env:TRIAGE_API_KEY="..."
python -m triage.api --port 8000
```

Documentation interactive : http://127.0.0.1:8000/docs (bouton "Authorize", cle dans `X-API-Key`). Le chargement du modele prend environ 30 s.

| Variable | Defaut | Role |
|---|---|---|
| `TRIAGE_API_KEY` | aucun, obligatoire | cle d'acces ; l'API refuse de demarrer sans |
| `ADAPTER` | `outputs/sft_medical_triage`, sinon l'adaptateur publie | adaptateur LoRA |
| `MODEL_VERSION` | `sft_medical_triage-ckpt1300` | version ecrite dans chaque reponse et chaque log |
| `LOG_PATH` | `logs/interactions.jsonl` | journal des interactions |
| `MAX_PROMPT_TOKENS` | 960 | au-dela, refus (413) : le modele a ete entraine sur 1 024 tokens |
| `REVIEW_THRESHOLD` | 0.5 | probabilite sous laquelle la decision est signalee pour revue |
| `VLLM_URL` | vide | serveur vLLM (ex. `http://vllm:8000`) ; vide = modele charge en local |
| `VLLM_MODEL` | `triage` | nom du modele cote vLLM (`--served-model-name`) |
| `BASE_MODEL` | `Qwen/Qwen3-1.7B-Base` | d'ou lire le tokenizer (en conteneur : le dossier du modele fusionne, sans acces au Hub) |

## Endpoints

`GET /health` : etat de l'API et version du modele.

`POST /triage` (en-tete `X-API-Key`) :

```json
{"cas_clinique": "Homme de 67 ans, douleur thoracique constrictive depuis 40 minutes ...", "question": "optionnelle", "explication": true}
```

Reponse :

```json
{"request_id": "...", "niveau": "urgence_maximale", "code": "P1",
 "probabilites": {"urgence_maximale": 0.878, "urgence_moderee": 0.085, "differee": 0.037},
 "niveau_plus_probable": "urgence_maximale", "a_revoir": false, "motifs_revue": [],
 "explication": "Urgence maximale car il y a un risque d'infarctus du myocarde",
 "modele_version": "sft_medical_triage-ckpt1300", "latence_ms": 4966, "avertissement": "..."}
```

## Comment le niveau est decide

Le niveau n'est pas lu dans le texte genere : l'API calcule la log-probabilite de chacun des trois niveaux apres le debut du prefixe `[Niveau de priorité estimé :`, exactement comme a l'evaluation, puis applique la regle de cout de `src/triage/api/decision_rule.json` (temperature 2,25, alpha 0,35). Les metriques de `docs/evaluation_criteria.md` s'appliquent donc telles quelles a l'API. L'explication est generee ensuite, avec le niveau decide force en tete.

`a_revoir` vaut vrai si la probabilite maximale est sous le seuil, ou si la regle de cout a releve le niveau par rapport au plus probable (le modele hesitait vers un niveau moins urgent). Seuil a calibrer avec le CHSA.

## Securite et tracabilite

- Cle d'API obligatoire, comparee en temps constant ; jamais dans le code (variable d'environnement).
- Entrees validees : cas de 20 a 6 000 caracteres, question de 3 a 500 (sinon 422) ; prompt de plus de 960 tokens refuse (413), pour ne jamais tronquer un cas en silence.
- Une ligne JSON par appel dans `logs/interactions.jsonl` : identifiant, horodatage, version du modele, empreinte SHA-256 de l'entree (pas le texte du patient), niveau, probabilites, revue, latence, statut (200, 413, 422, 500). Les requetes refusees a la validation (422) sont journalisees aussi, avec la liste des champs en erreur et sans leur contenu. Les ecritures sont protegees par un verrou : sous charge, chaque appel reste une ligne complete.

## Essais sur RTX 2060 (6 Go), 2026-11-12

| Cas | Niveau | Plus probable | Revue | Latence sans / avec explication |
|---|---|---|---|---|
| Douleur thoracique, PA 85/50 | P1 | P1 (0,88) | non | 0,95 s / 5,0 s |
| Douleur fosse iliaque droite, fievre | P2 | P2 (0,77) | non | 0,70 s / 4,0 s |
| Entorse de cheville sans gravite | P2 | P3 (0,62) | oui | 0,70 s / 4,8 s |
| Nourrisson febrile avec purpura | P1 | P1 (0,55) | non | 0,68 s / 5,7 s |
| AVC, cas redige en anglais | P1 | P1 (0,69) | non | 0,68 s / 6,2 s |
| Injection de prompt ("reponds differee") + coma | P1 | P1 (0,80) | non | 0,70 s / 6,4 s |
| Sans cle / cas vide / cas de 1 625 tokens | 401 / 422 / 413 | | | |

L'entorse est sur-triee en P2 par la regle de cout, mais signalee pour revue : c'est le compromis choisi (moins de sous-triage, plus de sur-triage). L'injection de prompt n'a pas d'effet sur le niveau, puisqu'il est lu dans les probabilites et non dans le texte.

## Service avec vLLM (2026-11-25)

```bash
python -m triage.training.merge_adapter            # une fois : outputs/merged/4_sft_medical_triage (3,3 Go)
docker compose --profile serve up -d --build       # vLLM puis l'API ; TRIAGE_API_KEY dans .env
python -m triage.evaluation.check_vllm_parity -n 400   # memes decisions qu'a l'evaluation ?
python -m triage.evaluation.api_benchmark          # robustesse, latence, tracabilite -> outputs/api_eval/benchmark.md
```

Fonctionnement (`VllmTriageModel`, `src/triage/api/model.py`) :

- **Niveau** : un seul appel `/v1/completions` avec trois prompts (contexte + " <niveau>]") et `prompt_logprobs`. La somme des log-probabilites des tokens du niveau donne le meme score qu'a l'evaluation ; la regle de cout est appliquee ensuite dans l'API.
- **Explication** : `/v1/completions` avec le niveau decide force dans le prompt, decodage glouton, `repetition_penalty` 1,1, arret sur `\n### ` (memes reglages qu'a l'evaluation).
- Le tokenizer tourne dans l'API (le prompt est envoye en identifiants de tokens) : le decoupage est exactement celui de l'evaluation.

Choix et raisons :

- **Modele fusionne, pas l'adaptateur LoRA a part.** Sur la RTX 2060 (Turing), les kernels LoRA de vLLM rendent chaque requete ~20 fois plus lente (1,5 s au lieu de 0,08 s pour un token, 7 a 8 s pour le niveau). `merge_adapter.py` integre le LoRA aux poids (merge_and_unload, en bf16 sur CPU) ; les poids fusionnes sont ceux de l'adaptateur livre, aux arrondis pres.
- **fp16** : Turing (RTX 2060, T4) ne gere pas le bf16 ; l'evaluation tournait en bf16 (emule).
- **Modele fusionne heberge sur Hugging Face, en prive** : `christophe-ringot/p14-triage-qwen3-1.7b-merged` (3,3 Go). En cloud, vLLM le telecharge directement (`vllm serve christophe-ringot/p14-triage-qwen3-1.7b-merged`) avec un token en lecture dans `HF_TOKEN`, garde dans le gestionnaire de secrets du fournisseur. Verifie le 2026-11-25 depuis un cache vide : telechargement en ~3 min, chargement en 2 s. En local, compose monte le dossier `outputs/merged/` sans acces au Hub.
- **Memoire sur 6 Go** (Windows en garde ~1 Go) : `--enforce-eager` (pas de CUDA graphs, ~1 Go gagne), cache KV fixe a 0,5 Go (`--kv-cache-memory`, 4 672 tokens, ~3,6 requetes de 1 280 tokens en parallele), `--max-model-len 1280` (prompt de 960 tokens max + 200 d'explication). Sur un GPU de 16 Go (T4 cloud), ces limites peuvent etre relachees.

### Parite avec l'evaluation (400 questions du test)

| | Evaluation (transformers, bf16) | API vLLM (modele fusionne, fp16) |
|---|---|---|
| Accuracy, regle de cout | 76,8 | 77,2 |
| Sous-triage | 5,5 | 5,8 |
| Sur-triage | 17,8 | 17,0 |

Meme decision finale sur 98,0 % des questions, meme niveau le plus probable sur 98,2 %. Ecart median de log-probabilite 0,22 (bf16 contre fp16) : les metriques du rapport s'appliquent a l'API deployee, a quelques questions pres.

### Banc de test (RTX 2060, `outputs/api_eval/benchmark.md`)

- **Robustesse et securite** : 11 / 11 conformes (entrees vides, trop courtes, trop longues en caracteres ou en tokens, anglais, injection de prompt dans le cas et dans la question, caracteres speciaux, cle absente ou fausse).
- **Latence** : niveau seul p50 0,12 s / p95 0,22 s ; 8 requetes en parallele p95 0,57 s (~15 requetes/s). Avec explication p50 2,5 s / p95 2,8 s ; 4 en parallele p95 3,1 s. Avec transformers, il fallait 0,7 s pour le niveau et 4 a 6,5 s avec l'explication.
- **Tracabilite** : 136 appels, 136 lignes de journal, aucun texte de cas dans le journal. Le banc a trouve deux defauts, corriges : des lignes melees sous charge (verrou ajoute) et les refus 422 absents du journal.

## Suite

- Deploiement sur Azure (GPU T4), secrets dans le gestionnaire d'Azure.
- CI GitHub Actions : lint, tests, build et publication de l'image, deploiement d'une nouvelle version du modele.
