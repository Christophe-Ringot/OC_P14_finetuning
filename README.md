# Agent IA de triage médical : fine-tuning d'un LLM pour les urgences

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-5.x-FFD21E)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-FFD21E)
![TRL](https://img.shields.io/badge/TRL-SFT_%7C_DPO-FFD21E)
![Datasets](https://img.shields.io/badge/🤗_Datasets-Hub-FFD21E)
![Qwen3](https://img.shields.io/badge/Qwen3-1.7B-615CED)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-GPU-2496ED?logo=docker&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white)
![Presidio](https://img.shields.io/badge/Presidio-RGPD-0078D4?logo=microsoft&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-NER-09A3D5?logo=spacy&logoColor=white)
![Pandera](https://img.shields.io/badge/Pandera-validation-4B8BBE)
![scikit-learn](https://img.shields.io/badge/scikit--learn-métriques-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.x-150458?logo=pandas&logoColor=white)
![vLLM](https://img.shields.io/badge/vLLM-serving-30A2FF)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Azure](https://img.shields.io/badge/Azure-GPU_T4-0078D4)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI%2FCD-2088FF?logo=githubactions&logoColor=white)

POC d'un assistant qui aide l'infirmier d'accueil des urgences à **classer un
patient en 3 niveaux de priorité** à partir de la description du cas clinique,
avec une explication de la décision. Le projet couvre toute la chaîne d'un LLM
spécialisé : constitution d'un dataset médical bilingue anonymisé, fine-tuning
SFT LoRA d'un petit modèle open source, alignement DPO testé et comparé,
évaluation rigoureuse, suivi des expériences, service par vLLM derrière une API
sécurisée déployée sur Azure, et CI/CD.

> Projet 14 de la formation **AI Engineer** d'OpenClassrooms.
> Le scénario (Centre Hospitalier Saint-Aurélien) est pédagogique : **ce modèle
> n'est pas un dispositif médical** et ne doit pas servir à trier de vrais patients.

## Sommaire

- [Contexte](#contexte)
- [Résultats](#résultats)
- [Démarche](#démarche)
- [Structure du projet](#structure-du-projet)
- [Installation sur un nouvel ordinateur](#installation-sur-un-nouvel-ordinateur)
- [Utilisation](#utilisation)
- [Suivi des expériences (MLflow)](#suivi-des-expériences-mlflow)
- [Limites](#limites)
- [Feuille de route](#feuille-de-route)

## Contexte

Le Centre Hospitalier Saint-Aurélien (CHSA) fait face à des pics d'affluence
aux urgences. Il veut évaluer en 4 semaines si un agent IA peut **assister le
tri des patients** à l'accueil :

| Niveau | Libellé                  | Exemple                                   |
| ------ | ------------------------ | ----------------------------------------- |
| **P1** | Urgence maximale         | détresse respiratoire, SpO2 à 80 %, choc  |
| **P2** | Urgence modérée          | douleur importante, constantes stables    |
| **P3** | Prise en charge différée | symptômes bénins, pas de signe de gravité |

Contraintes du cahier des charges :

- modèle **open source et léger**, hébergeable par l'hôpital
  (`Qwen/Qwen3-1.7B-Base`) ;
- données **anonymisées (RGPD)**, sources et licences documentées ;
- **traçabilité** des entraînements et des décisions ;
- priorité à la **sécurité** : le sous-triage (classer un patient moins urgent
  qu'il ne l'est) est l'erreur la plus grave.

Livrables : dataset publié, modèle fine-tuné avec métriques, endpoint de
démonstration (FastAPI + vLLM), CI/CD, rapport technique.

## Résultats

Prédiction du niveau par log-probabilité de chaque libellé, règle de décision
choisie sur la validation puis appliquée telle quelle au test. Les splits sont
regroupés par cas clinique pour éviter toute fuite entre entraînement et test.

| Expérience                   | Accuracy val. | Accuracy test | F1 macro test | Rappel P1 test | Sous-triage test |
| ---------------------------- | ------------- | ------------- | ------------- | -------------- | ---------------- |
| Baseline naïve (toujours P1) | 34,4 %        | 40,8 %        | 19,3 %        | 100 %          | 0,0 %            |
| Qwen3-1.7B de base           | 31,0 %        | 27,8 %        | 17,7 %        | 6,7 %          | 64,2 %           |
| SFT médical (sans triage)    | 29,5 %        | 32,2 %        | 25,7 %        | 45,4 %         | 38,2 %           |
| **SFT médical + triage**     | **62,6 %**    | **78,8 %**    | **78,7 %**    | **86,5 %**     | **7,0 %**        |

- Seul le modèle entraîné sur des exemples de triage dépasse nettement la
  baseline : **+46,5 points** d'accuracy face au SFT médical généraliste
  (IC 95 % bootstrap [36,0 ; 55,8]).
- Aucun patient P1 n'est classé P3 sur le test.
- Validation et test sont petits (76 et 72 groupes de cas) : la performance
  attendue sur de nouveaux cas se situe **entre 62,6 % et 78,8 %**, les deux
  chiffres sont donnés ensemble.

- **Règle de décision au coût** (sous-triage pénalisé, alpha 0,35 choisi comme
  compromis métier) : sous-triage ramené de 7,0 % à 5,5 % sur le test, avec un
  sur-triage autour de 17 % (17,8 %) et une accuracy de 76,8 %.
- **DPO testée puis écartée** : avec des paires de sécurité, le modèle classe
  tout en P1 ; avec des paires de qualité seules, le triage tient (76,5 %),
  mais un jugement en aveugle préfère le SFT, nettement sur les réponses
  (20 contre 8) et sans écart significatif sur les explications du niveau
  (27 contre 18).

Modèle livré (adaptateur LoRA, règle de décision, fiche) :
[christophe-ringot/p14-triage-qwen3-1.7b-lora](https://huggingface.co/christophe-ringot/p14-triage-qwen3-1.7b-lora).
Expérience DPO v2 (SFT + DPO, publiée pour la comparaison, non livrée) :
[christophe-ringot/p14-triage-qwen3-1.7b-dpo-lora](https://huggingface.co/christophe-ringot/p14-triage-qwen3-1.7b-dpo-lora).
Jeu d'évaluation clinique (109 cas, 400 questions) :
[christophe-ringot/p14-medical-triage-clinical-eval](https://huggingface.co/datasets/christophe-ringot/p14-medical-triage-clinical-eval).

![Erreurs de triage par modèle](outputs/figures/02_sous_sur_triage.png)

Synthèse de la partie expérimentale SFT / DPO (graphiques comparatifs,
sous / sur-triage, qualité des explications, interprétation, limites) :
[`docs/resultats_sft_dpo.md`](docs/resultats_sft_dpo.md). Protocole complet,
matrices de confusion et tests de robustesse :
[`docs/comparaison_triage.md`](docs/comparaison_triage.md) ; choix du modèle
final : [`docs/evaluation_criteria.md`](docs/evaluation_criteria.md).

## Démarche

```mermaid
flowchart TB
    A[Sources HF<br/>MediQAl, FrenchMedMCQA,<br/>MedQuAD] --> B[Nettoyage<br/>harmonisation]
    B --> C[Anonymisation<br/>Presidio + spaCy]
    C --> D[Annotation P1/P2/P3<br/>grille FRENCH / Manchester]
    D --> E[Splits par cas<br/>audit anti-fuite]
    E --> F[Dataset publié<br/>Hugging Face]
    F --> G[SFT LoRA<br/>Qwen3-1.7B]
    G --> I[DPO<br/>2 variantes comparées]
    G --> H[Évaluation<br/>triage, réponses, QCM, sécurité]
    I --> H
    H --> J[Modèle livré : SFT + triage<br/>règle de coût, fusionné]
    J --> K[vLLM + API FastAPI<br/>Azure T4, HTTPS, Key Vault]
    L[GitHub Actions<br/>tests, image, déploiement] -.-> K
    G -. suivi .-> M[(MLflow)]
    H -. suivi .-> M
```

1. **Données** : 3 sources médicales libres (FR/EN), nettoyées, dédoublonnées et
   validées par schémas Pandera. Anonymisation RGPD avec Presidio (modèles
   spaCy `fr_core_news_md` / `en_core_web_md`).
2. **Annotation** : niveau de priorité attribué à chaque cas clinique selon une
   grille inspirée de l'échelle FRENCH (SFMU) et du Manchester Triage System
   ([`docs/triage_grid.md`](docs/triage_grid.md)).
3. **Splits anti-fuite** : regroupement par cas, famille de cas et similarité
   TF-IDF ; audit automatique (aucun cas de test à plus de 0,49 de similarité
   avec l'entraînement).
4. **Dataset publié** : 6 747 paires instruction-réponse (train 5 398 /
   validation 675 / test 674), avec métadonnées cliniques (âge, sexe,
   symptômes, antécédents, constantes vitales, source, licence) :
   [christophe-ringot/p14-medical-triage-sft](https://huggingface.co/datasets/christophe-ringot/p14-medical-triage-sft)
   (CC BY 4.0).
5. **Fine-tuning** : SFT LoRA (r = 16, α = 32, q/k/v/o_proj, lr 2e-4,
   3 epochs, loss sur la réponse seule, meilleur checkpoint sur la loss de
   validation).
6. **DPO** : deux variantes entraînées sur le modèle SFT (paires de sécurité du
   triage, puis paires de qualité seules), comparées sous le même protocole et
   écartées faute de gain mesurable ([`docs/resultats_sft_dpo.md`](docs/resultats_sft_dpo.md)).
7. **Évaluation** : 6 expériences comparées sur les mêmes splits, intervalles de
   confiance bootstrap, analyse des erreurs, règle de décision au coût, QCM
   FrenchMedMCQA, jugement en aveugle des réponses et contrôle des conseils
   dangereux.
8. **Déploiement** : modèle fusionné servi par vLLM, API FastAPI (clé, journal
   sans donnée patient), endpoint HTTPS sur Azure, CI/CD GitHub Actions
   ([`docs/rapport_technique.md`](docs/rapport_technique.md)).

| Source                                                                        | Langue | Licence    | Usage                        |
| ----------------------------------------------------------------------------- | ------ | ---------- | ---------------------------- |
| [MediQAl](https://huggingface.co/datasets/ANR-MALADES/MediQAl) (OEQ)          | FR     | CC BY 4.0  | cas cliniques, triage        |
| [FrenchMedMCQA](https://huggingface.co/datasets/qanastek/frenchmedmcqa)       | FR     | Apache 2.0 | QCM médicaux                 |
| [MedQuAD](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset) | EN     | CC BY 4.0  | questions-réponses médicales |

## Structure du projet

```
.
├── src/triage/                 # package Python installable
│   ├── constants.py            # niveaux P1-P3, gabarit de prompt, expériences et adaptateurs
│   ├── data/                   # collecte, nettoyage, anonymisation, annotation,
│   │                           # construction des datasets, audit, export Hugging Face
│   ├── schemas/                # schémas Pandera (corpus, dataset HF, DPO)
│   ├── training/               # fine-tuning SFT LoRA, DPO
│   ├── evaluation/             # triage, QCM, réponses, coût, sécurité
│   ├── api/                    # API FastAPI de triage et règle de décision
│   └── utils/                  # dataset HF, chargement et scoring du modèle, MLflow, markdown, texte
├── tests/                      # tests de l'API (sans GPU)
├── deploy/azure/               # déploiement scripté sur Azure (VM GPU, Key Vault, HTTPS)
├── .github/workflows/          # CI/CD : lint, tests, image GHCR, déploiement du modèle sur tag
├── docs/                       # protocole, résultats, journal des expériences, RGPD
├── outputs/                    # rapports et métriques versionnés (poids exclus)
├── docker/                     # images de l'API et de l'entraînement GPU, dépendances figées
├── docker-compose.yml          # MLflow, entraînement, service vLLM + API
└── pyproject.toml              # métadonnées du package et dépendances
```

`data/`, `mlflow/` et les poids des modèles ne sont pas versionnés.

## Installation sur un nouvel ordinateur

### Prérequis

| Outil                                                             | Version                             | Utilité                                   |
| ----------------------------------------------------------------- | ----------------------------------- | ----------------------------------------- |
| [Git](https://git-scm.com/)                                       | récent                              | cloner le repo                            |
| [Python](https://www.python.org/downloads/)                       | 3.11                                | exécuter le code                          |
| GPU NVIDIA + pilote récent                                        | ≥ 6 Go de VRAM (testé sur RTX 2060) | entraînement et évaluation                |
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | backend WSL2 sous Windows           | serveur MLflow, entraînement conteneurisé |
| Compte [Hugging Face](https://huggingface.co/join)                | optionnel                           | seulement pour republier le dataset       |

Sans GPU, le code tourne sur CPU, mais l'entraînement complet devient
impraticable ; le mode `--quick` reste utilisable pour tester la chaîne.

### 1. Cloner le repo

```bash
git clone https://github.com/Christophe-Ringot/OC_P14_Agent_Triage_Medical.git
cd OC_P14_Agent_Triage_Medical
```

### 2. Créer l'environnement virtuel

Windows (PowerShell) :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Linux / macOS :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Installer PyTorch avec CUDA

À faire **avant** le reste, sinon pip installe la version CPU de PyTorch :

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

### 4. Installer le projet

```bash
pip install -e .
```

Pour reconstruire le dataset depuis les sources (anonymisation), ajouter
l'option `data` et les modèles spaCy :

```bash
pip install -e ".[data]"
python -m spacy download fr_core_news_md
python -m spacy download en_core_web_md
```

### 5. Vérifier l'installation

```bash
python -c "import torch, triage; print('GPU :', torch.cuda.is_available())"
```

La commande doit afficher `GPU : True`. Le dataset et le modèle de base sont
téléchargés automatiquement depuis Hugging Face au premier lancement (aucun
compte requis).

### 6. Démarrer MLflow

```bash
docker compose up -d mlflow
```

Interface : <http://localhost:5000>.

### 7. Test rapide de bout en bout

```bash
python -m triage.training.train_sft --quick
```

Entraîne les deux SFT sur 200 exemples (1 epoch) puis évalue sur 30 questions
par split : de quoi valider l'installation avant un entraînement complet.

## Utilisation

Toutes les commandes se lancent **depuis la racine du repo**, environnement
virtuel activé.

### Entraînement et évaluation

```bash
python -m triage.training.train_sft           # 2 SFT puis évaluation du triage -> outputs/triage_eval/
python -m triage.evaluation.analyze_triage    # calibration, métriques par cas, bootstrap
python -m triage.evaluation.error_analysis    # analyse des erreurs
python -m triage.evaluation.evaluate_mcqa     # QCM FrenchMedMCQA du test
python -m triage.evaluation.cost_sensitive    # règle de décision au coût (sous / sur-triage)
python -m triage.evaluation.evaluate_explanations  # explications du niveau, SFT vs DPO (GPU)
python -m triage.evaluation.compare_models    # tableaux et graphiques comparatifs -> outputs/figures/
```

Options utiles de `train_sft` : `--only 4_sft_medical_triage` (une seule
expérience), `--no-eval`, `--no-mlflow`.

### API de triage en local

```bash
pip install -e ".[api,dev]"
pytest                                   # tests de l'API, sans GPU
ruff check src tests && ruff format --check src tests  # lint et format
export TRIAGE_API_KEY=une-cle-aleatoire  # PowerShell : $env:TRIAGE_API_KEY="..."
python -m triage.api                     # http://127.0.0.1:8000/docs
```

Niveau décidé par les log-probabilités et la règle de coût, explication
générée, chaque appel journalisé : [`docs/api.md`](docs/api.md).

### Servir le modèle avec vLLM (Docker)

```bash
python -m triage.training.merge_adapter        # modèle fusionné (LoRA intégré aux poids)
docker compose --profile serve up -d --build   # vLLM + API, TRIAGE_API_KEY dans .env
python -m triage.evaluation.api_benchmark      # robustesse, latence, traçabilité
```

Sur la RTX 2060 : niveau en 0,12 s (p50), 2,5 s avec l'explication, mêmes
décisions qu'à l'évaluation sur 98 % du test ([`docs/api.md`](docs/api.md)).

### Tout lancer avec Docker

```bash
docker compose --profile train up -d --build
docker compose logs -f train
```

Démarre MLflow, construit l'image GPU, entraîne les deux SFT puis lance
l'évaluation (environ 14 h sur RTX 2060). Test rapide :
`docker compose --profile train run --rm train --quick`.

### Reconstruire le dataset

Nécessite l'option `[data]` et l'accès aux fichiers d'annotation (`data/`, non
versionné) :

```bash
python -m triage.data.collect_sources
python -m triage.data.clean_harmonize
python -m triage.data.anonymize
python -m triage.data.build_annotation_pool
python -m triage.data.annotate_priority
python -m triage.data.build_sft_datasets
python -m triage.data.audit_splits
python -m triage.data.export_hf_dataset
```

L'entraînement lit le dataset Hugging Face à une révision figée dans
[`src/triage/utils/hf_dataset.py`](src/triage/utils/hf_dataset.py) : après une
nouvelle publication, mettre à jour `DATASET_REVISION`.

## Suivi des expériences (MLflow)

L'expérience `triage-sft` est volontairement courte : **un run par modèle**
(1 à 6) et un run **`synthese`**.

- **run de modèle** : une dizaine de paramètres clés (LoRA ou DPO, données),
  les courbes par pas (loss train / validation, marges DPO), puis au plus une
  vingtaine de métriques : accuracy, F1 macro, rappel P1, sous et sur-triage
  en validation et en test, test avec la règle de coût (`test_cout_*`), et
  pour les modèles 4 et 6 le QCM et les jugements en aveugle ;
- **run `synthese`** : les graphiques de `outputs/figures/`, le tableau
  comparatif et les rapports ;
- le détail (matrices, métriques par classe, balayages) reste dans les
  rapports en artefacts ; les adaptateurs sont dans le Model Registry
  `triage-qwen3-lora` (alias `production` sur le modèle 4).

Pendant l'entraînement, `MetricsCallback` remplace le callback MLflow de
transformers (environ 180 paramètres et des dizaines de métriques par run) et ne
garde que les courbes utiles. Pour reconstruire l'expérience à partir des
fichiers produits, sans réentraîner :

```bash
python -m triage.training.backfill_mlflow            # remplace les runs reconstruits
python -m triage.training.backfill_mlflow --archive  # renomme d'abord l'expérience actuelle
```

Les scripts vérifient que le serveur MLflow répond avant de démarrer, pour
éviter un entraînement de plusieurs heures sans suivi.

## Limites

- Les niveaux de priorité de référence sont **pré-annotés par LLM** selon une
  grille documentée, **sans validation clinique** par un médecin urgentiste.
- Jeux de validation et de test réduits (moins de 80 groupes de cas chacun) :
  intervalles de confiance larges.
- Le sous-triage persiste : 7,0 % en test et 16,2 % en validation au niveau le
  plus probable, 5,5 % et 9,0 % avec la règle de coût. Un usage réel imposerait
  une relecture humaine des cas incertains (drapeau `a_revoir` de l'API).
- Modèle de 1,7 milliard de paramètres : connaissances médicales limitées,
  risque d'hallucination dans les explications.

## Feuille de route

- [x] Dataset SFT anonymisé, annoté et publié sur Hugging Face
- [x] SFT LoRA, suivi MLflow, évaluation comparative du triage
- [x] Règle de décision au coût, DPO testée (deux variantes) et comparée sous le même protocole
- [x] Partie expérimentale finalisée : graphiques comparatifs, qualité des explications après DPO, interprétation ([`docs/resultats_sft_dpo.md`](docs/resultats_sft_dpo.md))
- [x] Modèle final et jeu d'évaluation clinique publiés sur Hugging Face
- [x] Relecture clinique de 50 annotations
- [x] API FastAPI locale (clé d'API, logs de chaque décision, tests) : [`docs/api.md`](docs/api.md)
- [x] Service par vLLM en Docker (modèle fusionné, parité avec l'évaluation, banc de test) : [`docs/api.md`](docs/api.md)
- [x] Endpoint de démonstration sur Azure (GPU T4, HTTPS, Key Vault) : https://triage-p14-2219.francecentral.cloudapp.azure.com/docs, [`docs/deploiement_azure.md`](docs/deploiement_azure.md)
- [x] CI/CD GitHub Actions (lint, tests, image GHCR, déploiement d'une version du modèle sur tag) : [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
- [x] Rapport technique : méthode, métriques, check-list go/no-go, monitoring : [`docs/rapport_technique.md`](docs/rapport_technique.md)

## Documentation

| Document                                                     | Contenu                           |
| ------------------------------------------------------------ | --------------------------------- |
| [`docs/rapport_technique.md`](docs/rapport_technique.md) | **rapport technique : méthode, résultats, déploiement, go / no-go** |
| [`docs/resultats_sft_dpo.md`](docs/resultats_sft_dpo.md) | **synthèse SFT / DPO : graphiques, explications, interprétation** |
| [`docs/deploiement_azure.md`](docs/deploiement_azure.md) | déploiement sur Azure (VM GPU, Key Vault, HTTPS) |
| [`docs/comparaison_triage.md`](docs/comparaison_triage.md)   | protocole et résultats de triage  |
| [`docs/experiments.md`](docs/experiments.md)                 | journal de toutes les expériences |
| [`docs/triage_grid.md`](docs/triage_grid.md)                 | grille d'annotation P1/P2/P3      |
| [`docs/evaluation_criteria.md`](docs/evaluation_criteria.md) | critères d'évaluation, modèle final |
| [`docs/evaluation_reponses.md`](docs/evaluation_reponses.md) | qualité des réponses, jugement en aveugle |
| [`docs/api.md`](docs/api.md) | API de triage : lancement, endpoints, essais |
| [`docs/rgpd_anonymisation.md`](docs/rgpd_anonymisation.md)   | démarche d'anonymisation RGPD     |

## Auteur

**Christophe Ringot** : [GitHub](https://github.com/Christophe-Ringot) ·
[Hugging Face](https://huggingface.co/christophe-ringot)
