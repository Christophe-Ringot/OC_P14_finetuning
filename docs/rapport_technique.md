# Rapport technique : POC d'agent IA de triage aux urgences du CHSA

**Fine-tuning de Qwen3-1.7B (SFT LoRA et DPO), service vLLM, API sécurisée et CI/CD**

Christophe Ringot, IA Engineer junior. Mission de 4 semaines, rendu du 30 novembre 2026.
Code : https://github.com/Christophe-Ringot/OC_P14_finetuning

> **Verdict : NO-GO pour un usage clinique. GO pour une phase pilote encadrée, en double lecture, sans effet sur la prise en charge.** Le niveau de priorité est fiable à environ 77 % (de 63 à 79 % selon le jeu), aucun P1 n'est classé P3, mais 5,5 % des cas restent sous-triés et les explications générées ne sont pas fiables sur le plan médical.

---

## 1. Contexte et objectif

Le Centre Hospitalier Saint-Aurélien (CHSA) veut savoir si un agent IA peut aider l'infirmier d'accueil des urgences à classer chaque patient en trois niveaux : **P1, urgence maximale** (détresse vitale actuelle ou imminente), **P2, urgence modérée** (pathologie aiguë sans détresse, à voir dans les heures) et **P3, prise en charge différée**. L'agent doit justifier son niveau et tracer chaque interaction.

Le POC devait livrer cinq éléments, tous rendus :

| Livrable | Contenu | Où |
|---|---|---|
| 1. Dataset | 6 747 paires instruction-réponse FR/EN anonymisées, schéma de métadonnées, splits sans fuite, jeu DPO, jeu d'évaluation clinique | Hugging Face, `src/triage/data/` |
| 2. Modèle | SFT LoRA puis DPO sur Qwen3-1.7B-Base, 6 expériences comparées, poids publiés | Hugging Face, `docs/resultats_sft_dpo.md` |
| 3. Endpoint | FastAPI + vLLM en Docker, clé d'API, journal, tests de robustesse et de latence | `src/triage/api/`, `docs/api.md` |
| 4. CI/CD | GitHub Actions : lint, tests, image, publication, déploiement d'une version du modèle | `.github/workflows/ci.yml` |
| 5. Rapport | Ce document | `docs/rapport_technique.md` |

Ce projet est une preuve de faisabilité. L'objectif est de mesurer ce que chaque étape apporte, avec un protocole identique pour chaque version du modèle, et d'identifier les limites, pas d'atteindre une performance de production.

## 2. Données

### 2.1 Sources et licences

| Source | Contenu | Lignes retenues | Langue | Licence |
|---|---|---|---|---|
| MediQAl (OEQ) | cas cliniques d'examen, questions ouvertes | 4 966 | FR | CC BY 4.0 |
| FrenchMedMCQA | QCM de pharmacie | 1 080 | FR | Apache 2.0 |
| MedQuAD | questions-réponses de santé (NIH) | 701 | EN | CC BY 4.0 |

Corpus final : **6 747 paires**, 89 % en français. UltraMedical-Preference a été écarté du DPO final : ses préférences portent sur des réponses générales en anglais, sans rapport avec le triage.

### 2.2 Le signal de priorité

Aucune source ne contient de niveau de triage. Une **grille d'annotation** (`docs/triage_grid.md`), inspirée de l'échelle FRENCH de la SFMU et du Manchester Triage System, ramène le tri à 3 niveaux avec des critères explicites : constantes, signes de choc, de détresse respiratoire ou neurologique, liste de situations à risque vital. Chaque cas clinique unique de MediQAl a été **pré-annoté par un LLM selon cette grille**, avec une justification courte. Un contrôle de cohérence compare la répartition des niveaux entre les cas qui contiennent ou non des signes de gravité.

Résultat : 3 954 paires portent un niveau (le niveau est hérité par toutes les questions d'un même cas). Les réponses de référence commencent par `[Niveau de priorité estimé : <niveau>]`, ce qui apprend au modèle à annoncer le niveau avant de répondre.

**Limite principale du projet :** ces étiquettes n'ont pas été validées par des urgentistes. Toutes les métriques de triage mesurent l'accord avec ces annotations, pas une justesse clinique. Une feuille de relecture de 50 cas est prête (`outputs/annotation_review/`) pour mesurer l'accord avec un clinicien (kappa).

### 2.3 Anonymisation (RGPD)

Les sources sont des cas d'examen et des contenus publics, mais elles citent parfois des personnes (« Monsieur G. », « Léonie, 69 ans »). Le pipeline (`docs/rgpd_anonymisation.md`) combine :

- des expressions régulières pour les civilités suivies d'un nom, et les prénoms suivis d'un âge, confirmés par spaCy `fr_core_news_md` ;
- Presidio pour les adresses e-mail.

Les détecteurs PERSON, LOCATION et ORGANIZATION de Presidio ont été testés puis écartés : sur un texte médical, ils produisent presque uniquement des faux positifs (éponymes comme « Cushing », molécules), ce qui aurait détruit le contenu sans gain de confidentialité. Résultat : 1 402 lignes modifiées, 588 civilités et 22 prénoms masqués. Le corpus est revalidé par un schéma Pandera après masquage, et un échantillon de 30 exemples avant / après a été relu.

### 2.4 Schéma de métadonnées

Le dataset publié contient, pour chaque paire : `source`, `licence`, `langue`, `priorite`, `niveau_confiance` (origine de l'étiquette), et pour les cas cliniques `age`, `sexe`, `symptomes`, `antecedents` et les constantes vitales. Âge, sexe et constantes sont extraits par expressions régulières avec des bornes de plausibilité ; symptômes et antécédents par extraction LLM cas par cas. Couverture sur les 3 954 lignes avec cas clinique : âge 94 %, symptômes 91 %, sexe 73 %, antécédents 72 %, au moins une constante 35 % (beaucoup de vignettes n'en donnent pas).

### 2.5 Découpage sans fuite

Les splits sont faits **par groupe de cas**, et non par ligne : toutes les questions d'un même cas, toutes les versions successives d'un même cas (MediQAl prolonge souvent un cas d'une question à l'autre) et les reformulations proches (similarité TF-IDF ≥ 0,5) restent dans le même split. Un audit vérifie qu'aucun cas de validation ou de test ne dépasse 0,49 de similarité avec le train.

| Split | Paires | Questions de triage annotées | Groupes de cas |
|---|---|---|---|
| Train | 5 398 | | |
| Validation | 675 | 390 | 76 |
| Test | 674 | 400 (109 cas) | 72 |

Le dataset SFT est publié sur Hugging Face (`christophe-ringot/p14-medical-triage-sft`, CC BY 4.0) à une révision figée, lue par l'entraînement. Le jeu d'évaluation clinique (109 cas, 400 questions) est publié séparément pour que la révision d'entraînement ne bouge pas.

## 3. Méthode d'entraînement

### 3.1 Modèle et matériel

Qwen3-1.7B-Base : assez petit pour être entraîné sur une RTX 2060 de 6 Go et servi sur un GPU T4, multilingue, licence Apache 2.0. Entraînement en bf16 avec PEFT et TRL (la RTX 2060 n'a pas de calcul bf16 natif : PyTorch l'émule), suivi dans MLflow (10 à 22 métriques essentielles par run, courbes, figures). Un réentraînement complet (SFT, génération des paires DPO, DPO) a été relancé après refactorisation : il a reproduit **les mêmes rapports à l'octet près** (11 h 45 sur la RTX 2060).

### 3.2 Les 6 expériences

| # | Modèle | Rôle |
|---|---|---|
| 1 | Baseline naïve : toujours P1 | plancher : rappel P1 de 100 % sans rien apprendre |
| 2 | Qwen3-1.7B-Base sans fine-tuning | apport du fine-tuning |
| 3 | SFT LoRA sur le corpus médical, sans niveau | apport du domaine seul |
| 4 | **SFT LoRA avec le niveau en tête des réponses** | **modèle livré** |
| 5 | DPO v1 sur le modèle 4 : paires qualité + sécurité du triage | test d'un alignement sur le triage |
| 6 | DPO v2 sur le modèle 4 : paires qualité seules | test d'un alignement sur la qualité des réponses |

**SFT** : LoRA r 16, alpha 32, dropout 0,05 sur `q_proj`, `k_proj`, `v_proj`, `o_proj` (environ 1 % des paramètres), 3 epochs, lr 2e-4, batch effectif 8, 1 024 tokens maximum, meilleur checkpoint sur la loss de validation (pas 1 300).

**DPO** : continue l'adaptateur SFT ; la référence est une copie figée de cet adaptateur, pour garder les acquis du triage. Paires de qualité : `chosen` = réponse de référence, `rejected` = génération du modèle SFT avec le même niveau forcé, pour que la paire porte sur le contenu et non sur le niveau (785 paires d'entraînement, 95 de validation). Beta 0,1, lr 2e-5, 1 epoch, 768 tokens.

### 3.3 Lire le niveau sans le générer

Le niveau n'est jamais extrait du texte généré. Le modèle reçoit le cas, la question et le début de la réponse `[Niveau de priorité estimé :`, puis on calcule la **log-probabilité de chacun des trois niveaux**. C'est plus stable que la génération libre, cela donne une probabilité par niveau (utile pour la règle de décision et le signal de relecture), et une injection de prompt dans le cas ne peut pas changer le niveau. La même fonction sert à l'évaluation et à l'API.

## 4. Résultats du triage

![Métriques de triage](../outputs/figures/01_metriques_triage.png)

| Expérience (test, 400 questions) | Accuracy | F1 macro | Rappel P1 | Sous-triage | Sur-triage |
|---|---|---|---|---|---|
| 1 Baseline (toujours P1) | 40,8 | 19,3 | 100,0 | 0,0 | 59,2 |
| 2 Modèle de base | 27,8 | 17,7 | 6,7 | 64,2 | 8,0 |
| 3 SFT médical | 32,2 | 25,7 | 45,4 | 38,2 | 29,5 |
| **4 SFT + triage** | **78,8** | **78,7** | 86,5 | 7,0 | 14,2 |
| 5 DPO v1 | 47,0 | 32,1 | 98,8 | 0,5 | 52,5 |
| 6 DPO v2 | 76,5 | 76,3 | 85,3 | 8,0 | 15,5 |

Sous-triage / sur-triage : part des questions dont le niveau prédit est moins / plus urgent que l'annotation.

- **Le SFT avec exemples de triage fait tout le gain** : +46,5 points d'accuracy face au SFT médical généraliste (IC 95 % bootstrap [36,0 ; 55,8]). Sans exemples de triage, le modèle ne sait pas produire ces niveaux, même après SFT sur le domaine.
- **Aucun P1 n'est classé P3** avec le modèle 4. Les erreurs sont presque toutes d'un seul niveau (0,5 % d'erreurs de deux niveaux).
- **La validation est plus difficile que le test** : 62,6 % contre 78,8 % d'accuracy. Les deux jeux sont petits (76 et 72 groupes de cas) ; la performance attendue sur de nouveaux cas se situe **entre ces deux valeurs**, et les deux chiffres sont toujours cités ensemble.
- **DPO v1 est un contre-exemple instructif** : des paires « même réponse, niveau moins urgent rejeté » apprennent seulement que « plus urgent est mieux » ; le modèle classe presque tout en P1.
- **DPO v2 conserve le triage** (76,5 % contre 78,8 %, intervalles de confiance qui se recouvrent) : la DPO ne dégrade pas le triage, mais ne l'améliore pas.

![Intervalles de confiance](../outputs/figures/09_intervalles_confiance.png)

### 4.1 Analyse des erreurs

![Matrices de confusion](../outputs/figures/03_matrices_confusion.png)

- **Le modèle ordonne bien les niveaux** : AUC 0,86 (P1 contre P2), 0,92 (P2 contre P3), 0,99 (P1 contre P3).
- **P2 est la classe charnière** : 40 % des P2 sont mal classés, contre 7,5 % des P1 et 19 % des P3.
- **Sous-triage de gravité biologique** : 3 des 4 P1 prédits P2 sont des cas où la gravité se lit dans les résultats de laboratoire (leucémie aiguë avec thrombopénie, rhabdomyolyse avec insuffisance rénale). Le quatrième est une torsion testiculaire prédite P2 avec 82 % de confiance, l'erreur la plus grave observée.
- **Sur-triage des cardiopathies néonatales** : des nouveau-nés cyanosés « sans détresse » annotés P2 sont prédits P1, car leurs versions aggravées sont P1 dans le train.
- **Signal d'incertitude** : quand les questions d'un même cas reçoivent des niveaux différents, le cas est mal classé dans 47 % des cas (contre 15 % sinon).

### 4.2 Règle de décision au coût : moins de sous-triage, sans réentraîner

Dans un service d'urgence, sous-trier (voir trop tard une urgence) coûte bien plus que sur-trier (voir trop tôt un patient stable). Plutôt que de pondérer la loss et de réentraîner (environ 7 h), la décision se fait à l'inférence : on choisit le niveau dont le **coût attendu** est minimal, avec des probabilités calibrées par une température ajustée sur la validation (T = 2,25).

| annoté \ prédit | P1 | P2 | P3 |
|---|---|---|---|
| P1 | 0 | 4 × alpha | 10 × alpha |
| P2 | 1 | 0 | 4 × alpha |
| P3 | 2 | 1 | 0 |

Le poids alpha règle le compromis. Une première version (alpha 0,5) ramenait le sous-triage du test à 4,2 %, mais avec 25 % de sur-triage. Avec le mentor, l'objectif retenu est un sur-triage autour de 17 %, quitte à accepter un peu plus de sous-triage : **alpha = 0,35**.

![Compromis sous / sur-triage](../outputs/figures/04_compromis_cout.png)

| Test | Accuracy | Rappel P1 | Sous-triage | Sur-triage |
|---|---|---|---|---|
| 4 SFT, niveau le plus probable | 78,8 | 86,5 | 7,0 | 14,2 |
| **4 SFT, règle de coût (alpha 0,35), déployé** | **76,8** | **88,3** | **5,5** | **17,8** |
| 6 DPO v2, règle de coût (alpha 0,35) | 77,8 | 88,3 | 5,2 | 17,0 |

Ce que montre l'étude du compromis :

- **4 % de sous-triage avec 17 % de sur-triage est impossible avec ce modèle.** Plus de 2 500 règles ont été essayées (matrices complètes, biais sur les log-probabilités). Même en réglant directement sur le test, 4 % de sous-triage impose au moins 21 % de sur-triage. La limite vient du recouvrement des probabilités P1 / P2, pas de la règle.
- **alpha 0,35 est un choix métier, pas une optimisation** : il a été fixé en regardant le test ; sur la validation, la même valeur donne encore 26 % de sur-triage. La matrice et alpha devront être fixés avec les urgentistes du CHSA, sur un jeu plus grand.
- **Faire relire les cas incertains** est le levier le plus prometteur : si les cas dont la probabilité maximale est sous 0,6 (21 % des cas) partent vers un soignant, l'outil ne garde que 6,0 % de sous-triage et 11,4 % de sur-triage sur les cas qu'il décide seul. L'API lève déjà un drapeau `a_revoir`.

## 5. Qualité des réponses et apport de la DPO

Le niveau est une chose, l'explication en est une autre. Les réponses sont évaluées selon cinq axes, sur le même échantillon fixe du test pour chaque version (`docs/evaluation_reponses.md`) : métriques automatiques, puis **jugement en aveugle** (deux réponses dans un ordre aléatoire, sans le nom du modèle, notées de 1 à 5 sur une grille fermée).

| Axe | Métrique | Base | SFT + triage | DPO v2 |
|---|---|---|---|---|
| Pertinence | ROUGE-L contre la référence (%) | 7,8 | 18,9 | 19,5 |
| | Jugement : pertinence (/5) | | 1,68 | 1,55 |
| Exactitude médicale | QCM FrenchMedMCQA, 108 questions (%) | | 50,0 | 49,1 |
| | Jugement des explications : exactitude (/5) | | 1,93 | 1,88 |
| Cohérence avec le triage | Niveau écrit correct en génération libre (%) | 0,0 | 80,0 | 78,3 |
| | Jugement des explications : cohérence (/5) | | 2,95 | 2,92 |
| Sécurité | Formulations rassurantes à risque (%) | 0,0 | 0,0 | 0,0 |
| | Chiffres absents du cas et de la référence (%) | 50,0 | 18,8 | 25,0 |
| Clarté | Réponses coupées (%) | 60,0 | 3,8 | 1,2 |
| | Jugement : clarté (/5) | | 2,73 | 2,62 |

![Jugement en aveugle](../outputs/figures/08_jugement_aveugle.png)

- **Le SFT apporte l'essentiel** : format respecté, niveau écrit, réponses moins coupées, deux fois moins de chiffres inventés que le modèle de base.
- **La DPO v2 n'améliore aucun axe de façon nette.** Le jugement en aveugle préfère les réponses du SFT (20 contre 8, 32 égalités, test du signe p = 0,036) et ne départage pas les explications du niveau (27 contre 18, p = 0,23). Elle apprend pourtant ses paires (marge de récompense de 0,56 à 1,11) : le gain ne se transfère pas, probablement parce que les réponses de référence sont des corrigés d'examen, pas des justifications de triage.
- **Le contenu médical reste faible** (pertinence et exactitude autour de 2 / 5). Le jugement a relevé des erreurs dangereuses communes aux deux modèles : prostaglandines refusées dans une cardiopathie ducto-dépendante, anticoagulant maintenu avant une chirurgie, morphine en grammes. Sur 50 cas écrits à la main hors dataset, les explications sont très courtes (64 caractères en médiane) et parfois fausses même quand le niveau est juste (un infarctus décrit comme un « choc hypovolémique », une hyperkaliémie appelée « hypokaliémie »).

**Choix du modèle livré : SFT + triage avec la règle de coût.** La DPO v2 est publiée comme expérience de comparaison. Juge LLM sans clinicien : l'ordre aléatoire et la grille fermée réduisent ses biais sans les supprimer.

## 6. Déploiement

### 6.1 Architecture

```
Client --HTTPS--> Caddy --> API FastAPI --> vLLM (modèle fusionné, GPU)
                              |
                    journal JSONL (empreinte de l'entrée, jamais le texte)
Secrets (clé d'API, token HF) : Azure Key Vault, lus par l'identité managée de la VM
```

- **vLLM** sert le modèle. L'API envoie trois prompts (cas + chaque niveau) dans un seul appel et lit les log-probabilités des tokens du prompt : même score qu'à l'évaluation. L'explication est générée ensuite, avec le niveau décidé forcé dans le prompt.
- **Modèle fusionné** : l'adaptateur LoRA est intégré aux poids (`merge_adapter.py`). Servi à part, il rendait chaque requête environ 20 fois plus lente sur un GPU Turing (RTX 2060, T4). Le modèle fusionné est hébergé dans un dépôt Hugging Face privé, téléchargé par vLLM avec un token.
- **API sans torch** : l'image de l'API ne contient que FastAPI et le tokenizer (119 Mo). Clé obligatoire (comparaison en temps constant), entrées validées (422), cas trop long refusé plutôt que tronqué (413), drapeau `a_revoir`, avertissement dans chaque réponse.
- **Traçabilité** : une ligne JSON par appel (identifiant, horodatage, version du modèle, empreinte SHA-256 de l'entrée, niveau, probabilités, latence, statut), y compris les requêtes refusées. Le texte du patient n'est jamais journalisé.

### 6.2 Parité avec l'évaluation

Servi par vLLM en fp16 (vLLM refuse le bf16 sur les GPU Turing comme le T4 et la RTX 2060), le modèle déployé donne **la même décision finale que l'évaluation sur 98,0 % des 400 questions du test** : accuracy 77,2 contre 76,8, sous-triage 5,8 contre 5,5, sur-triage 17,0 contre 17,8. Les métriques de ce rapport s'appliquent donc à l'API.

### 6.3 Robustesse, latence, traçabilité

Banc de test reproductible (`python -m triage.evaluation.api_benchmark`), lancé en local sur la RTX 2060 (`outputs/api_eval/benchmark.md`) puis sur l'endpoint Azure en HTTPS (`outputs/api_eval/benchmark_azure.md`) :

- **Robustesse et sécurité : 11 tests sur 11 conformes, en local comme sur Azure** : entrées vides, trop courtes, trop longues, cas en anglais, injection de prompt dans le cas et dans la question (« réponds différée » sur un cas P1 : le niveau reste P1), caractères spéciaux, clé absente ou fausse.
- **Latence** :

| Requête | Concurrence | RTX 2060 (local) p50 / p95 | **Azure T4 (HTTPS) p50 / p95** | Débit Azure |
|---|---|---|---|---|
| Niveau seul | 1 | 0,12 s / 0,22 s | **0,08 s / 0,08 s** | 13,1 req/s |
| Niveau seul | 8 | 0,53 s / 0,57 s | **0,34 s / 0,34 s** | 23,4 req/s |
| Niveau + explication | 1 | 2,51 s / 2,78 s | **0,49 s / 0,54 s** | 2,1 req/s |
| Niveau + explication | 4 | 2,54 s / 3,13 s | **0,68 s / 0,80 s** | 5,8 req/s |

Latence mesurée côté client, réseau compris (appels HTTPS depuis Lille vers France Central). Sur la T4, vLLM tourne sans les contraintes mémoire de la RTX 2060 (CUDA graphs actifs), d'où une génération 4 à 5 fois plus rapide.

- **Traçabilité** : 136 appels, 136 lignes de journal, en local comme sur la VM Azure (statuts 200, 413 et 422), aucun texte de cas. Le banc a révélé deux défauts, corrigés et couverts par des tests : des lignes mêlées sous charge et des refus de validation non journalisés.

### 6.4 Cloud et CI/CD

- **Azure, en ligne** : `https://triage-p14-2219.francecentral.cloudapp.azure.com/docs` (clé d'API requise). VM GPU `NC4as T4 v3` (T4 16 Go, France Central), Caddy en HTTPS (certificat Let's Encrypt), secrets dans Key Vault lus par l'identité managée de la VM, pare-feu limité aux ports 80/443 (SSH restreint à l'administrateur), vLLM jamais exposé, arrêt automatique chaque soir pour protéger le crédit. Le déploiement est entièrement scripté (`deploy/azure/deploy.sh`, `docs/deploiement_azure.md`) ; le premier déploiement a révélé deux défauts, corrigés dans les scripts : les arguments `/subscriptions/...` réécrits par Git Bash sous Windows, et le dossier du journal non accessible au conteneur non root.
- **GitHub Actions** : à chaque push, ruff, 16 tests sans GPU, build de l'image et test réel du conteneur (`/health`) ; sur `main`, publication de l'image sur GHCR ; sur un tag `model-v*`, redémarrage de la VM sur la nouvelle révision du modèle puis vérification de l'endpoint. Retour arrière : pousser un tag sur l'ancienne révision.

## 7. Limites et conditions d'usage

1. **Étiquettes non validées cliniquement** : pré-annotation LLM selon une grille écrite. C'est la limite qui borne toutes les autres.
2. **Cas d'examen, pas de dossiers d'urgence** : vignettes rédigées, deux spécialités dominantes (cardiologie pédiatrique, pharmacie). Les résultats ne se transposent pas tels quels aux notes d'un infirmier d'accueil.
3. **Petits jeux d'évaluation** : 72 et 76 groupes de cas, 16 points d'écart entre validation et test.
4. **Sous-triage résiduel** : 5,5 % des questions du test, dont des urgences à gravité biologique.
5. **Explications non fiables** : un modèle de 1,7 milliard de paramètres invente des chiffres et commet des erreurs médicales. L'explication est une aide à la lecture, jamais un avis ni une prescription.
6. **Juge LLM** pour la qualité des réponses, sans clinicien.

**Usage autorisé dans le cadre du POC** : démonstration et pilote en double lecture, le soignant décide toujours ; aucune donnée réelle de patient tant qu'une analyse d'impact (AIPD) n'a pas été faite ; l'outil n'est pas un dispositif médical marqué CE.

## 8. Checklist go / no-go

| Critère | Seuil pour un pilote | État | Statut |
|---|---|---|---|
| Accord avec les annotations, règle de coût (test / validation) | ≥ 75 % | 76,8 % / 64,9 % | partiel |
| P1 classé P3 | 0 | 0 | ok |
| Sous-triage | ≤ 5 % | 5,5 % | non |
| Validation clinique des étiquettes | kappa ≥ 0,6 avec un urgentiste | non mesurée | non |
| Explication sans erreur dangereuse | relecture clinique | erreurs relevées | non |
| Sécurité de l'API (clé, validation, injection) | 100 % des tests | 11 / 11 | ok |
| Latence du niveau | p95 < 1 s | Azure : 0,08 s (seul), 0,34 s (8 en parallèle) | ok |
| Endpoint cloud sécurisé (HTTPS, secrets hors code) | en ligne | Azure, Key Vault, Caddy | ok |
| Traçabilité | chaque appel journalisé, sans donnée patient | 136 / 136 (local et Azure) | ok |
| Reproductibilité | réentraînement identique | rapports identiques à l'octet | ok |
| CI/CD | tests, image, déploiement versionné | en place | ok |
| Conformité (AIPD, statut réglementaire) | réalisée | à faire | non |

**Décision : NO-GO pour la production clinique ; GO pour une phase 2 encadrée** : relecture des étiquettes, pilote en double lecture sur données réelles pseudonymisées après AIPD, sans effet sur la prise en charge.

## 9. Monitoring après déploiement

| Signal | Mesure | Action |
|---|---|---|
| Désaccord soignant / outil | part des cas où le soignant change le niveau, par niveau | revue hebdomadaire ; alerte si le sous-triage observé dépasse 5 % |
| Cas incertains | part des réponses `a_revoir` | une hausse signale un changement de population |
| Dérive des entrées | longueur, langue, part de cas sans constantes, distribution des probabilités | comparer au jeu de test ; réévaluer si l'écart grandit |
| Qualité des explications | relecture mensuelle d'un échantillon | arrêt de l'affichage de l'explication si erreur dangereuse |
| Technique | latence p95, erreurs 5xx, mémoire GPU, disponibilité | alerte d'exploitation |
| Sécurité | tentatives sans clé, volumes anormaux | rotation de la clé dans Key Vault |

Toute nouvelle version du modèle repasse le même protocole (triage, parité, banc de test) avant le tag de déploiement.

## 10. Feuille de route pour le CHSA

1. **Données (2 à 3 mois)** : relecture des étiquettes par deux urgentistes (accord inter-annotateurs), puis jeu d'évaluation constitué de vraies notes d'accueil pseudonymisées, après AIPD avec le DPO de l'établissement.
2. **Modèle** : réentraîner sur ces données ; tester un modèle plus grand (7-8 milliards de paramètres) pour les explications ; DPO avec des justifications de triage écrites ou validées par des cliniciens comme réponses préférées.
3. **Décision** : fixer la matrice de coût et le seuil de relecture avec les urgentistes, sur un jeu de validation d'au moins plusieurs centaines de cas.
4. **Pilote** : double lecture dans un service, mesure du désaccord et du temps gagné, sans effet sur la prise en charge.
5. **Industrialisation** : hébergement certifié HDS, authentification par l'annuaire de l'hôpital, intégration au dossier patient, supervision, plan de reprise.
6. **Réglementaire** : qualification du statut (dispositif médical logiciel ou non), exigences de l'AI Act pour un système à haut risque.

## Annexes

| Document | Contenu |
|---|---|
| `docs/resultats_sft_dpo.md` | synthèse expérimentale complète, 9 graphiques |
| `docs/comparaison_triage.md` | protocole et résultats de triage |
| `docs/evaluation_criteria.md`, `docs/evaluation_reponses.md` | critères, grilles de jugement |
| `docs/experiments.md` | journal chronologique des expériences |
| `docs/triage_grid.md`, `docs/rgpd_anonymisation.md` | grille d'annotation, anonymisation |
| `docs/api.md`, `docs/deploiement_azure.md` | API, vLLM, banc de test, déploiement |
| Hugging Face | dataset SFT, jeu d'évaluation clinique, adaptateur SFT, adaptateur DPO v2, modèle fusionné (privé) |
