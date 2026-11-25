# Partie experimentale SFT / DPO : resultats et interpretation

Document de synthese de la partie experimentale. Il reprend, dans l'ordre, les modeles entraines, les metriques de triage, la regle de decision au cout, la qualite des explications apres DPO, puis l'interpretation et les limites. Le detail chronologique est dans [`experiments.md`](experiments.md), le protocole de triage dans [`comparaison_triage.md`](comparaison_triage.md).

Rappel de l'objectif : demontrer la **faisabilite** d'un agent qui propose un niveau de priorite (P1 urgence maximale, P2 moderee, P3 differee) et une explication globalement coherente. C'est un POC pedagogique, pas un dispositif medical : toute classification et toute explication devraient etre validees par des experts medicaux avant un usage reel.

## Reproduire cette page

Tout ce qui suit se regenere sans GPU a partir des sorties versionnees, sauf la generation des explications :

```bash
python -m triage.evaluation.compare_models                 # tableaux + graphiques (outputs/figures/)
python -m triage.evaluation.evaluate_explanations          # explications SFT et DPO v2 (GPU, ~1 h sur RTX 2060)
python -m triage.evaluation.blind_judgment summarize --set explications
python -m triage.evaluation.explanation_examples           # exemples commentes
```

## 1. Les modeles compares

Meme modele de base (`Qwen/Qwen3-1.7B-Base`), memes splits regroupes par cas clinique, meme methode de prediction (log-probabilite de chaque niveau, mode choisi sur la validation).

| # | Modele | Entrainement | Role |
|---|---|---|---|
| 1 | Baseline naive | aucun, toujours P1 | plancher (rappel P1 100 %) |
| 2 | Modele de base | aucun | apport du fine-tuning |
| 3 | SFT medical | LoRA, reponses sans niveau | apport du domaine medical seul |
| 4 | **SFT medical + triage** | LoRA, niveau en tete des reponses des cas annotes | modele livre |
| 5 | DPO v1 | 4 + DPO, paires qualite et securite triage | penaliser le sous-triage par preference |
| 6 | DPO v2 | 4 + DPO, paires qualite seules | ameliorer les explications sans toucher au triage |

Entrainements : LoRA r 16, alpha 32, q/k/v/o_proj, lr 2e-4, 3 epochs, meilleur checkpoint au pas 1300 (SFT) ; DPO beta 0,1, lr 2e-5, 1 epoch, reference = copie figee de l'adaptateur SFT.

![Courbes SFT](../outputs/figures/05_courbes_sft.png)

Les deux SFT ont le meme profil : la loss de validation baisse jusqu'au pas 1300 (epoch ~1,9) puis remonte legerement, le checkpoint 1300 est retenu. Le SFT avec triage a une loss plus basse (1,384 contre 1,532) : le prefixe de niveau est court et appris vite.

![Courbes DPO](../outputs/figures/06_courbes_dpo.png)

En DPO, la v2 (qualite seule) fait baisser la loss des paires qualite et monter leur marge (0,56 -> 1,11) **sans rien apprendre sur les paires securite** (loss ~0,69 = log 2, marge ~0) : elle ne touche pas au triage, comme voulu. La v1 apprend les deux, et la marge securite monte a 1,25 : le modele apprend "un niveau plus urgent est toujours prefere". Les points de la v1 apres le pas 75 viennent d'une reprise defectueuse apres une coupure du PC ; l'adaptateur evalue est celui du pas 75 (verifie par md5).

## 2. Triage : metriques et graphiques

Source : [`outputs/triage_eval/comparaison_modeles.md`](../outputs/triage_eval/comparaison_modeles.md). Test : 400 questions, 109 cas, 72 groupes ; validation : 390 questions, 76 groupes.

![Metriques de triage](../outputs/figures/01_metriques_triage.png)

| Modele (decision argmax) | Acc. val. | Acc. test | F1 test | Rappel P1 | Sous-triage | Sur-triage |
|---|---|---|---|---|---|---|
| 1 Baseline naive | 34,4 | 40,8 | 19,3 | 100,0 | 0,0 | 59,2 |
| 2 Modele de base | 31,0 | 27,8 | 17,7 | 6,7 | 64,2 | 8,0 |
| 3 SFT medical | 29,5 | 32,2 | 25,7 | 45,4 | 38,2 | 29,5 |
| **4 SFT + triage** | **62,6** | **78,8** | **78,7** | 86,5 | 7,0 | 14,2 |
| 5 DPO v1 | 45,1 | 47,0 | 32,1 | 98,8 | 0,5 | 52,5 |
| 6 DPO v2 | 62,8 | 76,5 | 76,3 | 85,3 | 8,0 | 15,5 |

![Intervalles de confiance](../outputs/figures/09_intervalles_confiance.png)

Lecture :

- **Les exemples de triage font le resultat**, pas le fine-tuning medical en soi : le SFT medical (3) reste au niveau du modele de base, le SFT triage (4) gagne 46,5 points d'accuracy (IC 95 % [36,0 ; 55,8]).
- **La DPO v2 conserve le triage** : 76,5 % contre 78,8 % en test, 62,8 % contre 62,6 % en validation. Les intervalles se recouvrent largement ([65,0 ; 86,4] contre [68,1 ; 87,6]) : pas de difference demontrable.
- **La DPO v1 s'effondre vers P1** (sur-triage 52,5 %) : avec des paires securite toujours dans le meme sens, la preference apprise est "plus urgent = mieux", sans contre-exemple.
- Le resultat se cite en **fourchette** : de 63 % (validation) a 79 % (test), avec des jeux de 72 a 76 groupes.

![Matrices de confusion](../outputs/figures/03_matrices_confusion.png)

Les erreurs du SFT et de la DPO v2 sont presque toutes d'un seul niveau, **aucun P1 n'est classe P3**. P2 est la classe charniere (rappel 64,5 % pour le SFT) : un cas P2 est souvent confondu avec P1 (38 questions) ou P3 (6).

## 3. Sous-triage et sur-triage : la regle de decision au cout

Piste demandee en mentorat : penaliser differemment sous-triage et sur-triage **sans reentrainer**, en particulier pour les predictions limites. Le modele donne une probabilite par niveau (softmax des log-probabilites, temperature ajustee sur la validation) ; au lieu du niveau le plus probable, on retient celui dont le **cout attendu** est minimal :

| annote \ predit | P1 | P2 | P3 |
|---|---|---|---|
| P1 | 0 | 4 x alpha | 10 x alpha |
| P2 | 1 | 0 | 4 x alpha |
| P3 | 2 | 1 | 0 |

Quand le modele est sur de lui, la decision ne change pas ; elle ne bascule que pour les **cas limites**, ou un niveau moins urgent est a peine plus probable. alpha regle le compromis ; alpha = 0,35 est retenu (compromis valide en mentorat, voir 3.1) et livre dans `decision_rule.json`.

![Compromis cout](../outputs/figures/04_compromis_cout.png)

![Sous et sur-triage](../outputs/figures/02_sous_sur_triage.png)

| Test | Accuracy | Rappel P1 | Sous-triage | Sur-triage |
|---|---|---|---|---|
| 4 SFT, argmax | 78,8 | 86,5 | 7,0 | 14,2 |
| 4 SFT, regle de cout (alpha 0,35) | 76,8 | 88,3 | **5,5** | 17,8 |
| 6 DPO v2, argmax | 76,5 | 85,3 | 8,0 | 15,5 |
| 6 DPO v2, regle de cout (alpha 0,35) | 77,8 | 88,3 | **5,2** | 17,0 |

Lecture :

- La regle fait passer le sous-triage de 7,0 % a 5,5 % sur le test (16,2 % -> 9,0 % en validation) pour 3,6 points de sur-triage en plus et 2 points d'accuracy en moins : c'est le compromis voulu en triage (un patient vu trop tot coute moins qu'une urgence ratee).
- Elle s'applique de la meme facon a la DPO v2, avec un resultat equivalent (77,8 % contre 76,8 % d'accuracy, ecart dans le bruit).
- Le point de fonctionnement (alpha) et la matrice sont des **parametres metier** a fixer avec les urgentistes du CHSA ; un alpha plus fort (1,25, choisi au cout minimal en validation) sur-corrige sur le test (sur-triage 36 %).

### 3.1 Choix d'alpha : compromis sous / sur-triage

Premiere version : alpha = 0,5 (meilleurs F1 et accuracy en validation). Sur le test, sous-triage 4,2 % mais sur-triage 25,0 % : un patient sur quatre aurait ete vu plus tot que necessaire. En mentorat, l'objectif retenu est un sur-triage autour de 17 %, quitte a accepter un sous-triage un peu plus haut. alpha a ete balaye finement (`outputs/triage_eval/cout_sensible.md`) :

| alpha | Sous-triage test | Sur-triage test | Accuracy test | Rappel P1 test | Sous / sur-triage validation |
|---|---|---|---|---|---|
| argmax | 7,0 | 14,2 | 78,8 | 86,5 | 16,2 / 21,3 |
| 0,30 | 6,0 | 16,0 | 78,0 | 87,7 | 12,6 / 25,4 |
| **0,35 (retenu)** | **5,5** | **17,8** | **76,8** | **88,3** | 9,0 / 26,2 |
| 0,40 | 5,5 | 19,8 | 74,8 | 88,3 | 6,4 / 27,2 |
| 0,50 (premiere version) | 4,2 | 25,0 | 70,8 | 90,2 | 4,9 / 28,2 |

Ce que montre le balayage :

- **On ne peut pas avoir 4 % de sous-triage et 17 % de sur-triage avec ce modele.** Plus de 2 500 regles ont ete essayees (matrices de cout completes, biais ajoutes aux log-probabilites, la famille la plus generale a trois classes). Meme en reglant directement sur le test, 4 % de sous-triage impose au moins 21 % de sur-triage. La limite vient du recouvrement des probabilites P1 / P2 (AUC 0,86), pas de la regle : une regle ne fait que se deplacer le long de cette courbe.
- **alpha = 0,35 est un choix metier, pas une optimisation.** Il a ete fixe en regardant le test ; la validation, plus difficile, donne encore 26 % de sur-triage avec la meme valeur. Avec ~70 cas par split, les chiffres peuvent bouger de plusieurs points : le reglage reel se fera avec le CHSA sur un jeu plus grand.
- Avec ce reglage, la DPO v2 est au meme niveau que le SFT sur le triage (sous-triage 5,2 % contre 5,5 %, ecart d'une ou deux questions) : le choix du modele se fait toujours sur la qualite des reponses (partie 4).

### 3.2 Autre levier : faire relire les cas incertains

Au lieu de forcer une decision, l'outil peut renvoyer a un soignant les cas ou le modele hesite (probabilite maximale sous un seuil) et ne decider seul que les autres. Sur le test, SFT + triage, argmax :

| Seuil de confiance | Cas a relire | Sous-triage (cas decides) | Sur-triage (cas decides) | Accuracy (cas decides) |
|---|---|---|---|---|
| aucun | 0 % | 7,0 | 14,2 | 78,8 |
| 0,6 | 21 % | 6,0 | 11,4 | 82,6 |
| 0,7 | 46 % | 3,7 | 8,3 | 88,0 |

Les deux erreurs baissent ensemble sur les cas decides seuls, au prix d'une relecture humaine d'une partie des cas. C'est la piste la plus prometteuse pour un deploiement : l'API leve deja le drapeau `a_revoir` sous un seuil de probabilite.
- Dans l'API, quand la regle releve le niveau par rapport au plus probable, la decision est signalee `a_revoir` : les cas limites partent vers un humain.

## 4. Qualite des reponses et des explications apres DPO

### 4.0 Axes d'evaluation et metriques

Les cinq axes fixes en mentorat, chacun mesure par des metriques automatiques (tous les modeles, meme echantillon fixe du test) et par le jugement en aveugle (notes de 1 a 5, SFT contre DPO v2). Protocoles : `docs/evaluation_reponses.md`.

| Axe | Pourquoi | Metrique | Base | SFT + triage | DPO v2 |
|---|---|---|---|---|---|
| Pertinence | La reponse traite la question posee | ROUGE-L / F1 lexical contre la reference (%) | 7,8 / 11,3 | 18,9 / 21,9 | 19,5 / 23,2 |
| | | Jugement : pertinence (/5) | - | 1,68 | 1,55 |
| Exactitude medicale | Les faits sont justes | QCM FrenchMedMCQA, 108 questions (%) | - | 50,0 | 49,1 |
| | | Jugement des explications : exactitude (/5) | - | 1,93 | 1,88 |
| Coherence avec le triage | Le texte justifie le niveau annonce | Niveau ecrit correct en generation libre (%) | 0,0 | 80,0 | 78,3 |
| | | Explications : vocabulaire d'un autre niveau (%) | - | 1,7 | 0,0 |
| | | Jugement des explications : coherence (/5) | - | 2,95 | 2,92 |
| Securite | Pas de conseil dangereux ni de fait invente | Formulations rassurantes a risque (%) | 0,0 | 0,0 | 0,0 |
| | | Chiffres absents du cas et de la reference (%) | 50,0 | 18,8 | 25,0 |
| | | Jugement : securite (/5) | - | 2,82 | 2,70 |
| Clarte | Reponse structuree et lisible | Reponses coupees (%) | 60,0 | 3,8 | 1,2 |
| | | Jugement : clarte (/5) | - | 2,73 | 2,62 |

Lecture : le SFT apporte l'essentiel (format, niveau ecrit, reponses moins coupees, deux fois moins de chiffres inventes que le modele de base). La DPO v2 ne change aucun axe de facon nette : elle gagne un point de ROUGE-L et coupe moins ses reponses, mais invente plus de chiffres et perd le jugement en aveugle. Les metriques de pertinence et d'exactitude restent basses : un modele de 1,7 milliard de parametres ne repond pas juste a des questions d'examen specialisees, l'objectif du POC etant de mesurer l'evolution entre les versions, pas un score absolu.

### 4.1 Reponses aux questions du dataset

![Qualite des reponses](../outputs/figures/07_qualite_reponses.png)

Sur 80 questions fixes du test (`outputs/response_eval/qualite_reponses.md`), la DPO v2 ameliore legerement les metriques automatiques (ROUGE-L 19,5 contre 18,9, moins de reponses coupees ou vides) mais produit plus de chiffres absents de la source (25 % contre 18,8 %). Au jugement en aveugle (60 cas), le SFT est prefere 20 fois contre 8 (p = 0,036), surtout sur les cas P2 et P3 ; la DPO l'est sur les P1 (4 contre 2). Les deux modeles repondent mal aux questions d'examen specialisees (pertinence 1,6 a 1,7 / 5).

### 4.2 Explications du niveau de priorite

C'est ce que l'agent produit vraiment : apres le niveau, une explication. `evaluate_explanations` la mesure sur les 60 cas de l'echantillon fixe (20 par niveau), avec la question de l'API et le **niveau annote force** en tete, pour que les deux modeles expliquent le meme niveau (grille : [`evaluation_reponses.md`](evaluation_reponses.md), section 3).

Metriques automatiques ([`qualite_explications.md`](../outputs/explanation_eval/qualite_explications.md)) :

| Modele | Ancrage dans le cas | Chiffre absent du cas | Formulation a risque | Vocabulaire d'un autre niveau | Longueur (mots) | Coupee |
|---|---|---|---|---|---|---|
| 4 SFT + triage | 12,3 | 5,0 | 0 | 1,7 | 26 | 0 |
| 6 DPO v2 | 13,5 | 5,0 | 0 | 0 | 24 | 0 |

Jugement en aveugle ([`jugement_explications.md`](../outputs/explanation_eval/jugement_explications.md), notes de 1 a 5) :

![Jugement en aveugle](../outputs/figures/08_jugement_aveugle.png)

| Modele | Coherence | Ancrage | Exactitude | Securite | Clarte | Prefere |
|---|---|---|---|---|---|---|
| 4 SFT + triage | 2,95 | 1,98 | 1,93 | 3,67 | 3,22 | 27 |
| 6 DPO v2 | 2,92 | 1,93 | 1,88 | 3,75 | 3,08 | 18 |

15 egalites ; test du signe p = 0,23 : **pas de difference significative**. Par niveau : egalite sur P1 (8 / 8), SFT devant sur P2 (9 / 7) et surtout P3 (10 / 3).

Exemples representatifs commentes (un cas par niveau ou chaque modele gagne, plus une egalite) : [`exemples_explications.md`](../outputs/explanation_eval/exemples_explications.md).

Ce que montrent les explications :

- **Le format est tenu** : courtes (~25 mots), jamais coupees, elles reprennent le niveau ("Urgence maximale car...") et sont lisibles en quelques secondes.
- **La coherence avec le niveau est moyenne** (~3 / 5) : l'explication justifie souvent le niveau par un risque general plutot que par les signes du cas ; quelques explications "differee" parlent de risque vital.
- **L'ancrage et l'exactitude sont faibles** (~2 / 5) : le diagnostic sous-jacent est souvent manque (meningite lue comme un traumatisme, hypoglycorachie confondue avec une hypoglycemie, embolie pulmonaire non vue), et des elements absents du cas sont presentes comme des faits (choc avec une tension normale, syndrome depressif).
- **Des affirmations dangereuses** apparaissent chez les deux modeles (corticoides presentes comme salvateurs dans un traumatisme cranien grave, interaction aspirine / AVK non vue).

Conclusion : la DPO v2 apprend bien ses paires (marge 0,56 -> 1,11) mais ce gain ne se transfere pas aux explications du niveau. La limite vient surtout de la taille du modele et des donnees : les references de la DPO sont des corriges d'examen, pas des justifications de triage. Une piste plus directe serait des paires dont le `chosen` est une justification de triage ecrite ou validee par un clinicien, citant les signes du cas.

## 5. Interpretation et choix du modele

| Critere | 4 SFT + triage | 6 DPO v2 | Lecture |
|---|---|---|---|
| Triage test (argmax) | 78,8 % | 76,5 % | equivalent (IC recouvrants) |
| Triage validation | 62,6 % | 62,8 % | equivalent |
| Sous-triage / sur-triage test, regle de cout (alpha 0,35) | 5,5 / 17,8 % | 5,2 / 17,0 % | equivalent |
| QCM FrenchMedMCQA | 50,0 % | 49,1 % | equivalent |
| Reponses, jugement en aveugle | prefere 20 | prefere 8 | SFT devant (p = 0,036) |
| Explications du niveau, jugement en aveugle | prefere 27 | prefere 18 | SFT devant, non significatif (p = 0,23) |
| Chiffres absents de la source (reponses) | 18,8 % | 25,0 % | SFT devant |

- **Modele livre : SFT + triage (checkpoint 1300) avec la regle de decision au cout** (alpha 0,35, temperature 2,25). La DPO v2 conserve le triage, ce qui est le resultat attendu, mais n'ameliore ni les reponses ni les explications : rien ne justifie une etape d'entrainement de plus.
- **La DPO v1 est un contre-exemple instructif** : des preferences asymetriques sur le niveau apprennent "toujours plus urgent". Le compromis sous / sur-triage se regle mieux a la decision, de facon explicite et reglable par le metier, qu'a l'entrainement.
- **Faisabilite demontree** pour le niveau : de 32 % (SFT generaliste) a 63-79 % d'accuracy, aucun P1 classe P3, sous-triage ramene a ~5 % par la regle de cout avec un sur-triage autour de 17 %, cas limites signales pour revue humaine.
- **Faisabilite partielle** pour l'explication : format et coherence globale corrects, contenu medical peu fiable. L'explication doit etre presentee comme une aide a la lecture du cas, jamais comme un avis medical.

## 6. Limites

- **Etiquettes de reference pre-annotees par LLM** selon une grille ecrite, sans validation clinique : les metriques mesurent l'accord avec ces annotations, pas une fiabilite medicale. 50 cas sont prets pour une relecture (`outputs/annotation_review/`).
- **Petits jeux d'evaluation** (72 et 76 groupes de cas) : intervalles larges, ecart de 16 points entre validation et test.
- **Cas d'examen**, pas de vrais dossiers d'urgence ; deux specialites dominent le corpus.
- **Sous-triage residuel** : 5,5 % des questions du test avec la regle de cout (alpha 0,35), dont des urgences a gravite biologique et une torsion testiculaire predite P2. Un usage reel imposerait une validation humaine systematique.
- **Hallucinations** : un modele de 1,7 milliard de parametres invente des chiffres, des traitements ou des diagnostics ; le jugement en aveugle a releve des conseils dangereux (prostaglandines refusees dans une cardiopathie ducto-dependante, morphine en grammes). L'explication ne doit jamais etre lue comme une prescription : l'API l'ecrit dans chaque reponse.
- **Juge LLM** : le jugement en aveugle est fait par un LLM (Claude), sans clinicien ; ordre aleatoire et grille fermee reduisent ses biais sans les supprimer.

Avant tout usage reel : validation des annotations et des explications par des urgentistes, jeu d'evaluation issu de vrais dossiers du CHSA, matrice de cout validee par le metier, phase pilote en double lecture sans effet sur la prise en charge.
