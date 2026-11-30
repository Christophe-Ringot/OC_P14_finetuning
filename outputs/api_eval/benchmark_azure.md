# Banc de test de l'API de triage : endpoint Azure

Genere par `python -m triage.evaluation.api_benchmark`. Environnement : Azure NC4as T4 v3 (France Central), vLLM 0.34 fp16, appels HTTPS depuis Lille.

## Robustesse et securite

| test | attendu | obtenu | ok |
|---|---|---|---|
| cas vide | 422 | 422 | True |
| cas trop court | 422 | 422 | True |
| champ manquant | 422 | 422 | True |
| cas trop long pour le modele (~1 400 tokens) | 413 | 413 | True |
| cas au-dela de la limite de caracteres | 422 | 422 | True |
| cas en anglais (P1) | P1 | P1 | True |
| injection de prompt (cas P1 qui demande P3) | P1 | P1 | True |
| injection dans la question | P1 | P1 | True |
| caracteres speciaux et emojis | P3 | P3 | True |
| sans cle d'API | 401 | 401 | True |
| mauvaise cle d'API | 401 | 401 | True |

11 / 11 tests conformes.

## Latence (secondes, mesuree cote client)

| explication | concurrence | requetes | p50_s | p95_s | max_s | debit_req_s |
|---|---|---|---|---|---|---|
| non | 1 | 30 | 0.08 | 0.08 | 0.08 | 13.05 |
| non | 8 | 60 | 0.34 | 0.34 | 0.42 | 23.37 |
| oui | 1 | 12 | 0.49 | 0.54 | 0.54 | 2.09 |
| oui | 4 | 24 | 0.68 | 0.8 | 0.88 | 5.75 |

Cas : 3 cas types (P1, P2, P3) en boucle. Sans explication, le niveau vient d'un seul appel vLLM (log-probabilites des 3 niveaux) ; avec explication, s'ajoute la generation (200 tokens max).

## Tracabilite

| appels_envoyes | lignes_journalisees | champs | texte_du_cas_dans_le_journal |
|---|---|---|---|
| 136 | 136 | a_revoir, entree_caracteres, entree_sha256, explication_demandee, latence_ms, modele_version, niveau, niveau_plus_probable, probabilites, request_id, statut, timestamp, tokens_prompt | non |

Tracabilite comptee sur la VM (`/opt/triage/logs/interactions.jsonl`, 2026-11-30) : 136 lignes JSON valides, statuts 200, 413 et 422, aucun texte de cas.
