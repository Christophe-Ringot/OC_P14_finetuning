# Deploiement de l'endpoint de demonstration sur Azure

**En ligne depuis le 2026-11-30 : https://triage-p14-2219.francecentral.cloudapp.azure.com/docs** (cle d'API dans l'en-tete `X-API-Key`). Groupe `rg-triage-p14`, VM `vm-triage-t4`, Key Vault `kv-triage-16770`, region France Central. Banc de test : `outputs/api_eval/benchmark_azure.md` (11 / 11, niveau p50 0,08 s, avec explication p50 0,49 s, journal 136 / 136).

Fichiers : `deploy/azure/` (script de creation, compose de la VM, cloud-init, scripts de lancement). CI : `.github/workflows/ci.yml`.

## Architecture

```
Client --HTTPS 443--> Caddy (certificat Let's Encrypt) --> API FastAPI (image GHCR) --> vLLM (T4, reseau interne)
                                                              |                          |
                                                    journal JSONL (logs/)      modele fusionne, depot HF prive
Key Vault (triage-api-key, hf-token) --identite managee de la VM--> start.sh --> .env (root, 600)
```

| Element | Choix | Raison |
|---|---|---|
| Calcul | VM `Standard_NC4as_T4_v3` (4 vCPU, T4 16 Go), Ubuntu 22.04 | reprend la pile Docker testee en local ; ~0,53 $/h, compatible avec le credit de 200 $ |
| Modele | `christophe-ringot/p14-triage-qwen3-1.7b-merged` (prive), revision epinglee | vLLM le telecharge au demarrage ; la revision change la version servie |
| Secrets | Azure Key Vault (RBAC), lus par l'identite managee de la VM | aucun secret dans le depot, l'image ou la ligne de commande ; rotation sans redeploiement |
| Exposition | Caddy en HTTPS sur `<label>.<region>.cloudapp.azure.com` | chiffrement de bout en bout sans gerer de certificat |
| Reseau | NSG : 80/443 ouverts, 22 limite a l'IP de l'administrateur, vLLM jamais publie | surface d'attaque minimale ; seule l'API (cle obligatoire) est joignable |
| Couts | arret automatique quotidien, `az vm deallocate` apres la demo | ne pas consommer le credit hors des demonstrations |

## Prerequis

1. `az login` sur l'abonnement.
2. Fournisseurs `Microsoft.Compute`, `Network`, `KeyVault`, `Storage` enregistres (fait le 2026-11-30).
3. **Quota GPU** : sur un abonnement neuf, `Standard NCASv3_T4 Family` vaut 0 vCPU dans toutes les regions europeennes. Demande dans le portail : Quotas > Compute > "Standard NCASv3_T4 Family vCPUs" > 4, region `francecentral` (accordee le 2026-11-30 en quelques heures).
4. Image de l'API publiee par la CI sur GHCR et rendue publique (le depot est public).

## Creer l'endpoint

```bash
export TRIAGE_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
export HF_TOKEN=<token Hugging Face en lecture seule>
bash deploy/azure/deploy.sh          # ~15 min : VM, pilote NVIDIA, Docker, telechargement du modele
```

Le script affiche l'URL `https://<label>.francecentral.cloudapp.azure.com/docs`. Puis, depuis le poste :

```bash
python -m triage.evaluation.api_benchmark --url https://<domaine> --label "Azure NC4as T4 v3, vLLM 0.34"
```

## Mettre a jour la version du modele (CI)

1. Publier la nouvelle version sur le depot HF du modele et y poser un tag (ex. `model-v2`).
2. `git tag model-v2 && git push origin model-v2` : le job `deploy-model` relance la VM sur cette revision (`update_model.sh`) puis attend que `/health` reponde.
3. Le secret GitHub `AZURE_CREDENTIALS` (principal de service, role Contributor sur `rg-triage-p14`) est requis.

Retour arriere : pousser un tag sur l'ancienne revision, ou `update_model.sh <revision>` sur la VM.

## Points rencontres au premier deploiement

- **Git Bash (Windows)** reecrit les arguments commencant par `/` (`--scope /subscriptions/...`) en chemins Windows : erreur Azure `MissingSubscription`. `deploy.sh` exporte `MSYS_NO_PATHCONV=1` et peut etre relance (Key Vault existant reutilise : `VAULT=kv-... bash deploy/azure/deploy.sh`).
- **Droits Key Vault d'une VM neuve** : quelques minutes de propagation ; `start.sh` reessaie la lecture des secrets.
- **Journal** : le conteneur de l'API tourne sans droits root ; `start.sh` donne le dossier `logs/` a son utilisateur.
- **Ne jamais lancer `start.sh` en `bash -x`** : la trace afficherait le jeton d'acces Key Vault.

## Arreter, supprimer

```bash
az vm deallocate -g rg-triage-p14 -n vm-triage-t4   # plus de facturation de calcul
az group delete -n rg-triage-p14                     # tout supprimer (VM, Key Vault, IP)
```
