#!/usr/bin/env bash
# Sur la VM : lit les secrets dans Key Vault (identite managee de la VM, aucun secret sur le disque
# du depot) puis (re)lance la pile. Usage : start.sh [revision_du_modele]
set -euo pipefail
cd /opt/triage

VAULT="${KEY_VAULT_NAME:?KEY_VAULT_NAME manquant}"

# Jeton d'acces Key Vault donne par le service de metadonnees Azure a l'identite de la VM.
TOKEN=$(curl -s -H Metadata:true \
  "http://169.254.169.254/metadata/identity/oauth2/token?api-version=2018-02-01&resource=https%3A%2F%2Fvault.azure.net" \
  | python3 -c "import sys, json; print(json.load(sys.stdin)['access_token'])")

secret() {
  # Les droits Key Vault d'une VM neuve mettent quelques minutes a se propager : on reessaie.
  for _ in $(seq 1 20); do
    value=$(curl -s -H "Authorization: Bearer $TOKEN" "https://${VAULT}.vault.azure.net/secrets/$1?api-version=7.4" \
      | python3 -c "import sys, json; print(json.load(sys.stdin).get('value', ''))")
    [ -n "$value" ] && { echo "$value"; return 0; }
    sleep 15
  done
  echo "secret $1 illisible dans $VAULT" >&2
  return 1
}

# .env lisible par root seulement, regenere a chaque demarrage.
umask 077
{
  echo "TRIAGE_API_KEY=$(secret triage-api-key)"
  echo "HF_TOKEN=$(secret hf-token)"
  echo "DOMAIN=${DOMAIN:?DOMAIN manquant}"
  echo "MODEL_REVISION=${1:-${MODEL_REVISION:-main}}"
} > .env

docker compose -f docker-compose.azure.yml pull

# Le conteneur de l'API tourne sans droits root : le dossier du journal doit lui appartenir.
API_UID=$(docker run --rm --entrypoint id "ghcr.io/christophe-ringot/triage-api:${API_TAG:-latest}" -u)
mkdir -p logs && chown "$API_UID" logs

docker compose -f docker-compose.azure.yml up -d
echo "Pile lancee : https://${DOMAIN}/docs (vLLM met quelques minutes a charger le modele)"
