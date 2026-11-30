#!/usr/bin/env bash
# Cree l'endpoint de demonstration sur Azure, de zero (a lancer depuis la racine du depot, apres az login).
#   - groupe de ressources, Key Vault (secrets), VM GPU NC4as T4 v3 avec identite managee
#   - pare-feu : 443 et 80 (HTTPS + challenge Let's Encrypt) ouverts, SSH limite a ton IP, vLLM jamais expose
#   - arret automatique chaque soir pour proteger les credits
# Prerequis : quota "Standard NCASv3_T4 Family" >= 4 vCPU dans la region, TRIAGE_API_KEY et HF_TOKEN dans l'env.
set -euo pipefail
# Git Bash (Windows) convertit les arguments commencant par / en chemins Windows : a desactiver pour az.
export MSYS_NO_PATHCONV=1

RG="${RG:-rg-triage-p14}"
LOCATION="${LOCATION:-francecentral}"
VM="${VM:-vm-triage-t4}"
SIZE="${SIZE:-Standard_NC4as_T4_v3}"
DNS_LABEL="${DNS_LABEL:-triage-p14-$RANDOM}"
VAULT="${VAULT:-kv-triage-$RANDOM}"
SHUTDOWN_UTC="${SHUTDOWN_UTC:-2100}"   # 22 h a Paris en hiver
DOMAIN="${DNS_LABEL}.${LOCATION}.cloudapp.azure.com"
: "${TRIAGE_API_KEY:?definir TRIAGE_API_KEY}" "${HF_TOKEN:?definir HF_TOKEN (lecture du depot HF prive)}"

echo "== Groupe de ressources et Key Vault"
az group create -n "$RG" -l "$LOCATION" -o none
# Relancable : le Key Vault n'est cree que s'il n'existe pas encore.
az keyvault show -n "$VAULT" -o none 2>/dev/null \
  || az keyvault create -n "$VAULT" -g "$RG" -l "$LOCATION" --enable-rbac-authorization true -o none
# Droit d'ecrire les secrets pour l'utilisateur connecte.
ME=$(az ad signed-in-user show --query id -o tsv)
az role assignment create --assignee "$ME" --role "Key Vault Secrets Officer" \
  --scope "$(az keyvault show -n "$VAULT" --query id -o tsv)" -o none
sleep 30   # propagation du role
az keyvault secret set --vault-name "$VAULT" -n triage-api-key --value "$TRIAGE_API_KEY" -o none
az keyvault secret set --vault-name "$VAULT" -n hf-token --value "$HF_TOKEN" -o none

echo "== VM GPU $SIZE"
az vm create -g "$RG" -n "$VM" -l "$LOCATION" --size "$SIZE" \
  --image Canonical:0001-com-ubuntu-server-jammy:22_04-lts-gen2:latest \
  --os-disk-size-gb 128 --admin-username azureuser --generate-ssh-keys \
  --public-ip-address-dns-name "$DNS_LABEL" --assign-identity \
  --custom-data deploy/azure/cloud-init.yaml --nsg-rule NONE -o none

# L'identite de la VM lit les secrets (lecture seule).
VM_ID=$(az vm show -g "$RG" -n "$VM" --query identity.principalId -o tsv)
az role assignment create --assignee-object-id "$VM_ID" --assignee-principal-type ServicePrincipal \
  --role "Key Vault Secrets User" --scope "$(az keyvault show -n "$VAULT" --query id -o tsv)" -o none

echo "== Pare-feu"
NSG=$(az network nsg list -g "$RG" --query "[0].name" -o tsv)
MY_IP=$(curl -s https://api.ipify.org)
az network nsg rule create -g "$RG" --nsg-name "$NSG" -n https --priority 100 --destination-port-ranges 80 443 --access Allow --protocol Tcp -o none
az network nsg rule create -g "$RG" --nsg-name "$NSG" -n ssh-admin --priority 110 --destination-port-ranges 22 --source-address-prefixes "$MY_IP/32" --access Allow --protocol Tcp -o none

echo "== Pilote NVIDIA et arret automatique"
az vm extension set -g "$RG" --vm-name "$VM" --name NvidiaGpuDriverLinux --publisher Microsoft.HpcCompute -o none
az vm auto-shutdown -g "$RG" -n "$VM" --time "$SHUTDOWN_UTC" -o none

echo "== Fichiers de deploiement et lancement"
az vm run-command invoke -g "$RG" -n "$VM" --command-id RunShellScript --scripts "
cloud-init status --wait
mkdir -p /opt/triage/logs
curl -fsSL https://raw.githubusercontent.com/Christophe-Ringot/OC_P14_finetuning/main/deploy/azure/docker-compose.azure.yml -o /opt/triage/docker-compose.azure.yml
curl -fsSL https://raw.githubusercontent.com/Christophe-Ringot/OC_P14_finetuning/main/deploy/azure/start.sh -o /opt/triage/start.sh
curl -fsSL https://raw.githubusercontent.com/Christophe-Ringot/OC_P14_finetuning/main/deploy/azure/update_model.sh -o /opt/triage/update_model.sh
chmod +x /opt/triage/start.sh /opt/triage/update_model.sh
echo 'KEY_VAULT_NAME=$VAULT' > /etc/triage.env
echo 'DOMAIN=$DOMAIN' >> /etc/triage.env
set -a; . /etc/triage.env; set +a
/opt/triage/start.sh
" -o none

echo
echo "Endpoint : https://$DOMAIN/docs   (vLLM : quelques minutes pour telecharger et charger le modele)"
echo "Arreter la VM : az vm deallocate -g $RG -n $VM    |    Tout supprimer : az group delete -n $RG"
