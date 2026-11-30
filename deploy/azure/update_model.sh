#!/usr/bin/env bash
# Lance par la CI (az vm run-command) sur un tag model-v* : redemarre la pile sur une autre
# revision du depot HF du modele (tag ou commit), sans reconstruire la VM.
set -euo pipefail
set -a; . /etc/triage.env; set +a
/opt/triage/start.sh "${1:?revision du modele attendue}"
