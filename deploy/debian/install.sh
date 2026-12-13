#!/usr/bin/env bash
# Installation de DepotWatch sur Debian 12/13 (à lancer en root depuis la racine du dépôt).
#   sudo deploy/debian/install.sh
# - code dans /opt/depotwatch, configuration dans /etc/depotwatch, données dans /var/lib/depotwatch
# - service systemd « depotwatch » exécuté par l'utilisateur système « depotwatch »
set -euo pipefail

APP_DIR=/opt/depotwatch
CONF_DIR=/etc/depotwatch
DATA_DIR=/var/lib/depotwatch
SRC_DIR="$(cd "$(dirname "$0")/../.." && pwd)"

if [[ $EUID -ne 0 ]]; then
  echo "À lancer en root (sudo)." >&2
  exit 1
fi

echo "==> Paquets système"
apt-get update -qq
apt-get install -y -qq python3 python3-venv curl ca-certificates libgl1 libglib2.0-0 ffmpeg rsync >/dev/null

if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installation de uv"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
fi

echo "==> Utilisateur système"
id depotwatch >/dev/null 2>&1 || useradd --system --home "$DATA_DIR" --shell /usr/sbin/nologin depotwatch

echo "==> Copie du code"
mkdir -p "$APP_DIR"
rsync -a --delete --exclude '.git' --exclude '.venv' --exclude 'data' --exclude 'datasets' \
  --exclude 'config/config.yaml' --exclude 'config/.env' "$SRC_DIR"/ "$APP_DIR"/

echo "==> Environnement Python (torch CPU, sans CUDA)"
cd "$APP_DIR"
# Python du système : un Python géré par uv irait dans le dossier de root, illisible par le service
uv venv -q --python /usr/bin/python3 .venv
uv pip install -q --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install -q --python .venv/bin/python -e .

echo "==> Configuration et données"
mkdir -p "$CONF_DIR" "$DATA_DIR"
if [[ ! -f "$CONF_DIR/config.yaml" ]]; then
  sed "s#^data_dir: .*#data_dir: $DATA_DIR#" config/config.example.yaml > "$CONF_DIR/config.yaml"
  cp config/.env.example "$CONF_DIR/.env"
  echo "   -> éditer $CONF_DIR/config.yaml et $CONF_DIR/.env"
fi
chown -R depotwatch:depotwatch "$DATA_DIR"
chmod 750 "$DATA_DIR"   # base (plaques liées, preuves) : illisible pour les autres comptes locaux
chown root:depotwatch "$CONF_DIR" "$CONF_DIR"/*
chmod 750 "$CONF_DIR"
chmod 640 "$CONF_DIR"/*

echo "==> Modèle de détection (téléchargé dans $DATA_DIR)"
# Modèles dans un dossier appartenant à root (un .pt est chargé par pickle : il ne doit pas pouvoir être
# remplacé par le compte du service). Dans config.yaml, utiliser un chemin absolu : /opt/depotwatch/models/…
mkdir -p "$APP_DIR/models"
MODEL=$(grep -E '^\s*model:' "$CONF_DIR/config.yaml" | head -1 | awk '{print $2}')
MODEL_NAME=$(basename "${MODEL:-yolo26n.pt}")
(cd "$APP_DIR/models" && "$APP_DIR/.venv/bin/python" - "$MODEL_NAME" <<'PY' >/dev/null
import sys
from ultralytics import YOLO
YOLO(sys.argv[1])  # téléchargé dans le dossier courant s'il n'existe pas
PY
)
chmod 755 "$APP_DIR/models"; chmod 644 "$APP_DIR/models"/*.pt 2>/dev/null || true

echo "==> Service systemd"
install -m 644 deploy/debian/depotwatch.service /etc/systemd/system/depotwatch.service
systemctl daemon-reload
echo
echo "Terminé. Ensuite :"
echo "  sudo -u depotwatch $APP_DIR/.venv/bin/depotwatch -c $CONF_DIR/config.yaml check-camera cam1"
echo "  sudo systemctl enable --now depotwatch && journalctl -u depotwatch -f"
