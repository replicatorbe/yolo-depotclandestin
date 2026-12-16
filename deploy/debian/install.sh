#!/usr/bin/env bash
# Installation ou mise à jour de DepotWatch sur Debian 12/13 (en root, depuis la racine du dépôt).
#   sudo deploy/debian/install.sh                          # installation / mise à jour
#   sudo deploy/debian/install.sh --bundle paquet.tar.gz   # + reprise d'une installation existante (Mac…)
#   sudo deploy/debian/install.sh --bundle paquet.tar.gz --sha256 <empreinte affichée à l'export>
#   sudo deploy/debian/install.sh --bundle paquet.tar.gz --force   # remplace base et configuration présentes
# - code dans /opt/depotwatch, configuration dans /etc/depotwatch, données dans /var/lib/depotwatch
# - service systemd « depotwatch » (utilisateur système « depotwatch »), sauvegarde quotidienne
# - relançable : la configuration et les données ne sont jamais écrasées (sauf --force avec un paquet)
# - le service n'est PAS démarré : vérifier d'abord avec « depotwatch doctor » (voir la fin du script)
set -euo pipefail

APP_DIR=/opt/depotwatch
CONF_DIR=/etc/depotwatch
DATA_DIR=/var/lib/depotwatch
SRC_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
BUNDLE=""
FORCE=""
SHA=""
UV_VERSION=0.12.19   # version d'uv installée (script officiel de cette version, pas « latest »)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle) BUNDLE="$(realpath "$2")"; shift 2 ;;
    --force) FORCE="--force"; shift ;;
    --sha256) SHA="$2"; shift 2 ;;
    *) echo "option inconnue : $1" >&2; exit 2 ;;
  esac
done

if [[ $EUID -ne 0 ]]; then
  echo "À lancer en root (sudo)." >&2
  exit 1
fi
if [[ -n "$BUNDLE" && ! -f "$BUNDLE" ]]; then
  echo "Paquet introuvable : $BUNDLE" >&2
  exit 1
fi
if systemctl is-active --quiet depotwatch 2>/dev/null; then
  echo "==> Arrêt du service pendant la mise à jour"
  systemctl stop depotwatch
  RESTART=1
fi

echo "==> Paquets système"
apt-get update -qq
# Debian 13 (trixie) a renommé la bibliothèque GLib (passage au temps 64 bits) : on prend le nom disponible
GLIB=libglib2.0-0t64
apt-cache show "$GLIB" >/dev/null 2>&1 || GLIB=libglib2.0-0
apt-get install -y -qq python3 python3-venv curl ca-certificates "$GLIB" ffmpeg rsync tzdata \
  sqlite3 >/dev/null

if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installation de uv"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR=/usr/local/bin sh
fi

echo "==> Utilisateur système"
id depotwatch >/dev/null 2>&1 || useradd --system --home "$DATA_DIR" --shell /usr/sbin/nologin depotwatch

echo "==> Copie du code"
mkdir -p "$APP_DIR"
# --delete ne doit jamais toucher aux modèles (absents de git) ni à l'environnement Python
rsync -a --delete \
  --exclude '/.git' --exclude '/.venv' --exclude '/models' --exclude '/data' --exclude '/data-*' \
  --exclude '/datasets' --exclude '/runs' --exclude '/weights' --exclude '/bench' --exclude '/specs' \
  --exclude '/*.pt' --exclude '/*.ts' --exclude '__pycache__' \
  --exclude '/config/config.yaml' --exclude '/config/.env' "$SRC_DIR"/ "$APP_DIR"/

echo "==> Environnement Python (torch CPU, sans CUDA ; extras milestone et alpr)"
cd "$APP_DIR"
# Python du système : un Python géré par uv irait dans le dossier de root, illisible par le service
[[ -x .venv/bin/python ]] || uv venv -q --python /usr/bin/python3 .venv
uv pip install -q --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install -q --python .venv/bin/python -e ".[milestone,alpr]" --override deploy/debian/overrides.txt
# installation antérieure : la version d'OpenCV avec interface graphique n'est plus nécessaire
if uv pip show -q --python .venv/bin/python opencv-python >/dev/null 2>&1; then
  uv pip uninstall -q --python .venv/bin/python opencv-python
  uv pip install -q --python .venv/bin/python --reinstall opencv-python-headless
fi
DW="$APP_DIR/.venv/bin/depotwatch"

mkdir -p "$CONF_DIR" "$DATA_DIR" "$APP_DIR/models"
if [[ -n "$BUNDLE" ]]; then
  echo "==> Reprise du paquet $(basename "$BUNDLE")"
  "$DW" migrate-import "$BUNDLE" --data-dir "$DATA_DIR" --models-dir "$APP_DIR/models" \
    --conf-dir "$CONF_DIR" --cache-dir "$DATA_DIR/.cache" $FORCE ${SHA:+--sha256 "$SHA"}
fi

echo "==> Configuration"
if [[ ! -f "$CONF_DIR/config.yaml" ]]; then
  sed "s#^data_dir: .*#data_dir: $DATA_DIR#" config/config.example.yaml > "$CONF_DIR/config.yaml"
  echo "   -> modèle de configuration créé : éditer $CONF_DIR/config.yaml"
fi
if [[ ! -f "$CONF_DIR/.env" ]]; then
  install -m 640 -o root -g depotwatch config/.env.example "$CONF_DIR/.env"
  echo "   -> secrets à renseigner : $CONF_DIR/.env (ou copier le .env du Mac)"
fi

echo "==> Modèle de détection"
# Modèles dans un dossier appartenant à root (un .pt est chargé par pickle : il ne doit pas pouvoir être
# remplacé par le compte du service) ; la configuration les cite par leur chemin absolu.
MODEL=$(grep -E '^\s+model:' "$CONF_DIR/config.yaml" | head -1 | awk '{print $2}' | tr -d "\"'")
MODEL_NAME=$(basename "${MODEL:-yolo26n.pt}")
if [[ ! -f "$APP_DIR/models/$MODEL_NAME" ]]; then
  (cd "$APP_DIR/models" && "$APP_DIR/.venv/bin/python" - "$MODEL_NAME" <<'PY' >/dev/null
import sys
from ultralytics import YOLO
YOLO(sys.argv[1])  # téléchargé dans le dossier courant s'il n'existe pas
PY
  )
fi
if [[ "$MODEL" != /* ]]; then
  sed -i -E "0,/^(\s+)model:\s*[^ #]+/s##\1model: $APP_DIR/models/$MODEL_NAME#" "$CONF_DIR/config.yaml"
  echo "   -> detector.model : $APP_DIR/models/$MODEL_NAME"
fi
chown -R root:root "$APP_DIR/models"
chmod 755 "$APP_DIR/models"
find "$APP_DIR/models" -type f -exec chmod 644 {} +

echo "==> Droits"
mkdir -p "$DATA_DIR/backups"
chown -R depotwatch:depotwatch "$DATA_DIR"
chmod 750 "$DATA_DIR"   # base (plaques liées, preuves) : illisible pour les autres comptes locaux
chmod 700 "$DATA_DIR/backups"
# « * » ne couvre pas les fichiers cachés : .env (secrets) est traité explicitement
shopt -s dotglob nullglob
chown root:depotwatch "$CONF_DIR" "$CONF_DIR"/*
chmod 750 "$CONF_DIR"
chmod 640 "$CONF_DIR"/*
shopt -u dotglob nullglob

if grep -qE '^hd_plate:' "$CONF_DIR/config.yaml" && \
   sed -n '/^hd_plate:/,/^[a-z]/p' "$CONF_DIR/config.yaml" | grep -qE '^\s+enabled:\s*true'; then
  if [[ ! -d "$DATA_DIR/.cache/open-image-models" || ! -d "$DATA_DIR/.cache/fast-plate-ocr" ]]; then
    echo "==> Modèles de lecture de plaque (téléchargement, Internet requis)"
    sudo -u depotwatch env HOME="$DATA_DIR" "$APP_DIR/.venv/bin/python" - <<'PY' || \
      echo "   -> échec : copier ~/.cache/open-image-models et ~/.cache/fast-plate-ocr du Mac dans $DATA_DIR/.cache"
from fast_alpr import ALPR
ALPR(detector_model="yolo-v9-s-608-license-plate-end2end", ocr_model="cct-s-v2-global-model",
     detector_providers=["CPUExecutionProvider"], ocr_providers=["CPUExecutionProvider"], ocr_device="cpu")
PY
  fi
fi

echo "==> Services systemd (analyse + sauvegarde quotidienne)"
install -m 644 deploy/debian/depotwatch.service /etc/systemd/system/depotwatch.service
install -m 644 deploy/debian/depotwatch-backup.service /etc/systemd/system/depotwatch-backup.service
install -m 644 deploy/debian/depotwatch-backup.timer /etc/systemd/system/depotwatch-backup.timer
systemctl daemon-reload
systemctl enable --now depotwatch-backup.timer >/dev/null

echo "==> Diagnostic"
sudo -u depotwatch env HOME="$DATA_DIR" "$DW" -c "$CONF_DIR/config.yaml" doctor || true

echo
if [[ "${RESTART:-}" == 1 ]]; then
  systemctl start depotwatch
  echo "Mise à jour terminée, service redémarré : journalctl -u depotwatch -f"
else
  echo "Terminé. Le service n'est pas démarré. Ensuite :"
  echo "  1. corriger les lignes ÉCHEC ci-dessus (configuration : sudoedit $CONF_DIR/config.yaml $CONF_DIR/.env)"
  echo "  2. sudo -u depotwatch env HOME=$DATA_DIR $DW -c $CONF_DIR/config.yaml doctor --deep"
  echo "  3. S'ASSURER QUE L'ANCIENNE INSTALLATION (Mac) EST ARRÊTÉE (sinon alertes en double)"
  echo "  4. sudo systemctl enable --now depotwatch && journalctl -u depotwatch -f"
fi
