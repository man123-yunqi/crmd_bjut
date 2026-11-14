#!/usr/bin/env bash
# Team environment bootstrap for Ubuntu 22.04 inside WSL2.
#
# Run from Windows (repository root):
#   wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_ubuntu.sh
#
# Optional: pass the Linux user name (default: admin)
#   wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_ubuntu.sh zhangsan
#
# What it does:
#   - creates the Linux user (sudo), sets a temporary random password
#   - writes /etc/wsl.conf (default user + systemd)
#   - installs base packages, pip mirror, Python 3.12, uv
#   - creates ~/.venvs/aiplus with swanlab==0.10.5 and numpy==1.26.4
#   - runs a self-check and prints the next steps
#
# Idempotent: safe to run again.

set -euo pipefail

USER_NAME="${1:-admin}"
PY_VERSION="3.12"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

if [ "$(id -u)" -ne 0 ]; then
  echo "[!] Please run as root:"
  echo "    wsl -d Ubuntu-22.04 -u root -e bash $0"
  exit 1
fi

step() { printf '\n=== %s ===\n' "$1"; }

# shellcheck disable=SC1091
. /etc/os-release
echo "[i] ${PRETTY_NAME:-unknown Ubuntu}"
if [ "${VERSION_ID:-}" != "22.04" ]; then
  echo "[!] This script targets Ubuntu 22.04, found ${VERSION_ID:-unknown}. Continuing anyway."
fi
if [ "$USER_NAME" = "root" ]; then
  echo "[!] Refusing to use root as the default Linux user. Pass a normal user name."
  exit 1
fi

# --- 1. Linux user ----------------------------------------------------------
step "1/7 Linux user"
if id "$USER_NAME" >/dev/null 2>&1; then
  echo "[i] User $USER_NAME already exists."
  if ! id -nG "$USER_NAME" | grep -qw sudo; then
    usermod -aG sudo "$USER_NAME"
    echo "[i] Added $USER_NAME to the sudo group."
  fi
else
  if getent group "$USER_NAME" >/dev/null 2>&1; then
    useradd -m -s /bin/bash -g "$USER_NAME" -G sudo "$USER_NAME"
  else
    useradd -m -s /bin/bash -G sudo "$USER_NAME"
  fi
  TEMP_PASS="$(openssl rand -base64 24 | tr -dc 'A-Za-z0-9')"
  TEMP_PASS="${TEMP_PASS:0:16}"
  printf '%s:%s\n' "$USER_NAME" "$TEMP_PASS" | chpasswd
  echo "[i] Created user: $USER_NAME"
  echo "[i] TEMPORARY PASSWORD: $TEMP_PASS"
  echo "[i] Change it after the first login with: passwd"
fi

# --- 2. wsl.conf ------------------------------------------------------------
step "2/7 /etc/wsl.conf"
CONF="/etc/wsl.conf"
if [ -f "$CONF" ]; then
  cp -a "$CONF" "$CONF.bak.$(date +%s)"
  echo "[i] Backed up the previous $CONF"
fi
cat > "$CONF" <<EOF
[user]
default=$USER_NAME

[boot]
systemd=true
EOF
cat "$CONF"
echo "[i] Run 'wsl --terminate Ubuntu-22.04' from Windows to apply the new default user."

# --- 3. Base packages -------------------------------------------------------
step "3/7 Base packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl git build-essential unzip jq \
  python3-pip software-properties-common openssl
echo "[i] apt packages installed."

# --- 4. pip / uv mirror -----------------------------------------------------
step "4/7 PyPI mirror"
PIP_HOST="$(printf '%s' "$PIP_INDEX" | sed -E 's#^https?://([^/]+)/.*#\1#')"
cat > /etc/pip.conf <<EOF
[global]
index-url = $PIP_INDEX
trusted-host = $PIP_HOST
EOF
cat > /etc/profile.d/team-env.sh <<EOF
export UV_INDEX_URL="$PIP_INDEX"
export UV_DEFAULT_INDEX="$PIP_INDEX"
EOF
chmod 0644 /etc/profile.d/team-env.sh
echo "[i] PyPI mirror: $PIP_INDEX"

# --- 5. Python 3.12 ---------------------------------------------------------
step "5/7 Python $PY_VERSION"
if command -v "python$PY_VERSION" >/dev/null 2>&1; then
  echo "[i] python$PY_VERSION already installed: $(python$PY_VERSION --version)"
else
  echo "[i] Trying the deadsnakes PPA..."
  if add-apt-repository -y ppa:deadsnakes/ppa >/dev/null 2>&1; then
    apt-get update || true
    if ! apt-get install -y "python$PY_VERSION" "python$PY_VERSION-venv" "python$PY_VERSION-dev"; then
      echo "[!] deadsnakes install failed, trying uv-managed Python..."
    fi
  fi
  if ! command -v "python$PY_VERSION" >/dev/null 2>&1; then
    pip3 install -i "$PIP_INDEX" uv
    uv python install "$PY_VERSION" || true
    if ! command -v "python$PY_VERSION" >/dev/null 2>&1; then
      echo "[!] Could not install python$PY_VERSION."
      echo "[!] Check network access to launchpad.net, or install Python 3.12 manually."
      exit 1
    fi
  fi
  echo "[i] python$PY_VERSION ready: $(python$PY_VERSION --version)"
fi

# --- 6. uv and the shared virtualenv ---------------------------------------
step "6/7 uv and shared virtualenv"
if ! command -v uv >/dev/null 2>&1; then
  pip3 install -i "$PIP_INDEX" uv
fi
echo "[i] $(uv --version)"

VENV_DIR="/home/$USER_NAME/.venvs/aiplus"
sudo -u "$USER_NAME" install -d "/home/$USER_NAME/.venvs"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  sudo -u "$USER_NAME" env UV_DEFAULT_INDEX="$PIP_INDEX" UV_INDEX_URL="$PIP_INDEX" \
    uv venv --python "$PY_VERSION" "$VENV_DIR"
else
  echo "[i] Virtualenv already exists: $VENV_DIR"
fi
sudo -u "$USER_NAME" env UV_DEFAULT_INDEX="$PIP_INDEX" UV_INDEX_URL="$PIP_INDEX" \
  uv pip install --python "$VENV_DIR/bin/python" "swanlab==0.10.5" "numpy==1.26.4"

# --- 7. Self-check ----------------------------------------------------------
step "7/7 Self-check"
echo "[i] Ubuntu: ${PRETTY_NAME:-unknown}"
echo "[i] Python: $(python$PY_VERSION --version)"
echo "[i] uv: $(uv --version)"
echo "[i] git: $(git --version)"
sudo -u "$USER_NAME" "$VENV_DIR/bin/python" - <<'PY'
import numpy
import swanlab
print(f"[i] numpy: {numpy.__version__}")
print(f"[i] swanlab: {swanlab.__version__}")
PY
if [ -d /mnt/c ]; then
  echo "[i] Windows interop: /mnt/c available."
else
  echo "[!] /mnt/c not found; check WSL interop settings."
fi
if curl -fsS -o /dev/null --max-time 20 https://swanlab.cn/; then
  echo "[i] swanlab.cn is reachable from WSL."
else
  echo "[!] swanlab.cn is not reachable from WSL. Check DNS/proxy before uploading runs."
fi

cat <<EOF

=== Done ===
Next steps:
  1. From Windows:  wsl -d Ubuntu-22.04
     (a new shell opens as user $USER_NAME)
  2. Load the shared environment:
       source ~/.venvs/aiplus/bin/activate
  3. Log in to SwanLab with YOUR OWN account:
       swanlab login
  4. Reproduce your baseline and record the run as described in docs/experiment-record.md.

Notes:
  - The Python environment lives at ~/.venvs/aiplus (Linux venv).
    Do not reuse the Windows .venv directory from WSL.
  - If you changed /etc/wsl.conf, run this in Windows once:
       wsl --terminate Ubuntu-22.04
EOF
