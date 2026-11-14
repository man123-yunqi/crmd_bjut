#!/usr/bin/env bash
# Captain only: install Docker Engine inside the WSL Ubuntu distribution.
#
# Run from Windows (repository root):
#   wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_docker_captain.sh
#
# Optional: pass the Linux user name (default: admin)
#   wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_docker_captain.sh zhangsan
#
# Optional: use a mirror for the Docker apt repository (default: official)
#   DOCKER_REPO=https://mirrors.aliyun.com/docker-ce/linux/ubuntu \
#     wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_docker_captain.sh
#
# Why not Docker Desktop:
#   - the evaluation image is Linux/amd64 without GPU, so a native engine is
#     closer to the final environment;
#   - no extra desktop application and no Docker Desktop licensing concerns.
#
# The final image must be built with:  docker build --platform linux/amd64 .
# Keep it under 2 GB and never copy model weights into the image.

set -euo pipefail

USER_NAME="${1:-admin}"
DOCKER_REPO="${DOCKER_REPO:-https://download.docker.com/linux/ubuntu}"

if [ "$(id -u)" -ne 0 ]; then
  echo "[!] Please run as root:"
  echo "    wsl -d Ubuntu-22.04 -u root -e bash $0"
  exit 1
fi

# shellcheck disable=SC1091
. /etc/os-release
CODENAME="${VERSION_CODENAME:-jammy}"
ARCH="$(dpkg --print-architecture)"

echo "[i] Ubuntu ${VERSION_ID:-unknown} ($CODENAME), arch=$ARCH"
echo "[i] Docker repository: $DOCKER_REPO"

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gnupg

install -m 0755 -d /etc/apt/keyrings
curl -fsSL "$DOCKER_REPO/gpg" -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc

cat > /etc/apt/sources.list.d/docker.list <<EOF
deb [arch=$ARCH signed-by=/etc/apt/keyrings/docker.asc] $DOCKER_REPO $CODENAME stable
EOF

apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

if systemctl list-unit-files | grep -q '^docker.service'; then
  systemctl enable --now docker
else
  echo "[!] systemd is not active. Make sure /etc/wsl.conf contains:"
  echo "    [boot]"
  echo "    systemd=true"
  echo "    then run: wsl --shutdown   (from Windows) and start Ubuntu again."
  exit 1
fi

if id "$USER_NAME" >/dev/null 2>&1; then
  usermod -aG docker "$USER_NAME"
  echo "[i] Added $USER_NAME to the docker group (reopen the shell to take effect)."
fi

echo ""
echo "[i] docker: $(docker --version)"
echo "[i] docker service: $(systemctl is-active docker)"
echo "[i] buildx: $(docker buildx version 2>/dev/null | head -1 || echo 'not available')"

cat <<'EOF'

=== Done ===
Next steps:
  1. Reopen the WSL shell so the docker group membership applies.
  2. Verify:
       docker info --format '{{.ServerVersion}}'
       docker buildx ls
  3. Pull a base image (Docker Hub may need a registry mirror in China):
       docker pull --platform linux/amd64 python:3.12-slim
     If pulls fail, add a working mirror to /etc/docker/daemon.json, e.g.
       { "registry-mirrors": ["https://docker.m.daocloud.io"] }
     then: sudo systemctl restart docker
     Third-party mirrors change often; verify what actually works.
  4. If no mirror works, export the base image on a machine that can pull it:
       docker save python:3.12-slim -o python-3.12-slim.tar
       docker load -i python-3.12-slim.tar
  5. Build the submission image for the evaluation platform:
       docker build --platform linux/amd64 -t team/aiplus:dev .
       docker save team/aiplus:dev | gzip > team-aiplus.tar.gz
     Keep the archive under 2 GB and never include model weights.
EOF
