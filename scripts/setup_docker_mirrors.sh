#!/usr/bin/env bash
# Configure Docker registry mirrors inside the WSL Ubuntu distribution.
#
# Usage (as root):
#   wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_docker_mirrors.sh
#
# Mirrors change often; verify with scripts/check_docker_mirrors.sh first.
# The previous /etc/docker/daemon.json is backed up.

set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "[!] run as root: wsl -d Ubuntu-22.04 -u root -e bash $0"
  exit 1
fi

mkdir -p /etc/docker
if [ -f /etc/docker/daemon.json ]; then
  cp -a /etc/docker/daemon.json "/etc/docker/daemon.json.bak.$(date +%s)"
  echo "[i] backed up existing daemon.json"
fi

cat > /etc/docker/daemon.json <<'JSON'
{
  "registry-mirrors": [
    "https://docker.1ms.run",
    "https://docker.m.daocloud.io",
    "https://docker.xuanyuan.me",
    "https://dockerproxy.net",
    "https://docker.1panel.live"
  ]
}
JSON

systemctl restart docker
sleep 3

echo "[i] docker: $(docker --version)"
echo "[i] mirrors: $(docker info --format '{{json .RegistryConfig.Mirrors}}')"
echo "[i] pulling python:3.12-slim (linux/amd64)"
docker pull --platform linux/amd64 python:3.12-slim
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep python || true
