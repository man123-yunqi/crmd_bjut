#!/usr/bin/env bash
# Probe common Docker registry mirrors and print HTTP status codes.
set -u

MIRRORS=(
  docker.m.daocloud.io
  dockerproxy.net
  docker.1ms.run
  hub.rat.dev
  docker.xuanyuan.me
  docker.1panel.live
  dockerpull.org
  registry.dockermirror.com
)

for mirror in "${MIRRORS[@]}"; do
  code="$(curl -sS -o /dev/null -w '%{http_code}' -m 8 "https://$mirror/v2/" 2>/dev/null)"
  printf '%-28s %s\n' "$mirror" "${code:-ERR}"
done
