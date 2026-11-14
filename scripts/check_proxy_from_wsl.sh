#!/usr/bin/env bash
# Check whether the Windows proxy is reachable from WSL and can reach Docker Hub.
set -u

gw="$(ip route | awk '/default/ {print $3; exit}')"
echo "windows gateway: $gw"
for port in 7897 7890; do
  code="$(curl -sS -o /dev/null -w '%{http_code}' -m 8 -x "http://$gw:$port" https://registry-1.docker.io/v2/ 2>/dev/null)"
  printf 'proxy %s:%s -> %s\n' "$gw" "$port" "${code:-ERR}"
done
