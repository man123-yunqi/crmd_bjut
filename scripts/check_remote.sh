#!/usr/bin/env bash
# Daily remote check for the team repository.
#
# Usage (WSL or Git Bash, from anywhere in the repo):
#   bash scripts/check_remote.sh            # fetch first
#   bash scripts/check_remote.sh --no-fetch # use existing refs (offline)
#
# Checks:
#   1. commits on origin/main that were not authored by the captain
#   2. each feature branch exists and is not far behind main
#   3. forbidden files accidentally tracked
#   4. local uncommitted changes
#
# Exit code: 0 = clean, 1 = needs attention.

set -euo pipefail

cd "$(dirname "$0")/.."

ALLOWED="${CAPTAIN_IDENTITIES:-yunqi|yunqi@bjut.local}"
BRANCHES="${FEATURE_BRANCHES:-feat/a-gas feat/b-bearing feat/c-engine feat/harness}"
MAX_AHEAD_WARN="${MAX_AHEAD_WARN:-20}"
bad=0

say()  { printf '%s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*"; bad=1; }
ok()   { printf '[ OK ] %s\n' "$*"; }

say "repository: $(pwd)"
say "allowed main authors: $ALLOWED"
say ""

if [ "${1:-}" != "--no-fetch" ]; then
  if git fetch origin --prune >/dev/null 2>&1; then
    ok "fetched origin"
  else
    warn "git fetch failed (network/proxy); continuing with existing refs"
  fi
else
  say "[i] --no-fetch: using existing remote refs"
fi

if ! git rev-parse --verify -q origin/main >/dev/null; then
  say "[ERROR] origin/main not found"
  exit 1
fi

say ""
say "== 1. commits on origin/main (first-parent) =="
violations=0
while IFS='|' read -r sha author email subject; do
  [ -z "$sha" ] && continue
  ident="$author <$email>"
  if printf '%s' "$ident" | grep -Eq "$ALLOWED"; then
    printf '  %s  %s  %s\n' "$sha" "$ident" "$subject"
  else
    printf '  %s  %s  %s  <-- NOT CAPTAIN\n' "$sha" "$ident" "$subject"
    violations=$((violations + 1))
  fi
done < <(git log origin/main --first-parent --format='%h|%an|%ae|%s')
if [ "$violations" -eq 0 ]; then
  ok "no non-captain commits on main"
else
  warn "$violations non-captain commit(s) on main (check direct pushes)"
fi

say ""
say "== 2. feature branches vs origin/main =="
for branch in $BRANCHES; do
  if ! git rev-parse --verify -q "origin/$branch" >/dev/null; then
    warn "$branch: missing on origin"
    continue
  fi
  counts="$(git rev-list --left-right --count "origin/main...origin/$branch")"
  behind="$(printf '%s' "$counts" | awk '{print $1}')"
  ahead="$(printf '%s' "$counts" | awk '{print $2}')"
  last="$(git log -1 --format='%h %an %ad %s' --date=short "origin/$branch")"
  printf '  %-16s behind=%-4s ahead=%-4s %s\n' "$branch" "$behind" "$ahead" "$last"
  if [ "$ahead" -gt "$MAX_AHEAD_WARN" ]; then
    warn "$branch is $ahead commits ahead of main; merge earlier"
  fi
done

say ""
say "== 3. forbidden files tracked =="
forbidden="$(git ls-files | grep -E '(^|/)(竞赛训练包|workdir|\.venv|swanlog|\.browser-profile)/|(^|/)\.env$' || true)"
if [ -n "$forbidden" ]; then
  warn "forbidden paths are tracked:"
  printf '%s\n' "$forbidden" | sed 's/^/  /'
else
  ok "no forbidden paths tracked"
fi
big="$(git ls-files -z | xargs -0 -I{} sh -c 'test -f "{}" && s=$(wc -c <"{}"); [ "$s" -gt 20971520 ] && echo "{} $s"' 2>/dev/null || true)"
if [ -n "$big" ]; then
  warn "tracked files larger than 20 MB:"
  printf '%s\n' "$big" | sed 's/^/  /'
fi

say ""
say "== 4. local working tree =="
dirty="$(git status --porcelain)"
if [ -n "$dirty" ]; then
  warn "uncommitted changes:"
  printf '%s\n' "$dirty" | sed 's/^/  /'
else
  ok "working tree clean"
fi

say ""
if [ "$bad" -eq 0 ]; then
  say "result: OK"
  exit 0
fi
say "result: NEEDS ATTENTION"
exit 1
