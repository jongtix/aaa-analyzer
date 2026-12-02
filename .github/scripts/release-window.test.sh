#!/usr/bin/env bash
# release-window.sh 경계값 시험 (SPEC-INFRA-CICD-004 AC-REL-010 (a)).
set -u
dir="$(cd "$(dirname "$0")" && pwd)"
fail=0
check() {
  local now="$1" want="$2" got
  got="$(RELEASE_WINDOW_NOW="$now" GITHUB_OUTPUT='' bash "$dir/release-window.sh" | sed -n 's/^release-window: proceed=\([a-z]*\).*/\1/p')"
  if [ "$got" = "$want" ]; then
    echo "ok   [$now] -> $got"
  else
    echo "FAIL [$now] want=$want got=$got"
    fail=1
  fi
}
check "6 10:44 KST" false
check "6 10:45 KST" true
check "6 13:30 KST" true
check "6 13:31 KST" false
check "6 14:14 KST" false
check "6 14:15 KST" true
check "6 17:30 KST" true
check "6 17:31 KST" false
check "6 00:00 KST" false
check "5 12:00 KST" false
check "7 12:00 KST" false
check "6 12:00 UTC" false
check "garbage" false
check "6 09:10 KST" false
exit "$fail"
