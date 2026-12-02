#!/usr/bin/env bash
# 정기 릴리스 허용 창 판정 (SPEC-INFRA-CICD-004 REQ-REL-005/016).
# 판정 기준은 예정 시각이 아니라 이 스크립트가 실제로 시작한 시각(KST)이다.
# 허용 창: 토요일 10:45~13:30, 14:15~17:30 (분 단위, 초는 버림, 양 끝 포함).
# 시간대 약어가 KST가 아니면(예: tzdata 없음) 릴리스를 막는 쪽으로 실패한다.
# 시험용 시각 주입: RELEASE_WINDOW_NOW="<요일 1~7> <HH:MM> <시간대>" (예: "6 10:45 KST").
set -u

now="${RELEASE_WINDOW_NOW:-}"
if [ -z "$now" ]; then
  now="$(TZ=Asia/Seoul date '+%u %H:%M %Z')"
fi

proceed=false
reason="unparsable time: '${now}'"
if [[ "$now" =~ ^([1-7])\ ([0-9]{2}):([0-9]{2})\ ([A-Za-z0-9+-]+)$ ]]; then
  dow="${BASH_REMATCH[1]}"
  minutes=$((10#${BASH_REMATCH[2]} * 60 + 10#${BASH_REMATCH[3]}))
  zone="${BASH_REMATCH[4]}"
  if [ "$zone" != "KST" ]; then
    reason="timezone abbreviation is '${zone}', not KST (dow=${dow} time=${BASH_REMATCH[2]}:${BASH_REMATCH[3]})"
  elif [ "$dow" != "6" ]; then
    reason="not Saturday (dow=${dow} time=${BASH_REMATCH[2]}:${BASH_REMATCH[3]} KST)"
  elif { [ "$minutes" -ge 645 ] && [ "$minutes" -le 810 ]; } || { [ "$minutes" -ge 855 ] && [ "$minutes" -le 1050 ]; }; then
    proceed=true
    reason="inside window (Sat ${BASH_REMATCH[2]}:${BASH_REMATCH[3]} KST)"
  else
    reason="outside window (Sat ${BASH_REMATCH[2]}:${BASH_REMATCH[3]} KST)"
  fi
fi

echo "release-window: proceed=${proceed} — ${reason}"
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  echo "proceed=${proceed}" >> "$GITHUB_OUTPUT"
fi
exit 0
