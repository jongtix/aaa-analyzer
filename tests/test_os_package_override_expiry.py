"""libzstd1 타겟 업그레이드(CVE-2026-124851)가 방치되지 않게 하는 만료 게이트.

베이스 이미지(python:3.14-slim)는 digest로 고정돼 있어, 리빌드된 digest로 바꾸기 전까지 내장
패키지가 그대로다. 만료 시에는 최신 digest가 libzstd1 >= 1.5.7+dfsg-1+deb13u1을 포함하는지 확인한다.
포함하면 Dockerfile의 ``--only-upgrade libzstd1`` 줄과 이 파일을 함께 삭제하고,
아직 포함하지 않으면 ``REVIEW_BY``를 갱신한다.
"""

from datetime import date, datetime
from zoneinfo import ZoneInfo

REVIEW_BY = date(2026, 12, 31)


def test_os_package_override_is_reviewed_before_expiry() -> None:
    today = datetime.now(ZoneInfo("Asia/Seoul")).date()

    assert today < REVIEW_BY, (
        "Dockerfile의 libzstd1 타겟 업그레이드(CVE-2026-124851) 검토 기한이 지났다. "
        "최신 python:3.14-slim digest가 수정판을 포함하면 업그레이드 줄과 이 테스트를 삭제하고, "
        "아니면 REVIEW_BY를 갱신한다."
    )
