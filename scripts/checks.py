"""Status of one preflight check, shared by the repository scripts.

The value is the Vietnamese label printed in check tables; code compares members,
never the label text.
"""

from __future__ import annotations

from enum import StrEnum


class CheckStatus(StrEnum):
    OK = "OK"
    MISSING = "THIẾU"
    ERROR = "LỖI"

    @property
    def blocks_run(self) -> bool:
        return self is not CheckStatus.OK
