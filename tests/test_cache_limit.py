"""Cache-limit override parsing and lower-only behaviour, without a GPU."""

from __future__ import annotations

from typing import cast

import pytest
from medmlx_core.errors import InvalidInputError
from medmlx_core.typing import MlxRuntime

from synthseg_mlx.mlx_model import PREDICT_CACHE_LIMIT, apply_predict_cache_limit


class FakeCacheMx:
    """Records cache-limit calls without a GPU."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.calls: list[int] = []

    def set_cache_limit(self, value: int) -> int:
        previous, self.limit = self.limit, value
        self.calls.append(value)
        return previous


@pytest.mark.parametrize(
    ("setting", "caller", "inside", "restore"),
    [
        (None, 8 << 30, PREDICT_CACHE_LIMIT, 8 << 30),
        (None, 128 << 20, 128 << 20, 128 << 20),
        ("256", 8 << 30, 256 << 20, 8 << 30),
        (" 4096 ", 1 << 30, 1 << 30, 1 << 30),
        ("0", 8 << 30, 0, 8 << 30),
        ("OFF", 8 << 30, 8 << 30, None),
        ("unlimited", 1 << 30, 1 << 30, None),
    ],
)
def test_cache_limit_override_is_lower_only(
    monkeypatch: pytest.MonkeyPatch,
    setting: str | None,
    caller: int,
    inside: int,
    restore: int | None,
) -> None:
    """MEDMLX_MLX_CACHE_LIMIT_MB replaces the cap but never raises a caller limit."""
    if setting is None:
        monkeypatch.delenv("MEDMLX_MLX_CACHE_LIMIT_MB", raising=False)
    else:
        monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", setting)
    fake = FakeCacheMx(caller)
    previous = apply_predict_cache_limit(cast("MlxRuntime", fake))
    assert fake.limit == inside
    assert previous == restore


@pytest.mark.parametrize("setting", ["-1", "1.5", "abc", "١٢"])
def test_cache_limit_override_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", setting)
    fake = FakeCacheMx(1 << 30)
    with pytest.raises(InvalidInputError, match="MEDMLX_MLX_CACHE_LIMIT_MB"):
        apply_predict_cache_limit(cast("MlxRuntime", fake))
    assert fake.calls == []
