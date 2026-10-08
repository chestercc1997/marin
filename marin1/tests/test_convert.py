from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools.convert_levanter_cache import SourceInfo, completed_output, convert_component


class ReadResult:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def read(self) -> "ReadResult":
        return self

    def result(self) -> np.ndarray:
        return self.value


class FakeData:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def __getitem__(self, item: slice) -> ReadResult:
        return ReadResult(self.values[item])


def source_info(tmp_path: Path, values: np.ndarray) -> SourceInfo:
    source = tmp_path / "component-source"
    source.mkdir()
    return SourceInfo(
        name="component",
        source=source,
        data=FakeData(values),
        row_count=2,
        token_count=len(values),
        source_dtype="int64",
    )


def test_conversion_writes_audited_uint32_output(tmp_path: Path) -> None:
    values = np.array([1, 2, 128001, 7], dtype=np.int64)
    info = source_info(tmp_path, values)
    output = tmp_path / "derived/tokens.bin"
    result = convert_component(
        info,
        output,
        block_tokens=2,
        overwrite=False,
        vocab_size=128256,
    )
    assert np.array_equal(np.fromfile(output, dtype="<u4"), values)
    assert result["byte_count"] == values.size * 4
    assert result["min_token_id"] == 1
    assert result["max_token_id"] == 128001
    assert result["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    marker = json.loads(output.with_suffix(".bin.complete.json").read_text())
    assert marker == result
    assert completed_output(info, output, vocab_size=128256) == result


def test_conversion_rejects_token_outside_vocabulary(tmp_path: Path) -> None:
    info = source_info(tmp_path, np.array([0, 128256], dtype=np.int64))
    output = tmp_path / "derived/tokens.bin"
    with pytest.raises(RuntimeError, match="outside"):
        convert_component(
            info,
            output,
            block_tokens=2,
            overwrite=False,
            vocab_size=128256,
        )
    assert not output.exists()
