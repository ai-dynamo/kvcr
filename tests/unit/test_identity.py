# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Block identity: shared block id."""

import hashlib
from pathlib import PurePosixPath

import msgspec
import pytest

from kvcr.identity import (
    DEFAULT_DIR_LAYOUT,
    DEFAULT_DIR_WIDTH,
    KV_VERSION,
    MAX_PREFIX_BYTES,
    RecordError,
    SharedBlockId,
    dir_layout_name,
    parse_dir_layout,
)
from kvcr.types import BlockKey

_KEY = BlockKey(b"block-hash")
_DIGEST = hashlib.sha256(_KEY).hexdigest()
_BLOCK_ID = SharedBlockId(
    version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix="tenant-a"
)


def test_storage_names(tmp_path) -> None:
    assert _BLOCK_ID.digest() == _DIGEST
    assert _BLOCK_ID.object_key() == (
        f"tenant-a/{KV_VERSION}/16/2b/{_DIGEST[:4]}/{_DIGEST[4:]}"
    )
    path = _BLOCK_ID.file_path(tmp_path)
    assert path == (
        tmp_path
        / "tenant-a"
        / str(KV_VERSION)
        / "16"
        / "2b"
        / _DIGEST[:4]
        / _DIGEST[4:]
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(b"payload")
    same_id = SharedBlockId(
        version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix="tenant-a"
    )
    assert same_id.file_path(tmp_path).read_bytes() == b"payload"
    assert {same_id: "block"}[_BLOCK_ID] == "block"


def test_optional_piece_fields_name_a_later_slot(tmp_path) -> None:
    piece = SharedBlockId(
        version=KV_VERSION,
        block_key=_KEY,
        block_size_bytes=16,
        prefix="tenant-a",
        piece_index=1,
        pool_name="kv_1",
    )
    suffix = ".piece-1-" + hashlib.sha256(b"kv_1").hexdigest()
    assert piece.object_key((1,)) == _BLOCK_ID.object_key((1,)) + suffix
    assert piece.file_path(tmp_path, (1,)) == tmp_path / piece.object_key((1,))
    assert (
        msgspec.msgpack.decode(msgspec.msgpack.encode(piece), type=SharedBlockId)
        == piece
    )


def test_block_id_decodes_with_or_without_optional_fields() -> None:
    fields = [KV_VERSION, _KEY, 16, "tenant-a"]
    assert (
        msgspec.msgpack.decode(msgspec.msgpack.encode(fields), type=SharedBlockId)
        == _BLOCK_ID
    )
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(_BLOCK_ID)) == [
        *fields,
        None,
        None,
    ]


@pytest.mark.parametrize(
    "piece_index,pool_name,error",
    [(None, "kv_1", "piece index"), (0, "kv_1", "piece index"), (1, None, "pool name")],
)
def test_piece_fields_must_be_set_together(piece_index, pool_name, error) -> None:
    with pytest.raises(RecordError, match=error):
        msgspec.structs.replace(_BLOCK_ID, piece_index=piece_index, pool_name=pool_name)


@pytest.mark.parametrize(
    "prefix,key,size",
    [
        ("tenant-b", _KEY, 16),
        ("tenant-a", b"other", 16),
        # The block size is part of the name, so a worker that disagrees on it
        # reads nothing rather than a payload of the wrong length.
        ("tenant-a", _KEY, 32),
    ],
)
def test_storage_names_separate_blocks(tmp_path, prefix, key, size) -> None:
    other = SharedBlockId(
        version=KV_VERSION, block_key=key, block_size_bytes=size, prefix=prefix
    )
    assert other.object_key() != _BLOCK_ID.object_key()
    assert other.file_path(tmp_path) != _BLOCK_ID.file_path(tmp_path)


@pytest.mark.parametrize("widths", [DEFAULT_DIR_WIDTH, (1,), (3, 1, 2)])
def test_file_and_object_names_are_the_same_name(widths) -> None:
    # One name per block: a bucket can be filled from a file root, or the
    # other way round, without renaming anything.
    key = _BLOCK_ID.object_key(widths)
    assert _BLOCK_ID.file_path("/root", widths) == PurePosixPath("/root") / key
    assert key.split("/") == [
        "tenant-a",
        str(KV_VERSION),
        "16",
        dir_layout_name(widths),
        *(
            _DIGEST[2 * start : 2 * (start + width)]
            for start, width in zip(
                [sum(widths[:index]) for index in range(len(widths))], widths
            )
        ),
        _DIGEST[2 * sum(widths) :],
    ]


@pytest.mark.parametrize("key", [b"\x00/\xff", bytes(range(256)), b"a"])
def test_binary_keys_become_fixed_length_names(tmp_path, key) -> None:
    block_id = SharedBlockId(
        version=KV_VERSION, block_key=key, block_size_bytes=16, prefix="tenant-a"
    )
    # Hashing hides every byte of the key, so no name needs escaping or
    # splitting however long or binary the key is.
    assert block_id.digest() == hashlib.sha256(key).hexdigest()
    path = block_id.file_path(tmp_path)
    parts = path.relative_to(tmp_path).parts
    assert len(parts) == 5 + len(DEFAULT_DIR_WIDTH)
    assert all(len(part.encode("utf-8")) <= 255 for part in parts)
    assert all(
        len(part.encode("utf-8")) <= 255 for part in block_id.object_key().split("/")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"payload")
    assert path.read_bytes() == b"payload"


def test_default_layout_fans_out_one_level(tmp_path) -> None:
    assert DEFAULT_DIR_LAYOUT == "2b:"
    assert DEFAULT_DIR_WIDTH == (2,)
    path = _BLOCK_ID.file_path(tmp_path)
    parts = path.relative_to(tmp_path).parts
    assert parts[-3] == "2b"
    # Two hex digits per digest byte: one 4-character directory, and the rest
    # of the 32-byte digest as the file name.
    assert [len(part) for part in parts[-2:]] == [4, 60]
    # 65,536 leaves is a whole namespace a deployment can create up front; a
    # second level of the same width would be 4.3 billion.
    assert 256 ** sum(DEFAULT_DIR_WIDTH) == 65536


@pytest.mark.parametrize(
    "layout,widths", [("2b:2b:", (2, 2)), ("1b:", (1,)), ("3b:1b:2b:", (3, 1, 2))]
)
def test_dir_layout_is_configurable(tmp_path, layout, widths) -> None:
    assert parse_dir_layout(layout) == widths
    assert dir_layout_name(widths) == layout.replace(":", "")
    path = _BLOCK_ID.file_path(tmp_path, widths)
    parts = path.relative_to(tmp_path).parts
    assert parts[3] == layout.replace(":", "")
    fanout = parts[4:]
    assert [len(part) for part in fanout[:-1]] == [width * 2 for width in widths]
    # Every digest byte lands in exactly one component, in order.
    assert "".join(fanout) == _DIGEST


@pytest.mark.parametrize(
    "bad",
    [
        "2b:2b",  # no trailing colon
        "",
        ":",
        "b:",
        "0b:",
        "2x:",
        "-1b:",
        "2B:",
        "128b:",  # a level too wide for one name component
        "32b:",  # consumes the whole digest, leaving no file name
        "16b:16b:",
        1,
    ],
)
def test_bad_dir_layout_is_refused(bad) -> None:
    with pytest.raises(ValueError, match="layout"):
        parse_dir_layout(bad)


def test_prefix_is_required() -> None:
    with pytest.raises(TypeError, match="prefix"):
        SharedBlockId(version=KV_VERSION, block_key=_KEY, block_size_bytes=16)  # type: ignore[call-arg]
    with pytest.raises(RecordError, match="prefix"):
        SharedBlockId(
            version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix=""
        )


@pytest.mark.parametrize("bad", [b"", b"x" * 257, "text", 1])
def test_bad_key_is_refused(bad) -> None:
    with pytest.raises(RecordError):
        SharedBlockId(
            version=KV_VERSION,
            block_key=bad,  # type: ignore[arg-type]
            block_size_bytes=16,
            prefix="tenant-a",
        )


@pytest.mark.parametrize("bad_size", [0, -1, True, "16"])
def test_bad_block_size_is_refused(bad_size) -> None:
    with pytest.raises(RecordError, match="block size"):
        SharedBlockId(
            version=KV_VERSION,
            block_key=_KEY,
            block_size_bytes=bad_size,  # type: ignore[arg-type]
            prefix="tenant-a",
        )


@pytest.mark.parametrize(
    "bad_prefix", [1, b"tenant", ".", "..", "/*/", "ten/ant-a", "tenant a", "a\x00b"]
)
def test_bad_prefix_is_refused(bad_prefix) -> None:
    with pytest.raises(RecordError, match="prefix"):
        SharedBlockId(  # type: ignore[arg-type]
            version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix=bad_prefix
        )


@pytest.mark.parametrize("prefix", ["a" * 255, "é" * 127 + "a", "界" * 85])
def test_prefix_byte_limit_allows_filesystem_component(tmp_path, prefix) -> None:
    assert len(prefix.encode("utf-8")) == MAX_PREFIX_BYTES
    block_id = SharedBlockId(
        version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix=prefix
    )
    path = block_id.file_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"payload")
    assert path.read_bytes() == b"payload"


@pytest.mark.parametrize("prefix", ["a" * 256, "é" * 128, "界" * 85 + "a"])
def test_overlong_prefix_is_refused(prefix) -> None:
    assert len(prefix.encode("utf-8")) == MAX_PREFIX_BYTES + 1
    with pytest.raises(RecordError, match="prefix.*255.*bytes"):
        SharedBlockId(
            version=KV_VERSION, block_key=_KEY, block_size_bytes=16, prefix=prefix
        )


@pytest.mark.parametrize("version", [0, 2, True, "1"])
def test_unsupported_version_is_refused(version) -> None:
    with pytest.raises(ValueError, match="unsupported version"):
        SharedBlockId(
            version=version, block_key=_KEY, block_size_bytes=16, prefix="tenant-a"
        )


def test_key_prefixes_can_coexist_on_disk(tmp_path) -> None:
    for key in (b"a" * 64, b"a" * 65, b"a" * 128, b"a" * 129):
        block_id = SharedBlockId(
            version=KV_VERSION, block_key=key, block_size_bytes=16, prefix="tenant-a"
        )
        path = block_id.file_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(key)
        assert path.read_bytes() == key
