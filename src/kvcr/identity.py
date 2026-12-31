# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Stored block identities and names for files and objects.

These naming conventions apply only to the file and object storage backends.

The adapter supplies a required compatibility prefix and a block key. KVCR
validates the prefix as a storage namespace and names a block by the digest of
its key, without reading the payload bytes. Both names carry the prefix, the
record version and the block size, so workers that disagree on any of them
never read each other's blocks. Files and objects share one name: the same
namespace, layout spelling and digest fan-out, joined by the path separator
for a file and by ``/`` for an object key, so one set of blocks reads the same
under a file root or under a bucket.
"""

import hashlib
from pathlib import Path

import msgspec

# Bump when the record layout changes.
KV_VERSION = 1

# Opaque framework keys are short hashes. Longer keys are refused.
MAX_BLOCK_KEY_BYTES = 256
# Supported filesystem component limit, measured in UTF-8 bytes.
MAX_PREFIX_BYTES = 255

# A block is named by the SHA-256 of its key. Hashing keeps every name the same
# length whatever the key holds, so a fan-out directory name can never collide
# with a file name, and no name needs splitting to fit a path component.
_DIGEST_BYTES = hashlib.sha256().digest_size
_NAME_MAX = 255

# Directory fan-out for file storage, as a run of digest byte widths: "2b:" is
# one directory of two digest bytes, then the rest of the digest as the file
# name. The spelling with the colons removed is the next directory, so the file
# lives under <root>/<prefix>/<version>/<block size>/2b/. One level of 65,536
# entries keeps a leaf small until millions of blocks share one prefix,
# version, block size and layout, and that many directories can be created up
# front: a second level would multiply them to 4.3 billion, which no
# filesystem here has the inodes for and which therefore can only ever be
# created a leaf at a time, on the write path. Hosts that disagree on the
# layout look under different directories and never read each other's blocks,
# so the layout segment already separates old names from new ones.
DEFAULT_DIR_LAYOUT = "2b:"


class RecordError(ValueError):
    """A stored block identity is invalid."""


def parse_dir_layout(layout: str) -> tuple[int, ...]:
    """Digest byte widths per directory level, as ``DEFAULT_DIR_LAYOUT`` spells them.

    Call this once where the layout is configured and pass the result to
    ``file_path``, rather than parsing it per block.
    """
    if type(layout) is not str or not layout.endswith(":"):
        raise ValueError("directory layout must look like '2b:2b:'")
    widths: list[int] = []
    for part in layout[:-1].split(":"):
        if (
            len(part) < 2
            or part[-1] != "b"
            or not part[:-1].isdigit()
            or part[0] == "0"
        ):
            raise ValueError(f"bad directory layout segment {part!r}")
        width = int(part[:-1])
        # Hex doubles the width, so a level must still fit one name component.
        if width > _NAME_MAX // 2:
            raise ValueError("directory layout segment is too wide for a name")
        widths.append(width)
    if not widths or sum(widths) >= _DIGEST_BYTES:
        raise ValueError("directory layout leaves no file name")
    return tuple(widths)


def dir_layout_name(dir_widths: tuple[int, ...]) -> str:
    """Path spelling of a parsed layout: ``(2, 2)`` is ``2b2b``."""
    return "".join(f"{width}b" for width in dir_widths)


DEFAULT_DIR_WIDTH = parse_dir_layout(DEFAULT_DIR_LAYOUT)


def _version(value: object) -> int:
    if type(value) is not int or value != KV_VERSION:
        raise ValueError(f"unsupported version {value!r}")
    return value


def _block_size(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise RecordError("block size must be a positive integer")
    return value


def _prefix(value: object) -> str:
    if type(value) is not str:
        raise RecordError("prefix must be a string")
    if not value:
        raise RecordError("prefix is required and must not be empty")
    if not all(ch.isalnum() or ch in "_-" for ch in value):
        raise RecordError("prefix must be letters, digits, '_', or '-'")
    if len(value.encode("utf-8")) > MAX_PREFIX_BYTES:
        raise RecordError(f"prefix must be at most {MAX_PREFIX_BYTES} UTF-8 bytes")
    return value


def _block_key(value: object) -> bytes:
    if type(value) is not bytes or not 1 <= len(value) <= MAX_BLOCK_KEY_BYTES:
        raise RecordError(f"block key must be 1..{MAX_BLOCK_KEY_BYTES} bytes")
    return value


class SharedBlockId(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    array_like=True,
    forbid_unknown_fields=True,
):
    """One stored block's identity.

    The adapter generates ``prefix`` from model revision, dtype, partition,
    and cache layout. Compatible workers reuse it across restarts; incompatible
    data requires a different prefix to prevent incorrect cache reuse. KVCR
    treats it as an opaque namespace: one required, non-empty segment of
    letters, digits, ``_``, or ``-``, at most 255 UTF-8 bytes.

    The prefix, version, block size and block key together identify the block
    in storage. Every one of them appears in the stored name.

    A single ``BlockKey`` can represent a block spread across several G2
    slots. G4 stores each slot as a separate file or object so it can
    transfer bytes directly between storage and the slot.

    Suppose a block spans two 16-byte slots, ``kv_0`` and ``kv_1``. Both
    have the same block key, size, and prefix. Those fields alone give the
    slots the same storage name. Setting ``piece_index`` and ``pool_name``
    gives ``kv_1`` its own name so a read can find the right bytes for that
    slot. Leave both fields unset for the first slot. It uses the ordinary
    block name and is published last so presence checks can look for it.
    """

    version: int
    block_key: bytes
    block_size_bytes: int
    prefix: str
    piece_index: int | None = None
    pool_name: str | None = None

    def __post_init__(self) -> None:
        _version(self.version)
        _block_key(self.block_key)
        _block_size(self.block_size_bytes)
        _prefix(self.prefix)
        if self.piece_index is None and self.pool_name is None:
            return
        if type(self.piece_index) is not int or self.piece_index < 1:
            raise RecordError("piece index must be a positive integer")
        if type(self.pool_name) is not str:
            raise RecordError("pool name must be a string")

    def _digest(self) -> bytes:
        return hashlib.sha256(self.block_key).digest()

    def digest(self) -> str:
        """Lowercase hex SHA-256 of the block key: this block's stored name."""
        return self._digest().hex()

    def _namespace(self) -> tuple[str, str, str]:
        return self.prefix, str(self.version), str(self.block_size_bytes)

    def _name_parts(self, dir_widths: tuple[int, ...]) -> tuple[str, ...]:
        """Name segments for this block, shared by files and objects.

        ``<prefix>/<version>/<block size>/<layout>/`` then one segment per
        ``dir_widths`` entry, and the rest of the digest as the last segment.
        ``<layout>`` is those widths spelled without colons, so ``2b:2b:`` is
        ``2b2b``. Hosts that disagree on the widths look under different names.
        """
        digest = self._digest()
        parts = [*self._namespace(), dir_layout_name(dir_widths)]
        offset = 0
        for width in dir_widths:
            parts.append(digest[offset : offset + width].hex())
            offset += width
        digest_tail = digest[offset:].hex()
        if self.pool_name is not None:
            # Ordinary names end in hex. The suffix reserves separate piece
            # names within the same fan-out directories.
            pool_digest = hashlib.sha256(self.pool_name.encode()).hexdigest()
            digest_tail += f".piece-{self.piece_index}-{pool_digest}"
        parts.append(digest_tail)
        return tuple(parts)

    def object_key(self, dir_widths: tuple[int, ...] = DEFAULT_DIR_WIDTH) -> str:
        """Object-store key: this block's name segments joined by ``/``.

        An object keyspace is flat, so the fan-out saves no listing cost here.
        It is kept so that a block has one name whichever backend holds it: a
        bucket can be filled from a file root, or a file root from a bucket,
        without renaming anything.
        """
        return "/".join(self._name_parts(dir_widths))

    def _piece_object_key(self, piece_index: int, pool_name: str) -> str:
        """Name a later piece using its own size and position in the block layout."""
        # Ordinary names end in hex. The suffix keeps piece names separate
        # and puts both kinds of objects in the same fan-out directories.
        pool_digest = hashlib.sha256(pool_name.encode()).hexdigest()
        return f"{self.object_key()}.piece-{piece_index}-{pool_digest}"

    def file_path(
        self,
        root: str | Path,
        dir_widths: tuple[int, ...] = DEFAULT_DIR_WIDTH,
    ) -> Path:
        """Place this block under the file backend's storage root.

        The same segments as ``object_key``, as directories under ``root``.
        """
        return Path(root).joinpath(*self._name_parts(dir_widths))
