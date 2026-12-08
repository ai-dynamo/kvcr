# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Open a NIXL storage client from user G4 config."""

import hashlib
import threading
import traceback
import uuid
from typing import Any

from nixl import nixl_agent, nixl_agent_config

from ..config import G4DocaMemosOptions, G4ObjectOptions, G4Options
from ..runtime.progress import _KVCRProgress


class _G4:
    def __init__(self, options: G4Options, agent_name: str) -> None:
        if type(agent_name) is not str or not agent_name:
            raise ValueError("G4 agent name must be non-empty")
        self._config = options
        self._agent_name = agent_name
        self._agent: Any | None = None

    def initialize_progress(self, progress: _KVCRProgress) -> None:
        # The storage probe blocks in NIXL. Running it here puts it on the progress
        # thread, inside the caller's startup_timeout_seconds wait.
        self._open_client()

    def _open_client(self) -> None:
        if self._agent is not None:
            return
        obj = self._config.obj
        memos = self._config.memos
        backends: list[
            tuple[G4ObjectOptions | G4DocaMemosOptions | None, dict[str, str]]
        ] = []
        if obj is not None:
            backends.append((obj, _object_params(obj)))
        if memos is not None:
            backends.append((memos, _memos_params(memos)))
        if not backends:
            backends.append((None, _file_params(self._config)))
        agent = None
        try:
            agent = nixl_agent(self._agent_name, nixl_agent_config(backends=[]))
            plugins = agent.get_plugin_list()
            for storage, params in backends:
                backend = (
                    storage.backend if storage is not None else self._config.backend
                )
                if backend not in plugins:
                    raise RuntimeError(f"NIXL {backend} plugin is not available")
                agent.create_backend(backend, params)
                self._probe_backend(agent, backend, storage)
            self._agent = agent
        except BaseException as error:
            # The caller keeps this exception, and its traceback keeps every frame
            # alive, including each frame's reference to the half-open agent.
            # register_memory can fail and probe.unlink can then raise; the
            # registration error stays chained and its frames keep the agent too.
            # The agent has no explicit close, so dropping those references is what
            # frees its native backend and Linux AIO context.
            _clear_exception_frames(error)
            agent = None
            raise

    def _probe_backend(
        self,
        agent: Any,
        backend: str,
        storage: G4ObjectOptions | G4DocaMemosOptions | None,
    ) -> None:
        if storage is not None:
            # A missing key returns None. Access and connection errors raise.
            # Query only because NIXL cannot delete an object after a write.
            key = f"{storage.prefix}/{self._agent_name}_test_{uuid.uuid4().hex}"
            if isinstance(storage, G4DocaMemosOptions):
                key = hashlib.sha256(key.encode()).digest()[:16].hex()
            result = agent.query_memory([(0, 0, 0, key)], backend, "OBJ")
            if len(result) != 1:
                raise RuntimeError(f"invalid G4 {backend} probe response")
            return

        # rw,create: is NIXL path mode for open(O_CREAT), which also opens an
        # existing file. direct adds O_DIRECT. Deregister only closes the fd, so
        # the probe file is removed. NIXL cannot create exclusively, so a NIXL
        # query first refuses a pre-existing path, which is never opened or
        # removed.
        root = self._config.root
        assert root is not None
        probe = root / f"{self._agent_name}_{threading.get_ident()}_test"
        if agent.query_memory([(0, 0, 0, str(probe))], backend, "FILE")[0] is not None:
            raise RuntimeError(
                f"G4 probe file {probe} already exists; refusing to reuse or "
                "remove it. Remove it if it is a stale probe file."
            )
        mode = "rw,create,direct" if self._config.use_direct_io else "rw,create"
        try:
            created = agent.register_memory(
                [(0, 0, 0, f"{mode}:{probe}")],
                "FILE",
                backends=[backend],
            )
            if created is None:
                raise RuntimeError("failed to create G4 probe file")
            if agent.deregister_memory(created, backends=[backend]) is False:
                raise RuntimeError("G4 probe registration did not close")
        finally:
            probe.unlink(missing_ok=True)

    def close_progress(self) -> None:
        self._agent = None


def _clear_exception_frames(error: BaseException) -> None:
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        for chained in (current.__cause__, current.__context__):
            if chained is not None:
                pending.append(chained)
        pending.extend(getattr(current, "exceptions", ()))


def _file_params(options: G4Options) -> dict[str, str]:
    params = dict(options.backend_options)
    if options.backend == "POSIX" and not any(
        name in params for name in ("use_uring", "use_aio", "use_posix_aio")
    ):
        params["use_aio"] = "true"
    return params


def _object_params(options: G4ObjectOptions) -> dict[str, str]:
    params = {
        "bucket": options.bucket,
        "endpoint_override": options.endpoint,
        "access_key": options.access_key,
        "secret_key": options.secret_key,
        "accelerated": "true" if options.accelerated else "false",
    }
    if options.region:
        params["region"] = options.region
    if options.session_token:
        params["session_token"] = options.session_token
    if params.keys() & options.backend_options.keys():
        raise ValueError("G4 object backend options repeat configured fields")
    return {**params, **options.backend_options}


def _memos_params(options: G4DocaMemosOptions) -> dict[str, str]:
    params = {"device_name": options.device_name}
    if options.num_tasks is not None:
        params["num_tasks"] = str(options.num_tasks)
    if options.nguid:
        params["nguid"] = options.nguid
    if params.keys() & options.backend_options.keys():
        raise ValueError("G4 memos backend options repeat configured fields")
    if options.backend_options.get("convert_key_to_128bit", "false").lower() == "true":
        raise ValueError("G4 memos requires convert_key_to_128bit to be false")
    return {**params, **options.backend_options}
