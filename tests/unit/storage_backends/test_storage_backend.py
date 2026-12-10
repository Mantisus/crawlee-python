from __future__ import annotations

import asyncio
import logging
import shutil
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from crawlee.configuration import Configuration
from crawlee.storage_backends import FileSystemStorageBackend, MemoryStorageBackend
from crawlee.storage_backends._file_system import FileSystemKeyValueStoreBackend
from crawlee.storage_backends._memory import MemoryKeyValueStoreBackend

if TYPE_CHECKING:
    from pathlib import Path


async def test_close_awaits_each_callback_once(caplog: pytest.LogCaptureFixture) -> None:
    """`close` awaits each callback registered with `on_close` once, and one that fails is logged."""
    storage_backend = MemoryStorageBackend()
    failing_callback = AsyncMock(side_effect=RuntimeError('callback failed'))
    callback = AsyncMock()
    storage_backend.on_close(failing_callback)
    storage_backend.on_close(callback)

    with caplog.at_level(logging.ERROR):
        await storage_backend.close()
        await storage_backend.close()

    failing_callback.assert_awaited_once()
    callback.assert_awaited_once()
    assert caplog.messages == ['A close callback of the storage backend failed.']


@pytest.mark.parametrize(
    'error',
    [
        pytest.param(RuntimeError('purge failed'), id='error'),
        pytest.param(asyncio.CancelledError(), id='cancelled'),
    ],
)
async def test_failed_purge_retried_on_next_open(error: BaseException, monkeypatch: pytest.MonkeyPatch) -> None:
    """A purge on open that fails or is cancelled runs again the next time the storage backend opens the storage."""
    purge = AsyncMock(side_effect=[error, None])
    monkeypatch.setattr(MemoryKeyValueStoreBackend, 'purge', purge)
    storage_backend = MemoryStorageBackend()
    configuration = Configuration(purge_on_start=True)

    with pytest.raises(type(error)):
        await storage_backend.create_kvs_backend(id='kvs-id', configuration=configuration)

    await storage_backend.create_kvs_backend(id='kvs-id', configuration=configuration)

    assert purge.await_count == 2


async def test_concurrent_opens_purge_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two concurrent opens of one storage purge it once."""

    async def yield_to_loop() -> None:
        await asyncio.sleep(0)

    purge = AsyncMock(side_effect=yield_to_loop)
    monkeypatch.setattr(MemoryKeyValueStoreBackend, 'purge', purge)
    storage_backend = MemoryStorageBackend()
    configuration = Configuration(purge_on_start=True)

    await asyncio.gather(
        storage_backend.create_kvs_backend(id='kvs-id', configuration=configuration),
        storage_backend.create_kvs_backend(id='kvs-id', configuration=configuration),
    )

    purge.assert_awaited_once()


async def test_storage_types_purged_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    """A key-value store opened after a dataset with the same ID is purged too."""
    purge = AsyncMock(return_value=None)
    monkeypatch.setattr(MemoryKeyValueStoreBackend, 'purge', purge)
    storage_backend = MemoryStorageBackend()
    configuration = Configuration(purge_on_start=True)

    await storage_backend.create_dataset_backend(id='storage-id', configuration=configuration)
    await storage_backend.create_kvs_backend(id='storage-id', configuration=configuration)

    purge.assert_awaited_once()


async def test_storage_dirs_purged_separately(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A key-value store copied to another storage directory is purged there too."""
    purge = AsyncMock(return_value=None)
    monkeypatch.setattr(FileSystemKeyValueStoreBackend, 'purge', purge)
    storage_backend = FileSystemStorageBackend()
    configuration_a = Configuration(purge_on_start=True, storage_dir=str(tmp_path / 'a'))
    configuration_b = Configuration(purge_on_start=True, storage_dir=str(tmp_path / 'b'))

    await storage_backend.create_kvs_backend(configuration=configuration_a)
    shutil.copytree(tmp_path / 'a', tmp_path / 'b')
    await storage_backend.create_kvs_backend(configuration=configuration_b)

    assert purge.await_count == 2
