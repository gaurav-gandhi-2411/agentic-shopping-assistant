"""In-memory fake of the google-cloud-storage surface GcsBuildStore uses (hermetic, no network).

Faithful where it matters for the build-retention tests: ``customTime`` may only move FORWARD
(GCS rejects a decrease and rejects removing it), and each object carries its own value.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any


class BackwardCustomTime(Exception):
    """What GCS answers (HTTP 400) to a customTime that is earlier than the current one."""

    code = 400


class FakeBlob:
    def __init__(self, bucket: FakeBucket, name: str) -> None:
        self.bucket, self.name = bucket, name
        self.custom_time: datetime | None = bucket.custom_times.get(name)

    @property
    def size(self) -> int | None:
        data = self.bucket.objects.get(self.name)
        return None if data is None else len(data)

    def download_as_bytes(self) -> bytes:
        return self.bucket.objects[self.name]

    def upload_from_filename(self, path: str, if_generation_match: int | None = None) -> None:
        raise AssertionError("this fake is read/patch only")

    def patch(self) -> None:
        old = self.bucket.custom_times.get(self.name)
        if old is not None and (self.custom_time is None or self.custom_time < old):
            raise BackwardCustomTime("customTime can only be moved forward")
        self.bucket.custom_times[self.name] = self.custom_time
        self.bucket.patch_log.append((self.name, self.custom_time))


class FakeIterator(list):  # type: ignore[type-arg]
    prefixes: set[str]


class FakeBucket:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.custom_times: dict[str, datetime | None] = {}
        self.patch_log: list[tuple[str, datetime | None]] = []
        self.fail_reads = False

    def put(self, build_id: str, name: str, data: bytes = b"x") -> None:
        self.objects[f"builds/{build_id}/{name}"] = data

    def get_blob(self, name: str) -> FakeBlob | None:
        self._maybe_fail()
        return FakeBlob(self, name) if name in self.objects else None

    def _maybe_fail(self) -> None:
        if self.fail_reads:
            raise RuntimeError("403 caller does not have storage.objects.list")

    def list_blobs(self, prefix: str = "", delimiter: str | None = None) -> FakeIterator:
        self._maybe_fail()
        names = sorted(n for n in self.objects if n.startswith(prefix))
        it = FakeIterator([FakeBlob(self, n) for n in names] if delimiter is None else [])
        it.prefixes = set()
        if delimiter:
            for n in names:
                rest = n[len(prefix) :]
                if delimiter in rest:
                    it.prefixes.add(prefix + rest.split(delimiter)[0] + delimiter)
        return it


class FakeClient:
    def __init__(self) -> None:
        self.b = FakeBucket()

    def bucket(self, name: str) -> Any:
        return self.b
