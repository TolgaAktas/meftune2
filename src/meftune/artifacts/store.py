"""Streaming local and S3 stores with conditional creation and compare-and-swap."""

import base64
import fcntl
import hashlib
import json
import os
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit


class ArtifactError(ValueError):
    pass


class Conflict(ArtifactError):
    """A publication condition lost a race or disagreed with immutable content."""


def relative(name: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or any(p in ("", ".", "..") for p in name.split("/"))
    ):
        raise ArtifactError(f"Invalid artifact path {name!r}")
    return name


def encoded(doc) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def measure(stream, dest=None):
    h = hashlib.sha256()
    size = 0
    while chunk := stream.read(1024 * 1024):
        h.update(chunk)
        size += len(chunk)
        if dest is not None:
            dest.write(chunk)
    return size, h.hexdigest()


@contextmanager
def temp_file(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            yield f
        finally:
            Path(f.name).unlink(missing_ok=True)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_bytes(path: Path, data: bytes):
    with temp_file(path) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        os.replace(f.name, path)
        sync_dir(path.parent)


def write_json(path: Path, value):
    write_bytes(path, encoded(value))


class LocalStore:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def location(self, key):
        return str(self.root / relative(key))

    @contextmanager
    def reader(self, key):
        with Path(self.location(key)).open("rb") as stream:
            yield stream

    def read_version(self, key):
        try:
            with self.reader(key) as stream:
                data = stream.read()
        except FileNotFoundError:
            return None, None
        return data, digest(data)

    def cas(self, key, value: bytes, previous):
        path = Path(self.location(key))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_name(path.name + ".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.read_version(key)[1] != previous:
                raise Conflict(f"Publication condition failed at {key}")
            with temp_file(path) as f:
                f.write(value)
                f.flush()
                os.fsync(f.fileno())
                os.replace(f.name, path)
                sync_dir(path.parent)

    def create_file(self, key, source, size, sha256):
        path = Path(self.location(key))
        with temp_file(path) as f, source.open("rb") as src:
            if measure(src, f) != (size, sha256):
                raise ArtifactError(f"Closed file changed: {source}")
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(f.name, path)
            except FileExistsError:
                verify_file(self, key, size, sha256)
            sync_dir(path.parent)

    def remove_file(self, key):
        path = Path(self.location(key))
        path.unlink(missing_ok=True)
        sync_dir(path.parent)

    def publish_copy(self, source, target, size, sha256):
        path = Path(self.location(target))
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(self.location(source), path)
        except FileExistsError:
            if not os.path.samefile(self.location(source), path):
                verify_file(self, target, size, sha256)
        sync_dir(path.parent)


class S3Store:
    def __init__(self, root, client=None):
        uri = urlsplit(root)
        if not uri.netloc or uri.query or uri.fragment:
            raise ArtifactError(f"Invalid S3 root {root!r}")
        self.bucket = uri.netloc
        self.prefix = uri.path.strip("/")
        if self.prefix:
            relative(self.prefix)
        if client is None:
            try:
                import boto3
            except ImportError as exc:
                raise ArtifactError("Install meftune[s3] to use an S3 artifact root") from exc
            client = boto3.client("s3")
        self.client = client

    def _object(self, key):
        return {"Bucket": self.bucket, "Key": str(PurePosixPath(self.prefix) / relative(key))}

    def location(self, key):
        return f"s3://{self.bucket}/{self._object(key)['Key']}"

    def _get(self, key):
        from botocore.exceptions import ClientError

        try:
            return self.client.get_object(**self._object(key))
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("NoSuchKey", "404", "NotFound"):
                raise FileNotFoundError(self.location(key)) from exc
            raise

    @contextmanager
    def reader(self, key):
        obj = self._get(key)
        try:
            yield obj["Body"]
        finally:
            obj["Body"].close()

    def read_version(self, key):
        try:
            obj = self._get(key)
        except FileNotFoundError:
            return None, None
        try:
            return obj["Body"].read(), obj["ETag"]
        finally:
            obj["Body"].close()

    @contextmanager
    def _conditional(self, key):
        from botocore.exceptions import ClientError

        try:
            yield
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "BadDigest":
                raise ArtifactError(f"Closed file checksum changed during upload: {key}") from exc
            if exc.response["Error"]["Code"] in (
                "PreconditionFailed",
                "412",
                "ConditionalRequestConflict",
                "409",
            ):
                raise Conflict(f"Publication condition failed at {key}") from exc
            raise

    def cas(self, key, value: bytes, previous):
        condition = {"IfNoneMatch": "*"} if previous is None else {"IfMatch": previous}
        with self._conditional(key):
            self.client.put_object(**self._object(key), Body=value, **condition)

    def create_file(self, key, source, size, sha256):
        obj = self._object(key)
        try:
            with self._conditional(key), source.open("rb") as stream:
                if os.fstat(stream.fileno()).st_size != size:
                    raise ArtifactError(f"Closed file changed: {source}")
                if size <= 64 * 1024**2:
                    self.client.put_object(
                        **obj,
                        Body=stream,
                        IfNoneMatch="*",
                        ChecksumSHA256=base64.b64encode(bytes.fromhex(sha256)).decode(),
                    )
                else:
                    self._multipart(obj, stream, size, sha256)
        except Conflict:
            verify_file(self, key, size, sha256)

    def _multipart(self, obj, stream, size, sha256):
        workers = int(os.environ.get("MEFTUNE_S3_UPLOAD_WORKERS", "8"))
        if workers < 1:
            raise ArtifactError("MEFTUNE_S3_UPLOAD_WORKERS must be positive")
        part_size = max(16 * 1024**2, (size + 9999) // 10000)
        workers = min(workers, max(1, 256 * 1024**2 // part_size))
        upload = self.client.create_multipart_upload(**obj)["UploadId"]
        args = {**obj, "UploadId": upload}
        h = hashlib.sha256()
        parts = []

        def send(number, data):
            part = self.client.upload_part(**args, PartNumber=number, Body=data)
            return {"PartNumber": number, "ETag": part["ETag"]}

        try:
            # Hash in file order. Bound in-flight buffers and submit ETags in part order
            # even when later network requests finish first.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = deque()
                for number, chunk in enumerate(iter(lambda: stream.read(part_size), b""), 1):
                    h.update(chunk)
                    pending.append(pool.submit(send, number, chunk))
                    if len(pending) == workers:
                        parts.append(pending.popleft().result())
                parts.extend(future.result() for future in pending)
            if h.hexdigest() != sha256 or stream.tell() != size:
                raise ArtifactError("Closed file changed during multipart upload")
            self.client.complete_multipart_upload(**args, MultipartUpload={"Parts": parts}, IfNoneMatch="*")
        except BaseException:
            with suppress(Exception):
                self.client.abort_multipart_upload(**args)
            raise

    def remove_file(self, key):
        self.client.delete_object(**self._object(key))

    def publish_copy(self, source, target, size, sha256):
        # Copy ranges within S3 and conditionally commit. No training data passes through the controller.
        obj = self._object(target)
        origin = self._object(source)
        try:
            verify_file(self, target, size, sha256)
        except FileNotFoundError:
            pass
        else:
            return
        try:
            if not size:
                self.cas(target, b"", None)
                return
            upload = self.client.create_multipart_upload(**obj)["UploadId"]
            args = {**obj, "UploadId": upload}
            parts = []
            chunk = max(64 * 1024**2, (size + 9999) // 10000)
            try:
                for n, start in enumerate(range(0, size, chunk), 1):
                    part = self.client.upload_part_copy(
                        **args,
                        PartNumber=n,
                        CopySource=origin,
                        CopySourceRange=f"bytes={start}-{min(start + chunk, size) - 1}",
                    )
                    parts.append({"PartNumber": n, "ETag": part["CopyPartResult"]["ETag"]})
                with self._conditional(target):
                    self.client.complete_multipart_upload(
                        **args, MultipartUpload={"Parts": parts}, IfNoneMatch="*"
                    )
            except BaseException:
                with suppress(Exception):
                    self.client.abort_multipart_upload(**args)
                raise
        except Conflict:
            verify_file(self, target, size, sha256)


def open_store(root):
    return S3Store(root) if str(root).startswith("s3://") else LocalStore(root)


def verify_file(store, key, size, sha256):
    with store.reader(key) as src:
        if measure(src) != (size, sha256):
            raise Conflict(f"Immutable file has different content: {key}")


def create_json(store, key, doc):
    data = encoded(doc)
    try:
        store.cas(key, data, None)
    except Conflict:
        if store.read_version(key)[0] != data:
            raise
    return digest(data)
