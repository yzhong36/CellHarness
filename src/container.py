"""Run Python in a fresh container for each execution.

Apptainer is a runtime, not a security boundary for untrusted code. Host bind
mounts, network access and resource limits depend on the cluster configuration.
"""

import asyncio
import contextlib
import os
import selectors
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from .configs import IMAGE_DIR
from .utils import log

_pull_lock = threading.Lock()  # one image pull at a time; runs that need the image wait for it


@dataclass
class ExecutionOptions:
    python_executable: str = "python"
    output_limit: int | None = 10_000  # last bytes kept per stream; None means unlimited
    docker_options: dict[str, Any] = field(default_factory=dict)
    apptainer_args: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.output_limit is not None and self.output_limit < 0:
            raise ValueError("output_limit must be nonnegative or None")
        if not self.python_executable:
            raise ValueError("python_executable must not be empty")
        reserved = {"image", "command", "detach"} & self.docker_options.keys()
        if reserved:
            raise ValueError(f"Docker options reserved by executor: {', '.join(sorted(reserved))}")


@dataclass
class ExecutionResult:
    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    output_truncated: bool = False
    error: str | None = None


class ContainerExecutor(Protocol):
    def execute(self, code: str, timeout: int | None = None) -> ExecutionResult: ...


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _tail(data: bytes, limit: int | None) -> bytes:
    """Keep the end of the output, where tracebacks are."""
    if limit is None:
        return data
    return data[len(data) - limit:] if limit else b""


class DockerExecutor:
    def __init__(self, image: str, options: ExecutionOptions | None = None):
        import docker

        self.client = docker.from_env()
        self.client.ping()
        self.image = image
        self.options = options or ExecutionOptions()
        # Rootless Docker maps the container's root user to the host user.
        security = self.client.info().get("SecurityOptions") or []
        self.rootless = any("rootless" in option for option in security)
        docker_image(self.client, image)

    def execute(self, code: str, timeout: int | None = None) -> ExecutionResult:
        from requests.exceptions import ConnectionError, ReadTimeout

        run_options = dict(self.options.docker_options)
        if hasattr(os, "getuid"):
            # Run as the host user: the image's own user may not write to the mounted output folder, and
            # files written there should belong to the host user. That uid has no home in the image.
            run_options.setdefault("user", "0:0" if self.rootless else f"{os.getuid()}:{os.getgid()}")
            run_options.setdefault("environment", {"HOME": "/tmp"})
        container = self.client.containers.run(
            self.image,
            command=[self.options.python_executable, "-c", code],
            detach=True,
            **run_options,
        )
        try:
            timed_out = False
            try:
                status = container.wait(timeout=timeout)
                exit_code = status["StatusCode"]
            except (ReadTimeout, ConnectionError) as exc:
                # requests may wrap ReadTimeout in ConnectionError. Other
                # connection failures are execution errors, not timeouts.
                if not isinstance(exc, ReadTimeout) and "timed out" not in str(exc).lower():
                    raise
                timed_out = True
                container.kill()
                container.wait(timeout=10)
                exit_code = None

            stdout = container.logs(stdout=True, stderr=False)
            stderr = container.logs(stdout=False, stderr=True)
            limit = self.options.output_limit
            return ExecutionResult(
                exit_code=exit_code,
                stdout=_decode(_tail(stdout, limit)),
                stderr=_decode(_tail(stderr, limit)),
                timed_out=timed_out,
                output_truncated=limit is not None and (len(stdout) > limit or len(stderr) > limit),
            )
        finally:
            container.remove(force=True)


def docker_image(client: Any, image: str) -> None:
    """Pull a Docker image unless Docker already has it. Docker keeps it in its own image store."""
    from docker.errors import ImageNotFound

    with _pull_lock:
        try:
            client.images.get(image)
        except ImageNotFound:
            log(f"Pulling container image {image} (this can take several minutes)")
            client.images.pull(image)


def apptainer_image(image: str) -> str:
    """A .sif file for an image: the image itself if it is a file, otherwise a Docker image pulled once into IMAGE_DIR."""
    if os.path.isfile(image):
        return image
    if image.endswith(".sif"):
        raise FileNotFoundError(f"Apptainer image not found: {image}")
    source = image.removeprefix("docker://")
    target = Path(IMAGE_DIR).expanduser() / f"{source.replace('/', '_').replace(':', '_')}.sif"
    with _pull_lock:
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(f"{target.name}.{os.getpid()}.part")  # a pull that fails leaves no image
            log(f"Pulling container image {source} into {target} (this can take several minutes)")
            try:
                # Without the cache, only the .sif file stays: the layers are downloaded to a temporary folder
                # ($APPTAINER_TMPDIR, by default /tmp) and removed once the file is built.
                subprocess.run(["apptainer", "pull", "--force", "--disable-cache", str(partial), f"docker://{source}"],
                               check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                partial.unlink(missing_ok=True)
                raise RuntimeError(f"apptainer pull of {source} failed: {exc.stderr.strip()[-1500:]}") from None
            os.replace(partial, target)
    return str(target)


def pull_image(runtime: str, image: str) -> str:
    """Make an image ready to run, pulling it if needed. Returns where it is kept."""
    if runtime == "apptainer":
        path = apptainer_image(image)
        return f"{path} ({os.path.getsize(path) / 1e6:,.0f} MB)"
    if runtime == "docker":
        import docker

        docker_image(docker.from_env(), image)
        return f"{image}, in Docker's image store"
    raise ValueError(f"Unknown runtime: {runtime}")


class ApptainerExecutor:
    def __init__(self, image: str, options: ExecutionOptions | None = None):
        if not shutil.which("apptainer"):
            raise RuntimeError("Apptainer is not installed")
        self.image = apptainer_image(image)
        self.options = options or ExecutionOptions()

    def execute(self, code: str, timeout: int | None = None) -> ExecutionResult:
        process = subprocess.Popen(
            ["apptainer", "exec", *self.options.apptainer_args,
             self.image, self.options.python_executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        streams = {"stdout": bytearray(), "stderr": bytearray()}
        truncated = False
        timed_out = False
        deadline = None if timeout is None else time.monotonic() + timeout
        selector = selectors.DefaultSelector()
        try:
            assert process.stdout is not None and process.stderr is not None
            selector.register(process.stdout, selectors.EVENT_READ, "stdout")
            selector.register(process.stderr, selectors.EVENT_READ, "stderr")
            while selector.get_map():
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    timed_out = True
                    break
                for key, _ in selector.select(remaining):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                        continue
                    output = streams[key.data]
                    output.extend(chunk)
                    limit = self.options.output_limit
                    if limit is not None and len(output) > limit:
                        del output[:len(output) - limit]
                        truncated = True
            if not timed_out:
                try:
                    remaining = None if deadline is None else max(0, deadline - time.monotonic())
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    timed_out = True
            if timed_out:
                # The runtime and its ordinary children share this process group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            return ExecutionResult(
                exit_code=None if timed_out else process.returncode,
                stdout=_decode(streams["stdout"]),
                stderr=_decode(streams["stderr"]),
                timed_out=timed_out,
                output_truncated=truncated,
            )
        finally:
            selector.close()
            for pipe in (process.stdout, process.stderr):
                if pipe is not None:
                    pipe.close()
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


def with_output_directory(
    runtime: str,
    output_dir: str | os.PathLike[str],
    options: ExecutionOptions | None = None,
    *,
    container_path: str = "/output",
) -> ExecutionOptions:
    """Return options that bind a host directory to a container directory.

    Container code writes to ``container_path``; its files appear in
    ``output_dir`` on the host. Existing options are not modified.
    """
    if runtime not in {"docker", "apptainer"}:
        raise ValueError(f"Unknown runtime: {runtime}")
    if not container_path.startswith("/") or ".." in PurePosixPath(container_path).parts:
        raise ValueError("container_path must be an absolute path without '..'")
    container_path = str(PurePosixPath(container_path))
    if container_path == "/":
        raise ValueError("container_path cannot be the container root")

    host_path = Path(output_dir).expanduser().resolve()
    options = options or ExecutionOptions()
    if runtime == "apptainer":
        if any(char in str(host_path) or char in container_path for char in (":", ",")):
            raise ValueError("Apptainer bind paths cannot contain ':' or ','")
        host_path.mkdir(parents=True, exist_ok=True)
        return replace(
            options,
            apptainer_args=[*options.apptainer_args, "--bind", f"{host_path}:{container_path}:rw"],
        )

    docker_options = options.docker_options.copy()
    existing_volumes = docker_options.get("volumes", {})
    if not isinstance(existing_volumes, dict):
        raise ValueError("docker_options['volumes'] must be a mapping when binding an output directory")
    volumes = existing_volumes.copy()
    if str(host_path) in volumes or any(
        isinstance(volume, dict) and volume.get("bind") == container_path
        for volume in volumes.values()
    ):
        raise ValueError("Output directory conflicts with an existing Docker volume")
    host_path.mkdir(parents=True, exist_ok=True)
    volumes[str(host_path)] = {"bind": container_path, "mode": "rw"}
    docker_options["volumes"] = volumes
    return replace(options, docker_options=docker_options)


def create_executor(
    runtime: str,
    image: str,
    options: ExecutionOptions | None = None,
    *,
    output_dir: str | os.PathLike[str] | None = None,
    container_output_dir: str = "/output",
) -> ContainerExecutor:
    """Create an executor, optionally binding a host output directory."""
    if output_dir is not None:
        options = with_output_directory(
            runtime, output_dir, options, container_path=container_output_dir
        )
    if runtime == "docker":
        return DockerExecutor(image, options)
    if runtime == "apptainer":
        return ApptainerExecutor(image, options)
    raise ValueError(f"Unknown runtime: {runtime}")


def input_mount_options(runtime: str, input_path: Path) -> ExecutionOptions:
    """Make the input file available read-only under /input."""
    input_dir = str(input_path.parent)
    if runtime == "apptainer":
        if any(char in input_dir for char in (":", ",")):
            raise ValueError("Input directory cannot contain ':' or ','.")
        return ExecutionOptions(apptainer_args=["--bind", f"{input_dir}:/input:ro"])
    if runtime == "docker":
        return ExecutionOptions(docker_options={
            "volumes": {
                str(input_path): {"bind": f"/input/{input_path.name}", "mode": "ro"}
            }
        })
    raise ValueError(f"Unsupported runtime: {runtime}")


async def run_container(
    runtime: str, input_path: Path, output_dir: Path, image: str,
    output_name: str, code: str, timeout: int | None = None,
) -> Path:
    """Execute code and return the resulting host path."""
    output_path = output_dir / output_name
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")

    executor = await asyncio.to_thread(
        create_executor, runtime, image, input_mount_options(runtime, input_path),
        output_dir=str(output_dir),
    )
    result = await asyncio.to_thread(executor.execute, code, timeout)
    if result.error or result.timed_out or result.exit_code != 0:
        # The output did not exist before this run, so whatever is there now is half-written.
        with contextlib.suppress(OSError):
            output_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Container execution failed: "
            f"error={result.error}, timed_out={result.timed_out}, "
            f"exit_code={result.exit_code}, stderr={result.stderr}"
        )
    if not output_path.is_file():
        raise RuntimeError(f"Expected output was not found: {output_path}")
    return output_path
