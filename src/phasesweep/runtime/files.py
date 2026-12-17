"""Filesystem, lock, timeout, and storage-URL runtime helpers."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import logging
import os
import secrets
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, ClassVar
from urllib.parse import parse_qsl, quote, unquote, urlsplit

from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.runtime.terminal import shell_word

log = logging.getLogger("phasesweep.runtime.files")

SUPPORTED_RUNTIME_ERROR = "phasesweep runs on Linux and macOS, and this host reports {platform!r}."
_LOCK_DIR_ENV = "PHASESWEEP_LOCK_DIR"
PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600
#: Staging-name prefix for owner-only records, whose own names can already fill a filename.
_PRIVATE_STAGE_PREFIX = ".phasesweep-"
_DIRECTORY_FSYNC_FAILED = (
    "Directory fsync failed in %s; the change is committed but its durability across a crash "
    "is uncertain."
)


def cache_dir() -> Path:
    """Return the disposable PhaseSweep cache namespace.

    :return Path: Absolute XDG cache root plus phasesweep, defaulting below Path.home().
    """
    return xdg_home("XDG_CACHE_HOME", Path.home() / ".cache") / "phasesweep"


def artifact_root_path(workdir: str, experiment: str) -> Path:
    """Resolve the workdir before appending the experiment namespace.

    :param str workdir: Configured parent directory of experiment artifacts.
    :param str experiment: Validated experiment directory name.
    :return Path: Absolute artifact root with any experiment leaf symlink unresolved.
    """
    return Path(workdir).expanduser().resolve() / experiment


def create_artifact_dir(path: Path) -> None:
    """Create the experiment directory, writing its ignore files only when this call created it.

    A directory that already exists may hold the user's own files until its binding names this
    experiment, and a ``.gitignore`` of ``*`` there would hide them from Git.

    :param Path path: Experiment directory, not its shared workdir.
    :raises OSError: The directory cannot be created, or a non-directory occupies its path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir()
    except FileExistsError:
        if path.is_dir():
            return
        raise
    write_artifact_ignores(path)


def write_artifact_ignores(path: Path) -> None:
    """Keep artifacts out of Git while allowing ripgrep to search their contents.

    :param Path path: Experiment directory known to be this experiment's, created if missing.
    :raises OSError: The directory or an ignore file cannot be created.
    """
    path.mkdir(parents=True, exist_ok=True)
    for name, rule in ((".gitignore", "*\n"), (".ignore", "!**\n")):
        try:
            with (path / name).open("x", encoding="utf-8") as handle:
                handle.write(rule)
        except FileExistsError:
            pass


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256 digest with bounded reads.

    :param Path path: File to hash.
    :return str: 64-character hexadecimal digest.
    :raises OSError: The file cannot be read.
    """
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def broken_symlink_detail(
    directory: Path,
    relative: str | Path,
    *,
    require_directory: bool = False,
    require_file: bool = False,
) -> str | None:
    """Identify a symlink that prevents access to a named path.

    :param Path directory: Directory from which to inspect the path.
    :param str | Path relative: Relative path whose components may include a link.
    :param bool require_directory: The final component must also be a directory.
    :param bool require_file: The final component, if a link, must reach a regular file.
    :return str | None: The broken link, its target and the cause, when established.
    """
    component = directory
    path = directory / relative
    for part in Path(relative).parts:
        component /= part
        try:
            target = component.readlink()
        except OSError:
            continue
        try:
            info = component.stat()
        except OSError as exc:
            link = f"symlink {component} -> {target}"
            if exc.errno == errno.ENOENT:
                return f"{link} has a missing target"
            if exc.errno == errno.ENOTDIR:
                return f"{link} has a non-directory component in its target path"
            if exc.errno == errno.ELOOP:
                return f"{link} could not be followed (too many symbolic links)"
        else:
            if (component != path or require_directory) and not stat.S_ISDIR(info.st_mode):
                return f"symlink {component} -> {target} does not point to a directory"
            if component == path and require_file and not stat.S_ISREG(info.st_mode):
                return f"symlink {component} -> {target} does not point to a regular file"
    return None


class UnsafeLockPathError(PhaseSweepError):
    """Raised when the lock directory or a lock file in it cannot be used."""

    default_action: ClassVar[OperatorAction] = OperatorAction.PROVISION_LOCK_DIR


class PlatformCapabilityError(PhaseSweepError):
    """Raised when the host lacks a capability required for safe operation."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG


def require_supported_runtime() -> None:
    """Require Linux or macOS process and filesystem primitives.

    ``fcntl`` is imported after this gate so that importing the module still works elsewhere.

    :raises PlatformCapabilityError: The host is neither Linux nor macOS.
    """
    if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
        raise PlatformCapabilityError(SUPPORTED_RUNTIME_ERROR.format(platform=sys.platform))


def xdg_home(variable: str, fallback: Path) -> Path:
    """Return an absolute XDG base, falling back for unset or relative values.

    :param str variable: XDG environment variable name.
    :param Path fallback: Default absolute base directory.
    :return Path: Selected base without creating it.
    """
    value = os.environ.get(variable)
    path = Path(value) if value else fallback
    return path if path.is_absolute() else fallback


def phasesweep_home() -> Path | None:
    """Return the ``PHASESWEEP_HOME`` override, creating a missing one owner-only.

    :return Path | None: The override, or None when unset.
    :raises ValueError: The override is not an absolute path.
    :raises OSError: The directory cannot be created.
    """
    override = os.environ.get("PHASESWEEP_HOME")
    if not override:
        return None
    path = Path(override)
    if not path.is_absolute():
        raise ValueError(f"PHASESWEEP_HOME must be an absolute path: {path}")
    ensure_private_dir(path)
    return path


#: What a relocated lock directory hides: sweep markers and GPU leases are only as wide as the
#: lock directory, so a process that relocates it, as tests and sandboxes do, sees no other.
LOCK_DIR_OVERRIDE_HIDES = (
    f"{_LOCK_DIR_ENV}: sweeps and GPU leases under another lock directory are not seen from here"
)


def lock_dir_override() -> str | None:
    """Return the lock directory ``PHASESWEEP_LOCK_DIR`` selects, as written, for launch contracts.

    :return str | None: The override, or ``None`` when the variable is unset or empty.
    """
    return os.environ.get(_LOCK_DIR_ENV) or None


def lock_dir_override_notice() -> str | None:
    """Say which lock directory an override selects and what it hides, on one line.

    :return str | None: The notice, or ``None`` when ``PHASESWEEP_LOCK_DIR`` is unset.
    """
    override = lock_dir_override()
    return None if override is None else f"lock directory {override}; {LOCK_DIR_OVERRIDE_HIDES}"


def lock_dir(*, create: bool = True) -> Path:
    """Return the same-host phasesweep lock directory.

    ``PHASESWEEP_LOCK_DIR`` selects an operator-provisioned directory that is never created or
    chmodded, resolved so every spelling of it shares one lock namespace. The default lives
    under the OS account home so every shell of one user contends whatever its HOME or XDG.

    :param bool create: Provision a missing default directory; false for read-only probes.
    :return Path: Directory used for host-local lock files.
    :raises UnsafeLockPathError: The override is relative, missing, not a directory or not
        writable, a symlink anywhere on either path is unusable, or the default cannot be created.
    :raises PlatformCapabilityError: The host is neither Linux nor macOS.
    """
    override = os.environ.get(_LOCK_DIR_ENV)
    if override:
        path = Path(override)
        if not path.is_absolute():
            raise UnsafeLockPathError(
                f"{_LOCK_DIR_ENV} must be an absolute path: {path}",
                action=OperatorAction.FIX_CONFIG,
            )
        name = f"Lock directory {path} ({_LOCK_DIR_ENV})"
    else:
        require_supported_runtime()
        import pwd

        # Shells and services for one account must contend even when HOME or XDG
        # settings differ. Only the explicit lock override may move this namespace.
        try:
            home = Path(pwd.getpwuid(os.geteuid()).pw_dir)
        except KeyError as exc:
            raise UnsafeLockPathError(
                f"No OS account home exists for uid {os.geteuid()}; provision an absolute "
                f"lock directory and set {_LOCK_DIR_ENV}.",
                action=OperatorAction.FIX_CONFIG,
            ) from exc
        if not home.is_absolute():
            raise UnsafeLockPathError(
                f"The OS account home is not absolute; provision an absolute lock directory "
                f"and set {_LOCK_DIR_ENV}.",
                action=OperatorAction.FIX_CONFIG,
            )
        path = home / ".cache" / "phasesweep" / "locks"
        name = f"Default lock directory {path}"

    dangling = broken_symlink_detail(
        Path(path.anchor), path.relative_to(path.anchor), require_directory=True
    )
    if dangling is not None:
        raise UnsafeLockPathError(f"{name} cannot be used: {dangling}.")
    if override:
        if not path.exists():
            raise UnsafeLockPathError(
                f"{name} does not exist.",
                remediation=f"Create it with `mkdir -p -m 700 {shell_word(str(path))}`.",
            )
        if not path.is_dir():
            raise UnsafeLockPathError(f"{name} is not a directory.")
        _require_writable(path, name)
        return path.resolve()

    if create:
        try:
            ensure_private_dir(path)
        except OSError as exc:
            raise UnsafeLockPathError(
                f"Cannot create or access default lock directory {path}: {exc}"
            ) from exc
    return path


def _require_writable(directory: Path, name: str) -> None:
    """Refuse a lock directory in which this user cannot create lock files.

    The step is the default one, another directory: a mode change does nothing for a directory
    this user does not own or one on a read-only mount.

    :param Path directory: Existing directory that must accept new entries.
    :param str name: How the refusal names the directory.
    :raises UnsafeLockPathError: This user cannot write or search the directory.
    """
    if not os.access(directory, os.W_OK | os.X_OK):
        raise UnsafeLockPathError(f"{name} is not writable by this user.")


def require_writable_lock_dir() -> None:
    """Refuse, creating nothing, a lock directory in which a launch could not create its lock files.

    Launch previews call this so they report what the launch would refuse, as in a sandbox that
    mounts the account home's ``.cache`` read-only. Reads never do: probing an existing lock
    needs no write access.

    :raises UnsafeLockPathError: The lock directory, or for a missing default its nearest
        existing ancestor, is not writable by this user.
    :raises PlatformCapabilityError: The host is neither Linux nor macOS.
    """
    path = lock_dir(create=False)
    if path.exists():
        _require_writable(path, f"Lock directory {path}")
        return
    ancestor = next(parent for parent in path.parents if parent.exists())
    _require_writable(ancestor, f"{ancestor}, where lock directory {path} would be created,")


def open_lock_file(path: Path) -> IO[str]:
    """Open a lock file, creating it owner-only if missing, so contenders share its inode.

    :param Path path: Lock file path.
    :return IO[str]: ``"r+"`` UTF-8 handle on the lock file.
    :raises PlatformCapabilityError: The host is neither Linux nor macOS.
    :raises UnsafeLockPathError: The OS refused to open or create the file.
    """
    require_supported_runtime()
    flags = os.O_RDWR | os.O_CLOEXEC
    try:
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, PRIVATE_FILE_MODE)
        except FileExistsError:
            # An existing lock keeps whatever mode it has, as every other entry does.
            fd = os.open(path, flags)
        else:
            try:
                # A umask can strip the creation mode, and every later contender needs read-write.
                os.fchmod(fd, PRIVATE_FILE_MODE)
            except BaseException:
                os.close(fd)
                raise
    except OSError as exc:
        raise UnsafeLockPathError(f"Cannot open lock file {path}: {exc}") from exc
    return os.fdopen(fd, "r+", encoding="utf-8")


def try_lock_file(path: Path) -> IO[str] | None:
    """Open ``path`` without truncating and take an exclusive flock, or return ``None``.

    :param Path path: Lock file path to open or create.
    :return IO[str] | None: Open lock handle when acquired, otherwise ``None``.
    """
    handle = open_lock_file(path)
    if try_flock(handle):
        return handle
    handle.close()
    return None


def try_flock(handle: IO[str], *, shared: bool = False) -> bool:
    """Take a nonblocking flock on an already-open file, exclusive unless ``shared``.

    :param IO[str] handle: File descriptor whose inode all contenders open.
    :param bool shared: Take a shared lock, which other shared holders never block, defaults
        to False.
    :return bool: Whether the lock was acquired; the caller owns the handle.
    """
    require_supported_runtime()
    import fcntl

    try:
        fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def unlock_file(handle: IO[str]) -> None:
    """Release a flock and close its file handle."""
    import fcntl

    with contextlib.suppress(OSError):
        fcntl.flock(handle, fcntl.LOCK_UN)
    with contextlib.suppress(OSError):
        handle.close()


def fsync_directory(path: Path) -> None:
    """Fsync a directory after a rename, link or unlink in it, logging a failure.

    The change is already visible when this runs, so a failure cannot be undone and is only
    reported; some filesystems refuse a directory fsync outright.

    :param Path path: Directory whose entries should be durable.
    :raises OSError: Descriptor closing fails.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        log.warning(_DIRECTORY_FSYNC_FAILED, path, exc_info=True)
    finally:
        os.close(fd)


def ensure_private_dir(path: Path) -> None:
    """Create ``path`` and any missing parents with mode ``0700``; existing ones stay as they are.

    :param Path path: Directory to create when missing; symlinks along it are followed.
    :raises OSError: A directory cannot be created, or ``path`` exists and is not a directory;
        for a symlink, such as one to a disk that is not mounted, the message names its target.
    """
    if path.is_dir():
        return
    ensure_private_dir(path.parent)
    try:
        path.mkdir(mode=PRIVATE_DIR_MODE)
    except FileExistsError as exc:
        # A concurrent first run created it; anything else in its place is an error.
        if path.is_dir():
            return
        detail = broken_symlink_detail(path.parent, path.name, require_directory=True)
        if detail is None:
            raise
        raise OSError(f"{detail}; mount or create the target, or remove the link") from exc
    # The umask can strip bits from the creation mode.
    path.chmod(PRIVATE_DIR_MODE)


def unlink_durably(path: Path) -> None:
    """Unlink one entry, then fsync its directory; a missing entry is already removed.

    :param Path path: Entry to remove.
    :raises OSError: The entry exists and cannot be removed.
    """
    try:
        path.unlink()
    except (FileNotFoundError, NotADirectoryError):
        return
    fsync_directory(path.parent)


def read_bytes_below(path: Path, *, root: Path) -> bytes:
    """Read a file only when no path component below ``root`` is a symlink.

    ``root`` itself is followed, as the writers that create it follow it: an experiment
    directory linked to another disk is the artifact tree, and only a link inside it is refused.

    :param Path path: File to read.
    :param Path root: Artifact-tree directory that must lexically contain ``path``.
    :raises OSError: ``path`` escapes ``root``, a component below it is a symlink, or reading
        fails.
    :return bytes: Exact file contents.
    """
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise OSError(f"artifact {path} is outside {root}") from exc
    if not relative.parts or any(part in {".", ".."} for part in relative.parts):
        raise OSError(f"artifact {path} is not a file below {root}")
    root_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    directory_flags = root_flags | os.O_NOFOLLOW
    directory_fd = os.open(root, root_flags)
    file_fd = -1
    try:
        for part in relative.parts[:-1]:
            next_fd = os.open(part, directory_flags, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = next_fd
        file_fd = os.open(
            relative.parts[-1],
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
        if not stat.S_ISREG(os.fstat(file_fd).st_mode):
            raise OSError(f"artifact {path} is not a regular file")
        with os.fdopen(file_fd, "rb", closefd=False) as artifact:
            return artifact.read()
    finally:
        if file_fd >= 0:
            os.close(file_fd)
        os.close(directory_fd)


def open_private_text(path: Path, mode: str = "w") -> IO[str]:
    """Open a UTF-8 text file with mode ``0600``, creating its directory owner-only.

    :param Path path: File to open.
    :param str mode: ``"w"``, ``"a"``, or exclusive-create ``"x"``.
    :return IO[str]: Open text handle.
    :raises ValueError: If ``mode`` is unsupported.
    :raises FileExistsError: ``mode`` is ``"x"`` and the file exists.
    """
    flags = {"w": os.O_TRUNC, "a": os.O_APPEND, "x": os.O_EXCL}.get(mode)
    if flags is None:
        raise ValueError(f"unsupported private text mode: {mode!r}")
    ensure_private_dir(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_CLOEXEC | flags, PRIVATE_FILE_MODE)
    try:
        # The umask can strip bits from the creation mode.
        os.fchmod(fd, PRIVATE_FILE_MODE)
        return os.fdopen(fd, "w" if mode == "x" else mode, encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


@contextlib.contextmanager
def _staged_text(
    path: Path,
    *,
    file_mode: int | None = None,
    prefix: str | None = None,
    newline: str | None = None,
) -> Iterator[tuple[IO[str], Path]]:
    """Write and fsync a staging file beside ``path``, removing it unless the body succeeds.

    :param Path path: Destination whose directory receives the staging file.
    :param int | None file_mode: Exact staging mode; ``None`` creates ``0666`` under the umask.
    :param str | None prefix: Staging-name prefix, defaulting to ``.<name>.``.
    :param str | None newline: Text stream newline handling.
    :return Iterator[tuple[IO[str], Path]]: Writable stream and its staging path.
    :raises FileExistsError: The random staging name is taken.
    """
    temporary = path.with_name(f"{prefix or f'.{path.name}.'}{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
    fd = os.open(temporary, flags, 0o666 if file_mode is None else file_mode)
    try:
        try:
            if file_mode is not None:
                os.fchmod(fd, file_mode)
            # The raw descriptor is the sole owner even if shutdown interrupts fdopen.
            with os.fdopen(fd, "w", encoding="utf-8", newline=newline, closefd=False) as handle:
                yield handle, temporary
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            os.close(fd)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def private_atomic_write_text(path: Path, text: str, *, private_dir: bool = True) -> None:
    """Stage UTF-8 text with mode ``0600`` and atomically replace ``path`` with it.

    :param Path path: Destination path to replace.
    :param str text: Complete UTF-8 text to write.
    :param bool private_dir: Create missing parent directories ``0700`` rather than under the
        umask, defaults to True.
    :raises OSError: Parent creation, staging or replacement failed.
    """
    if private_dir:
        ensure_private_dir(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    with _staged_text(path, file_mode=PRIVATE_FILE_MODE, prefix=_PRIVATE_STAGE_PREFIX) as (
        handle,
        temporary,
    ):
        handle.write(text)
    try:
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    fsync_directory(path.parent)


@contextlib.contextmanager
def atomic_text_writer(path: Path, *, newline: str | None = None) -> Iterator[IO[str]]:
    """Write text through a same-directory stage and atomically replace ``path``.

    New files use ``0666`` masked by umask; replacements preserve the destination's mode.

    :param Path path: Destination path that should be replaced atomically.
    :param str | None newline: Newline handling passed to the text-mode wrapper.
    :return Iterator[IO[str]]: Writable text handle yielded for the caller to populate.
    :raises OSError: If the temporary file cannot be created, written, or renamed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        target_info = path.lstat()
    except FileNotFoundError:
        target_mode = None
    else:
        target_mode = (
            stat.S_IMODE(target_info.st_mode) if stat.S_ISREG(target_info.st_mode) else None
        )
    tmp_path: Path | None = None
    replaced = False
    try:
        with _staged_text(path, file_mode=target_mode, newline=newline) as (handle, tmp_path):
            yield handle
        os.replace(tmp_path, path)
        replaced = True
        fsync_directory(path.parent)
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace ``path`` with UTF-8 text.

    :param Path path: Destination path to replace.
    :param str text: Text to write using UTF-8 encoding.
    :raises OSError: Parent creation, staging, replacement, or durability fails.
    """
    with atomic_text_writer(path) as handle:
        handle.write(text)


#: What ``link`` fails with on a filesystem that has no hard links.
_NO_HARD_LINKS_ERRNOS = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP})


def _publish_new_text(
    path: Path,
    text: str,
    *,
    private: bool,
    validate: Callable[[Path], object] | None = None,
) -> bool:
    """Stage complete text and publish it at ``path`` by hard link only if ``path`` is absent.

    A crash leaves either no ``path`` or the complete one, beside at most a stray stage. A
    filesystem without hard links, as exFAT and FAT on a portable drive are, publishes by
    rename once ``path`` is seen absent: as complete after a crash, but two publishers in the
    same instant are no longer told apart, which the experiment lock already rules out for
    the records of an artifact tree.

    :param Path path: Destination that must not already exist.
    :param str text: Complete UTF-8 text to publish.
    :param bool private: Stage with mode ``0600`` rather than under the umask.
    :param Callable[[Path], object] | None validate: Run on the staged file; may raise to refuse.
    :return bool: True when published, False if ``path`` already exists.
    :raises OSError: Staging, ``validate`` or publication fails.
    """
    with _staged_text(
        path,
        file_mode=PRIVATE_FILE_MODE if private else None,
        prefix=_PRIVATE_STAGE_PREFIX if private else None,
    ) as (handle, staged):
        handle.write(text)
    try:
        if validate is not None:
            validate(staged)
        try:
            os.link(staged, path)
        except FileExistsError:
            return False
        except OSError as exc:
            if exc.errno not in _NO_HARD_LINKS_ERRNOS:
                raise
            if entry_exists(path):
                return False
            os.replace(staged, path)
    finally:
        with contextlib.suppress(OSError):
            staged.unlink()
    fsync_directory(path.parent)
    return True


def atomic_create_text(
    path: Path,
    text: str,
    *,
    validate: Callable[[Path], object] | None = None,
) -> bool:
    """Stage, optionally validate, and exclusively publish UTF-8 text under the umask.

    :param Path path: Destination that must not already exist.
    :param str text: Complete UTF-8 text to publish.
    :param Callable[[Path], object] | None validate: Run on the staged file; may raise to refuse.
    :return bool: True when published, False if another writer already holds ``path``.
    :raises OSError: Staging, ``validate`` or publication fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    return _publish_new_text(path, text, private=False, validate=validate)


def private_atomic_create_text(path: Path, text: str) -> None:
    """Exclusively publish complete UTF-8 text with mode ``0600``, creating its directory ``0700``.

    :param Path path: Destination that must not already exist.
    :param str text: Complete UTF-8 contents to publish.
    :raises FileExistsError: The destination already exists.
    :raises OSError: Staging or publication fails.
    """
    ensure_private_dir(path.parent)
    if not _publish_new_text(path, text, private=True):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(path))


def entry_exists(path: Path) -> bool:
    """Return whether any entry, a dangling link included, is present at ``path``.

    :param Path path: Entry to inspect without following it.
    :raises OSError: The entry cannot be inspected for another reason, such as permissions.
    :return bool: Whether ``path`` names a filesystem entry.
    """
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def local_storage_url(path: Path) -> str:
    """Encode an absolute journal filename as a local URI URL.

    :param Path path: Journal filename.
    :return str: Absolute ``journal:///`` URL preserving reserved characters in the filename.
    """
    return f"journal:///file:{quote(str(path.resolve()), safe='/')}?uri=true"


def file_url_path(storage: str) -> str:
    """Return the filesystem path component of a phasesweep file-style URL.

    Three slashes mark a relative path and four an absolute one, so slashes are not stripped.

    :param str storage: A journal storage URL.
    :return str: The bare filesystem path, without the scheme or URL-grammar slashes.
    """
    scheme, rest = storage.split(":", 1)

    if rest.startswith("////"):
        # POSIX absolute file path. The fourth slash IS the root ``/``.
        path = "/" + rest[4:]
    elif rest.startswith("///"):
        # Relative file path.
        path = rest[3:]
    elif rest.startswith("//"):
        path = rest[2:]
    else:
        path = rest

    path = path.split("?", 1)[0]
    path = path.split("#", 1)[0]
    query = storage.split("?", 1)[1].split("#", 1)[0] if "?" in storage else ""
    options = {
        key.lower(): value.lower() for key, value in parse_qsl(query, keep_blank_values=True)
    }
    # Auto journal storage uses an escaped file: URI convention. Ordinary
    # explicit journal paths keep their literal spelling.
    if (
        scheme.lower() == "journal"
        and path.startswith("file:")
        and options.get("uri") in {"1", "true", "yes", "on"}
    ):
        return unquote(urlsplit(path).path)
    return path


def journal_file_path(storage: str) -> Path:
    """Resolve a file-backed journal URL to its canonical path.

    Symlinks are resolved so storage and repair locks address the same journal.

    :param str storage: Journal storage URL, including escaped ``file:`` forms.
    :raises ValueError: ``storage`` does not name a journal file.
    :return Path: The journal file, with ``~`` expanded and symlinks resolved.
    """
    backend = storage.split(":", 1)[0].lower()
    if backend != "journal":
        raise ValueError(f"Unsupported local storage backend: {backend!r}.")
    return Path(file_url_path(storage)).expanduser().resolve()


def storage_locator(storage: str | None) -> str | None:
    """Spell a storage URL as the one absolute journal URL every spelling of it shares.

    :param str | None storage: Configured Optuna storage URL.
    :return str | None: The locator, or ``None`` for in-memory storage.
    :raises ValueError: ``storage`` does not name a journal file.
    """
    if storage is None:
        return None
    return local_storage_url(journal_file_path(storage))
