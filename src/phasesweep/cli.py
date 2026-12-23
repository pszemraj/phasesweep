"""phasesweep CLI."""

from __future__ import annotations

import contextlib
import errno
import io
import logging
import math
import os
import sys
import time
import traceback
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, TextIO

import click
import optuna
import yaml

from phasesweep.config.io import ConfigError, describe_validation_error, load_experiment
from phasesweep.config.models import Experiment
from phasesweep.config.reference import (
    ReferenceEntry,
    first_sentence,
    lookup,
    lookup_or_suggest,
    packaged_reference,
    pin_documentation_links,
    plain_path,
    reference_notes,
    top_level_entries,
)
from phasesweep.config.run_overrides import (
    SET_SYNTAX,
    CreatedKey,
    SetPathError,
    apply_set,
    created_key_notes,
)
from phasesweep.engine.adoption_plan import PendingRereadNotice
from phasesweep.engine.code_state import (
    CodeState,
    code_states_note,
    patch_path,
    study_code_states,
)
from phasesweep.engine.errors import ArtifactRootConflictError
from phasesweep.engine.evidence import pruned_trials_note
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.locking import (
    BUSY_PROBE_ERRORS,
    copy_refusal,
    experiment_is_busy,
    preview_busy,
)
from phasesweep.engine.paths import (
    _experiment_dir,
    _run_log_path,
)
from phasesweep.engine.preview import check_gpus, place_held_warnings, validate_trial_targets
from phasesweep.engine.publication import (
    raise_for_unusable_publication,
)
from phasesweep.engine.read import (
    inspect_status,
    read_trial_tables,
    read_winners,
    require_study,
)
from phasesweep.engine.run import TerminalReport, log_plan_warnings, run_experiment
from phasesweep.engine.status_refusals import (
    PendingParentNotice,
    PhaseRefusal,
    unpublished_winner_step,
)
from phasesweep.engine.study_policy import _require_launch_target
from phasesweep.errors import (
    STORAGE_NULL_KEEPS_NOTHING,
    OperatorAction,
    PhaseSweepError,
    phase_names,
    with_fix,
)
from phasesweep.mcp.errors import CatalogError
from phasesweep.mcp.recovery import confirm_command, recover_run
from phasesweep.mcp.registry import (
    CatalogCheckReport,
    Registry,
    check_catalog,
    require_supported_mcp_host,
)
from phasesweep.mcp.scaffold import scaffold_catalog_text
from phasesweep.mcp.tool_names import TOOL_NAMES
from phasesweep.next_steps import (
    closing_block,
    config_command,
    echo_sync_step,
    output_stamps,
    refusal_lines,
    stopped_text,
    sync_stopped_text,
    unsaved_tracking_comment,
)
from phasesweep.plan_report import PhaseOutlook, PlanReport
from phasesweep.reporting import progress_values, report_objective
from phasesweep.run_report import (
    INTERRUPTED_LABEL,
    banner,
    interrupted_clause,
    log_path_lines,
    phase_column,
)
from phasesweep.runtime.console import ConsoleHandler, held_warnings
from phasesweep.runtime.files import (
    LOCK_DIR_OVERRIDE_HIDES,
    atomic_create_text,
    entry_exists,
    lock_dir_override,
    private_atomic_write_text,
)
from phasesweep.runtime.json import (
    JsonObject,
    json_object,
    strict_json_loads,
)
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
    defer_shutdown_signals,
    install_signal_handlers,
)
from phasesweep.runtime.terminal import (
    INDENT,
    MIN_TEXT_WIDTH,
    command_line,
    display_path,
    fit_lines,
    pack,
    paint,
    path_word,
    plural,
    prose_width,
    terminal_width,
    use_color,
    wrap,
)
from phasesweep.trial_table import render_trial_tables, unsettled_running_comment

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"], "max_content_width": 100}
CONFIG_PATH = click.Path(exists=True, dir_okay=False, path_type=Path)
CONFIG_OVERRIDES = click.option(
    "--set",
    "settings",
    multiple=True,
    metavar="KEY=VALUE",
    help=(
        "Override a config value with a YAML VALUE; repeatable. KEY is dot-separated "
        "(env.NOTE); select a phase as phases[NAME] or phases[0]. A key that contains a dot "
        "goes in brackets: phases[NAME].fixed_overrides[optimizer.lr]."
        # The \b paragraph keeps the URL unwrapped, so a terminal never breaks it mid-word.
        f"\n\n\b\n{SET_SYNTAX}"
    ),
)
MCP_CATALOG = click.option(
    "--catalog",
    required=True,
    metavar="PATH",
    type=CONFIG_PATH,
    help="MCP catalog that maps agent-visible experiment ids to config files.",
)

# Exit taxonomy for the process-level boundary in main(). Commands that already
# choose an exit status keep it; these are the codes the boundary itself uses.
_USAGE_EXIT = 2  # bad input: config or arguments
_FAILURE_EXIT = 1  # the run itself failed
_INTERNAL_EXIT = 70  # sysexits EX_SOFTWARE: a phasesweep bug
_RETRY_EXIT = 75  # sysexits EX_TEMPFAIL: the same command can succeed later, unchanged
_ABORT_EXIT = 130  # 128 + SIGINT

#: How the help of a command that can exit ``_RETRY_EXIT`` opens its exit-status sentence.
_RETRY_HELP = (
    f"Exit status {_RETRY_EXIT} means run the same command again later, once the blocker its "
    "message names clears"
)

# Column limits for the `explain` listing.
_SIGNATURE_COLUMN_CAP = 40
_SUMMARY_WIDTH = 72

#: The ``run.log`` of the run in progress, which :func:`main` names last on every exit.
_RUN_LOG: ContextVar[Path | None] = ContextVar("phasesweep_run_log", default=None)


@contextlib.contextmanager
def _console_logging(verbose: bool, *, dry_run: bool = False) -> Iterator[ConsoleHandler]:
    """Show a run's report and warnings on stderr, leave the rest to ``run.log``, restore on exit.

    :param bool verbose: Record ``DEBUG`` messages in ``run.log``; the console is unchanged.
    :param bool dry_run: Print lines without the clock stamp, as the report of a plan has none,
        and print the plan itself on stdout.
    :return Iterator[ConsoleHandler]: Context manager for the command's lifetime, yielding the
        handler so a command that loads an experiment can size the phase column.
    """
    package = logging.getLogger("phasesweep")
    root = logging.getLogger()
    handler = ConsoleHandler(dry_run=dry_run)
    previous_level = package.level
    previous_verbosity = optuna.logging.get_verbosity()
    package.setLevel(logging.DEBUG if verbose else logging.INFO)
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    root.addHandler(handler)
    try:
        yield handler
    finally:
        root.removeHandler(handler)
        optuna.logging.set_verbosity(previous_verbosity)
        package.setLevel(previous_level)


@click.group(
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Phase-chained hyperparameter sweeps driven by a YAML file.\n\n"
        "Start with phasesweep init, which writes a runnable template experiment and prints "
        "the commands that validate and run it."
    ),
)
@click.version_option(package_name="phasesweep")
def cli() -> None:
    """Run the phasesweep command line interface."""


class _StandardStreamFile(io.FileIO):
    """A standard stream's descriptor that discards what can no longer be written."""

    #: Write errors that mean nobody can read the stream any more: a pipe whose reader exited
    #: (``EPIPE``) and a terminal that hung up, as a dropped SSH session's does (``EIO``). A
    #: class attribute, because a stream is flushed as it is destroyed at interpreter exit,
    #: after module globals are cleared.
    _READER_GONE = frozenset({errno.EPIPE, errno.EIO})

    #: Set once a write error other than a gone reader has been raised.
    _failed: bool = False

    def write(self, data: ReadableBuffer, /) -> int:
        """Write ``data``, or drop it when the reader is gone or an earlier write failed.

        :param ReadableBuffer data: Encoded text from the stream's buffer.
        :raises OSError: The first write failure other than a gone reader, such as a full disk.
        :return int: The number of bytes the descriptor took, all of them when dropped.
        """
        # Text for a gone reader is dropped as if written: nothing stays buffered for interpreter
        # shutdown to fail on (status 120), and Click's broken-pipe handling (status 1) is never
        # reached. Any other error is raised once, then later text is dropped so the exit flush
        # neither reports it again nor changes the status.
        if self._failed:
            return memoryview(data).nbytes
        try:
            return super().write(data)
        except OSError as exc:
            if exc.errno in self._READER_GONE:
                return memoryview(data).nbytes
            self._failed = True
            raise


def _discard_unreadable_output(stream: TextIO | None) -> TextIO:
    """Rebuild a standard stream without letting an absent reader interrupt the command.

    :param TextIO | None stream: ``sys.stdout`` or ``sys.stderr``.
    :return TextIO: A sink if Python started without the stream, the stream itself for captures
        without a descriptor, or a rebuilt stream that preserves its text settings.
    """
    if stream is None:
        return Path(os.devnull).open("w", encoding="utf-8", errors="backslashreplace")
    if not isinstance(stream, io.TextIOWrapper):
        return stream
    try:
        descriptor = stream.fileno()
    except OSError:
        return stream
    stream.flush()
    return io.TextIOWrapper(
        io.BufferedWriter(_StandardStreamFile(descriptor, "w", closefd=False)),
        encoding=stream.encoding,
        errors=stream.errors,
        line_buffering=stream.line_buffering,
        write_through=stream.write_through,
    )


def main() -> None:
    """Run the CLI behind a process-level error boundary, then name ``run.log`` however it ended.

    :raises SystemExit: Always, carrying one of ``_USAGE_EXIT`` (bad input),
        ``_FAILURE_EXIT`` (the run failed), ``_RETRY_EXIT`` (the same command can succeed
        later), ``_INTERNAL_EXIT`` (a phasesweep bug), ``_ABORT_EXIT`` (interrupted), or the
        status the command or Click chose.
    """
    _RUN_LOG.set(None)
    sys.stdout = _discard_unreadable_output(sys.stdout)
    sys.stderr = _discard_unreadable_output(sys.stderr)
    try:
        _error_boundary()
    finally:
        run_log = _RUN_LOG.get()
        try:
            logged = run_log is not None and run_log.is_file()
        except OSError:
            # The failure being reported may be an inaccessible directory: asking about the
            # log there must not raise a second error over the first.
            logged = False
        if logged and run_log is not None:
            _print_lines(
                log_path_lines(
                    str(run_log.resolve()), terminal_width(sys.stderr), color=use_color(sys.stderr)
                )
            )


def _error_boundary() -> None:
    """Run the CLI and turn each kind of failure into its message and exit status.

    :raises SystemExit: Always, with the status :func:`main` documents.
    """
    try:
        # Click would take the program name from sys.argv[0], which is not "phasesweep"
        # when the CLI is launched as a module or from a test runner.
        status = cli.main(prog_name="phasesweep", standalone_mode=False)
    except click.ClickException as exc:
        # Includes UsageError, which already carries exit code 2.
        if (
            isinstance(exc, click.NoSuchOption)
            and exc.option_name == "--workdir"
            and exc.ctx is not None
            and any(
                isinstance(param, click.Option) and "--set" in param.opts
                for param in exc.ctx.command.params
            )
        ):
            exc = click.UsageError(
                f"{exc.message} Use --set workdir=PATH; relative paths resolve against the config file's directory.",
                ctx=exc.ctx,
            )
        exc.show()
        sys.exit(exc.exit_code)
    except (click.Abort, KeyboardInterrupt):
        click.echo("Aborted.", err=True)
        sys.exit(_ABORT_EXIT)
    except ConfigError as exc:
        # Redirected output keeps each sentence on one line for the scripts that match on it.
        width = prose_width(sys.stderr)
        text = f"phasesweep: {exc}"
        if width is not None:
            text = "\n".join(fit_lines(str(exc), width, label="phasesweep:"))
        click.echo(text, err=True)
        sys.exit(_USAGE_EXIT)
    except PhaseSweepError as exc:
        width = prose_width(sys.stderr)
        click.echo("\n".join(refusal_lines(exc, width, label="phasesweep:")), err=True)
        sys.exit(_RETRY_EXIT if exc.action is OperatorAction.RETRY else _FAILURE_EXIT)
    except OSError as exc:
        step = (
            "Delete something else on the full disk to free a little space, then run the same "
            "command again."
            if exc.errno == errno.ENOSPC
            else None
        )
        click.echo(with_fix(f"phasesweep: operational error: {exc}", step), err=True)
        sys.exit(_FAILURE_EXIT)
    except Exception:  # the boundary's purpose is to report bugs
        click.echo("phasesweep: internal error — please report this traceback.", err=True)
        traceback.print_exc()
        sys.exit(_INTERNAL_EXIT)
    sys.exit(status if isinstance(status, int) else 0)


_DEFAULT_TEMPLATE = "starter"
_TEMPLATE_PURPOSE_PREFIX = "# phasesweep template: "


def _refuse(command: str, text: str, *, status: int = _USAGE_EXIT) -> NoReturn:
    """Print ``phasesweep COMMAND: TEXT`` on stderr and exit.

    :param str command: The subcommand, such as ``mcp check``.
    :param str text: What was refused, with its next step.
    :param int status: The exit status, defaults to the usage status.
    :raises click.exceptions.Exit: Always.
    """
    click.echo(f"phasesweep {command}: {text}", err=True)
    raise click.exceptions.Exit(status)


def _overwrite_refusal(path: Path) -> str:
    """Say that a command that writes a new file will not replace ``path``.

    :param Path path: Destination that exists, or appeared while the file was published.
    :return str: The refusal and its next step.
    """
    return f"{path} already exists; refusing to overwrite. Pass -o to choose another name."


def _template_names() -> list[str]:
    """List the packaged templates: the default first, then the rest by name.

    :return list[str]: The ``templates`` directory's file names without ``.yaml``.
    """
    entries = resources.files("phasesweep").joinpath("templates").iterdir()
    names = sorted(
        entry.name.removesuffix(".yaml") for entry in entries if entry.name.endswith(".yaml")
    )
    return sorted(names, key=lambda name: name != _DEFAULT_TEMPLATE)


def _template(name: str) -> tuple[str, str]:
    """Read one packaged template, links pinned to the installed source, and its purpose line.

    :param str name: Template name from ``_template_names``.
    :raises ValueError: The template's first line is not the purpose header.
    :return tuple[str, str]: The template's YAML text and the purpose after its header prefix.
    """
    path = resources.files("phasesweep").joinpath("templates", f"{name}.yaml")
    text = pin_documentation_links(path.read_text(encoding="utf-8"))
    first_line = text.splitlines()[0]
    if not first_line.startswith(_TEMPLATE_PURPOSE_PREFIX):
        raise ValueError(f"Template {name!r} must start with {_TEMPLATE_PURPOSE_PREFIX!r}.")
    return text, first_line.removeprefix(_TEMPLATE_PURPOSE_PREFIX).strip()


@cli.command(
    context_settings=CONTEXT_SETTINGS,
    help="Write a runnable template experiment without overwriting files.",
    short_help="Create an experiment from a template.",
)
@click.option(
    "--template",
    type=click.Choice(_template_names()),
    default=_DEFAULT_TEMPLATE,
    show_default=True,
    help="Template to write. Local templates use the packaged toy trainer; mlflow needs "
    "a tracking server and an existing experiment.",
)
@click.option("--list", "list_templates", is_flag=True, help="List the templates and exit.")
@click.option(
    "-o",
    "--output",
    type=click.Path(),
    default=".",
    show_default="the current directory",
    help="Destination file, or a directory that receives TEMPLATE.yaml. A directory is an "
    "existing one or a path ending in a separator, and is created if needed.",
)
def init(template: str, list_templates: bool, output: str) -> None:
    """Write an annotated template experiment and print the review commands.

    :param str template: Name of the packaged template to write.
    :param bool list_templates: Print each template's name and purpose instead of writing.
    :param str output: Destination file, or a directory that receives ``<template>.yaml``;
        existing paths are never replaced.
    :raises click.exceptions.Exit: With code 2 when the destination already exists as a
        file or symlink, including when it appears between the check and the
        atomic publication; with code 1 when staging or publishing fails with
        an ``OSError`` such as a permission, disk-space, or hard-link error.
    """
    if list_templates:
        names = _template_names()
        column = max(len(name) for name in names)
        room = prose_width(sys.stdout)
        for name in names:
            lead = f"{name:<{column}}  "
            purpose = _template(name)[1]
            if room is None:
                click.echo(lead + purpose)
            else:
                click.echo(
                    "\n".join(wrap(purpose, room, indent=lead, subsequent_indent=" " * len(lead)))
                )
        return
    expanded = Path(output).expanduser()
    if expanded.is_dir() or output.endswith(("/", os.sep)):
        expanded = expanded / f"{template}.yaml"
    target = expanded.absolute()
    if entry_exists(target):
        _refuse("init", _overwrite_refusal(target))
    text, _purpose = _template(template)
    try:
        written = atomic_create_text(target, text)
    except OSError as exc:
        _refuse("init", f"cannot write {target}: {exc}", status=_FAILURE_EXIT)
    if not written:
        _refuse("init", _overwrite_refusal(target))

    # Name the expanded path, never the raw option value: shell quoting
    # suppresses "~" expansion, so a quoted raw "~/x.yaml" would name a
    # different (nonexistent) file than the one just written.
    config_arg = path_word(expanded)
    click.echo(f"Wrote the {template} template to {target}")
    click.echo("\nNext: read the template header for prerequisites and trainer adaptation, then:")
    click.echo(f"  {command_line('validate', config_arg)}")
    click.echo(f"  {command_line('run', config_arg, '--dry-run')}")
    click.echo(f"  {command_line('run', config_arg)}")
    click.echo(f"  {command_line('status', config_arg, '--trials')}")
    click.echo(f"  {command_line('mcp', 'init-catalog', '--from', config_arg)}")
    click.echo(
        "\nphasesweep explain lists the top-level config keys; phasesweep explain KEY describes one."
    )
    click.echo("phasesweep init --list describes the other templates.")


@cli.command(
    "report-objective",
    # A negative VALUE, such as a maximized log-likelihood, would otherwise parse as an unknown
    # option. An unknown option still fails: it becomes VALUE, which is not a number, or an extra
    # argument, which Click refuses.
    context_settings={**CONTEXT_SETTINGS, "ignore_unknown_options": True},
    help="Publish a JSON-envelope objective from inside a PhaseSweep trial.",
    short_help="Publish this trial's objective.",
)
@click.argument("value", type=float)
@click.option("--name", required=True, help="Objective name declared by the extractor.")
@click.option("--split", required=True, help="Evaluated data split.")
@click.option(
    "--policy",
    required=True,
    help="Evaluation policy, the exact string the metric extractor's policy names, such as final or best.",
)
@click.option("--checkpoint", required=True, help="Checkpoint identity for this evaluation.")
@click.option("--step", required=True, type=click.IntRange(min=0), help="Evaluation step.")
@click.option(
    "--progress",
    "progress_items",
    multiple=True,
    metavar="NAME=VALUE",
    help="Position on another progress axis at this evaluation, such as tokens=1048576. Repeatable.",
)
def report_objective_cmd(
    value: float,
    name: str,
    split: str,
    policy: str,
    checkpoint: str,
    step: int,
    progress_items: tuple[str, ...],
) -> None:
    """Publish one objective through the trainer-side reporting API.

    :param float value: Finite objective value.
    :param str name: Configured objective name.
    :param str split: Evaluated data split.
    :param str policy: Evaluation policy.
    :param str checkpoint: Checkpoint identity.
    :param int step: Non-negative evaluation step.
    :param tuple[str, ...] progress_items: ``NAME=VALUE`` progress positions.
    :raises click.BadParameter: If the objective metadata is invalid.
    :raises click.ClickException: If the PhaseSweep trial environment is absent.
    """
    progress: dict[str, int | float] = {}
    for item in progress_items:
        axis, separator, raw = item.partition("=")
        if not separator or axis in progress:
            raise click.BadParameter(
                f"expected unique NAME=VALUE pairs, got {item!r}.", param_hint="'--progress'"
            )
        try:
            progress[axis] = int(raw)
        except ValueError:
            try:
                progress[axis] = float(raw)
            except ValueError:
                raise click.BadParameter(
                    f"{item!r} does not end in a number.", param_hint="'--progress'"
                ) from None
    try:
        progress_values(progress)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="'--progress'") from exc
    try:
        destination = report_objective(
            value,
            name=name,
            split=split,
            policy=policy,
            checkpoint=checkpoint,
            step=step,
            progress=progress or None,
        )
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="objective") from exc
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Wrote objective to {destination}")


@cli.command(
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Run configured phases. --from-phase skips earlier phases and needs only the "
        "winners the remaining phases inherit. The full log is run.log in the experiment's "
        "directory.\n\n"
        f"{_RETRY_HELP}, such as a lock another run holds; 128+N means signal N stopped the "
        "run, and running it again resumes a persistent study."
    ),
    short_help="Run configured phases.",
)
@click.argument("config_path", metavar="CONFIG", type=CONFIG_PATH)
@click.option(
    "--from-phase",
    metavar="PHASE",
    default=None,
    show_default="first phase",
    help="Skip earlier phases and load winners required by the remaining phases.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help=(
        "Print what a run would launch and one example command per phase, and refuse most of "
        "what a run would refuse over the recorded trials, without launching trials."
    ),
)
@CONFIG_OVERRIDES
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    help="Record DEBUG messages in run.log; the console shows the same lines either way.",
)
def run(
    config_path: Path,
    from_phase: str | None,
    dry_run: bool,
    settings: tuple[str, ...],
    verbose: bool,
) -> None:
    """Run all phases defined in ``config_path``.

    :param Path config_path: Path to the experiment YAML file.
    :param str | None from_phase: Optional phase name to start from after loading
        required earlier winners from disk.
    :param bool dry_run: Preview the trials each phase would launch, refuse most of what a
        run would refuse over the recorded trials, and render example commands, without
        launching subprocesses.
    :param tuple[str, ...] settings: ``KEY=VALUE`` assignments with YAML values.
    :param bool verbose: Record ``DEBUG`` messages in ``run.log``; the console is unchanged.
    :raises ConfigError: The config file cannot be parsed or fails model validation.
    :raises click.BadParameter: ``from_phase`` names no configured phase; the usage error exits
        with status 2.
    :raises PhaseSweepShutdown: An interrupted run is re-raised unchanged.
    """
    with _console_logging(verbose, dry_run=dry_run) as console:
        # Install before config parsing so CLI SIGINT/SIGTERM behavior and exit
        # codes remain structured throughout startup, including dry-run previews.
        # run_experiment() repeats this idempotently for direct library callers.
        install_signal_handlers()
        # Raise outside validation callbacks that may discard an asynchronous exception.
        with defer_shutdown_signals():
            config = _command_config(config_path, settings=settings)
        console.phase_width = phase_column(config)
        if from_phase is not None:
            valid = [p.name for p in config.phases]
            if from_phase not in valid:
                raise click.BadParameter(
                    f"{from_phase!r} is not a phase of this config; its phases are "
                    f"{phase_names(valid)}.",
                    param_hint="--from-phase",
                )
        run_log = _run_log_path(config)
        if not dry_run:
            _RUN_LOG.set(run_log)
            _print_lines(
                banner(
                    config,
                    config_path=display_path(config_path),
                    workdir=display_path(_experiment_dir(config)),
                    log_path=str(run_log.resolve()),
                    from_phase=from_phase,
                    width=terminal_width(sys.stderr),
                    color=use_color(sys.stderr),
                )
            )
        finished: list[TerminalReport] = []
        before, started = output_stamps(config), time.monotonic()
        try:
            run_experiment(
                config,
                from_phase=from_phase,
                dry_run=dry_run,
                terminal_callback=finished.append,
                config_file=config_path,
            )
        except PhaseSweepShutdown as exc:
            if exc.published_result_committed:
                click.echo("phasesweep: stopped after the result was published.", err=True)
            elif not dry_run:
                command = config_command(
                    "run",
                    config_path,
                    settings,
                    *(("--from-phase", from_phase) if from_phase else ()),
                )
                step = (
                    "resume" if config.persistent else f"start over ({STORAGE_NULL_KEEPS_NOTHING})"
                )
                click.echo(stopped_text(command, step=step), err=True)
            raise
        else:
            if not dry_run and finished:
                _print_lines(
                    closing_block(
                        config,
                        finished[-1],
                        elapsed=time.monotonic() - started,
                        before=before,
                        config_path=config_path,
                        settings=settings,
                        from_phase=from_phase,
                        width=terminal_width(sys.stderr),
                        color=use_color(sys.stderr),
                    )
                )
        finally:
            # A terminal report means the engine logged its closing lines, which count what
            # stays pending, however the run ended; a run refused before that, as by a live
            # run's lock, gets no step to send records it may not own.
            if not dry_run and finished:
                echo_sync_step(config, config_path, settings)


def _print_lines(lines: list[str]) -> None:
    """Write one rendered block to stderr.

    :param list[str] lines: Rendered lines of the block.
    """
    click.echo("\n".join(lines), err=True)


def _command_config(path: Path, *, settings: tuple[str, ...]) -> Experiment:
    """Apply invocation overrides and validate the derived configuration.

    :param Path path: Original config file, which remains unchanged.
    :param tuple[str, ...] settings: ``KEY=VALUE`` assignments with YAML values; the key
        syntax is :data:`phasesweep.config.run_overrides.SET_SYNTAX`.
    :raises click.BadParameter: An assignment cannot address a config value.
    :raises ConfigError: The derived config fails normal model validation.
    :return Experiment: Fully validated config with original path anchoring.
    """
    from pydantic import ValidationError

    created: list[CreatedKey] = []

    def assign(payload: dict[object, object]) -> None:
        """Apply invocation settings and record any keys they create.

        :param dict[object, object] payload: Parsed configuration edited before model validation.
        :raises click.BadParameter: A setting cannot address a configuration value.
        """
        for setting in settings:
            try:
                new_key = apply_set(payload, setting)
            except SetPathError as exc:
                raise click.BadParameter(str(exc), param_hint="--set") from exc
            if new_key is not None:
                created.append(new_key)

    try:
        return load_experiment(path, edit=assign)
    except ConfigError:
        raise
    except ValidationError as exc:
        detail = "\n".join([describe_validation_error(exc), *created_key_notes(exc, created)])
        raise ConfigError(f"{path}{' (overrides)' if settings else ''}: {detail}") from exc
    except ValueError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


@cli.command(
    context_settings=CONTEXT_SETTINGS,
    help="Validate a phasesweep experiment config without launching any trials.",
    short_help="Validate a config file.",
)
@click.argument("config_path", metavar="CONFIG", type=CONFIG_PATH)
@CONFIG_OVERRIDES
def validate(config_path: Path, settings: tuple[str, ...]) -> None:
    """Validate config and read-only GPU inventory without launching work.

    :param Path config_path: Experiment YAML whose relative paths anchor to its directory.
    :param tuple[str, ...] settings: Config overrides applied before validation.
    :raises ConfigError: The derived configuration cannot be loaded or validated.
    :raises LaunchEnvironmentError: ``execution.cwd`` is not a directory on this host, or the
        trial command's program is written with a ``/`` and is not an executable file. A program
        found through ``PATH`` is left to a launch, which judges it on the PATH it starts with.
    :raises TrialTargetRefusedError: A fixed-configuration or grid target exceeds its
        recorded retry ceiling.
    :raises StudyStorageUnavailableError: The ledger cannot be read to check a raised target.
    """
    with _console_logging(verbose=False, dry_run=True) as console:
        config = _command_config(config_path, settings=settings)
        console.phase_width = phase_column(config)
        checked = [PhaseOutlook(phase.name) for phase in config.phases]
        # The report is the one place a warning of these checks appears; a refusal prints the
        # ones held before it.
        with held_warnings() as hold:
            log_plan_warnings(config)
            preview_busy(config, counts=False)
            _require_launch_target(config)
            validate_trial_targets(config)
            for phase, found in zip(config.phases, checked, strict=True):
                check_gpus(config, phase, found)
        unplaced: list[str] = []
        place_held_warnings(hold, checked, unplaced)
    width, color = terminal_width(sys.stdout), use_color(sys.stdout)
    lines = PlanReport(config, "validate", checked=checked, checked_warnings=unplaced).render(
        width, color=color
    )
    # Validation never compares the config with a study's recorded identity or the environment
    # of its recorded trials, and it leaves a trial program found through PATH to the launch's
    # PATH, so an edit that a recorded study refuses and a program that is not installed both
    # pass it. The ledger is read only for some targets, so this cannot tell whether a study is
    # recorded and says it every time. Whether a listed variable is set is ambient state, which
    # only a dry run reads.
    sentence = (
        "Checked the config alone. A dry run also compares it with the recorded study and "
        "its trials' environment, checks the trial program on PATH, and names any listed "
        "environment variable that is unset."
    )
    dry_run = config_command("run", config_path, settings, "--dry-run")
    lines.extend(["", *wrap(sentence, width), f"{paint('Next:', 'label', color=color)} {dry_run}"])
    click.echo("\n".join(lines))


def _render_phase_comment(comment: str | None, *, prefix: str) -> None:
    """Render a phase comment one line at a time with ``prefix``.

    :param str | None comment: Optional phase comment to render.
    :param str prefix: Prefix to place before each rendered comment line.
    """
    if comment:
        for line in comment.strip().splitlines():
            click.echo(f"{prefix}{line}")


@cli.command(
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Explain config keys from the packaged reference. Without KEY, list the top-level "
        "keys; with a KEY such as 'phases[].sampler' (quote brackets), print it and every "
        "key below it with the rules that govern it. --notes prints the general notes on "
        "the config file, paths, YAML typing and the study fingerprint."
    ),
    short_help="Explain config keys.",
)
@click.argument("key", metavar="[KEY]", required=False)
@click.option(
    "--notes",
    is_flag=True,
    help="Print the general notes on the config file, paths, YAML typing and the study fingerprint.",
)
def explain(key: str | None, notes: bool) -> None:
    """Print the configuration reference for one key, list the top-level keys, or print its notes.

    :param str | None key: Config key in any spelling the reference accepts, printed after the
        rules that govern it (``phases`` as a compact index), or None to list the top-level keys.
    :param bool notes: Print the reference's general notes instead of keys.
    :raises click.UsageError: ``notes`` is combined with a ``key``.
    :raises click.exceptions.Exit: With code 2 when ``key`` matches no documented key.
    """
    if notes:
        if key is not None:
            raise click.UsageError("--notes takes no KEY.")
        for line in reference_notes():
            _echo_reference_line(line)
        return
    if key is None:
        _render_reference_index()
        return
    entries, near = lookup_or_suggest(key)
    if not entries:
        miss = f"no config key matches {key!r}."
        if near:
            commands = [command_line("explain", path) for path in near]
            _refuse("explain", "\n".join([f"{miss} Closest:", *commands]))
        _refuse("explain", f"{miss} Run `phasesweep explain` to list the top-level keys.")
    if plain_path(key) == "phases":
        # The compact index carries only the rules over the whole phase list.
        _render_rules(entries[:1])
        room = prose_width(sys.stdout)
        limit = _SUMMARY_WIDTH if room is None else max(room - len(INDENT), MIN_TEXT_WIDTH)
        for entry in entries:
            if plain_path(entry.path).count(".") == 1:
                click.echo(f"{entry.path}: {entry.signature}")
                click.echo(f"{INDENT}{first_sentence(entry, limit)}")
        _echo_pointer("Narrow with a key:", "phasesweep explain 'phases[].search_space'")
        return
    _render_rules(entries)
    for index, entry in enumerate(entries):
        if index:
            click.echo()
        click.echo(f"{entry.path}: {entry.signature}")
        for line in entry.comments:
            _echo_reference_line(line, indent=INDENT)


def _echo_reference_line(line: str, *, indent: str = "") -> None:
    """Print one line of reference prose, wrapped on a terminal and as written when redirected.

    A wrapped line continues under itself, one indent step deeper. A line that holds a run of
    spaces is an aligned table row, which keeps its natural width.

    :param str line: One comment, rule or note, without its indent.
    :param str indent: Prefix of the line, defaults to none.
    """
    width = prose_width(sys.stdout)
    if width is None or "  " in line:
        click.echo(indent + line)
        return
    click.echo("\n".join(fit_lines(line, width, indent=indent, hanging=INDENT)))


def _render_rules(entries: Sequence[ReferenceEntry]) -> None:
    """Print the section rules and shared-block descriptions that govern some entries.

    :param Sequence[ReferenceEntry] entries: Entries about to be printed, in file order.
    """
    for rules in packaged_reference().rules_for(entries):
        click.echo(f"{rules.title}:")
        for line in rules.lines:
            _echo_reference_line(line, indent=INDENT)
        click.echo()


def _render_reference_index() -> None:
    """Print each section's top-level keys with signature, summary and sub-key count.

    Redirected, each summary is cut at ``_SUMMARY_WIDTH``. On a terminal it is cut to the room
    the key and signature columns leave; when a row within the signature cap would keep fewer
    than ``MIN_TEXT_WIDTH`` columns, every summary goes on the line under its key instead, as
    does one beside an overflowing signature. A key and signature are never cut.
    """
    entries = top_level_entries()
    width = max(len(entry.path) for entry in entries)
    # A signature longer than the cap overflows its column instead of widening every row.
    sig_width = max(len(e.signature) for e in entries if len(e.signature) <= _SIGNATURE_COLUMN_CAP)
    rows: list[tuple[ReferenceEntry, str, str]] = []
    for entry in entries:
        count = len(lookup(entry.path)) - 1
        suffix = f" ({plural(count, 'sub-key')})" if count else ""
        rows.append((entry, f"  {entry.path:<{width}}  {entry.signature:<{sig_width}}  ", suffix))
    room = prose_width(sys.stdout)
    beside = room is not None and all(
        room - len(row) - len(suffix) >= MIN_TEXT_WIDTH
        for entry, row, suffix in rows
        if len(entry.signature) <= _SIGNATURE_COLUMN_CAP
    )
    below = INDENT * 2
    section = None
    for entry, row, suffix in rows:
        if entry.section != section:
            if section is not None:
                click.echo()
            click.echo(entry.section)
            section = entry.section
        if room is None:
            click.echo(f"{row}{first_sentence(entry, _SUMMARY_WIDTH)}{suffix}")
        elif beside and (limit := room - len(row) - len(suffix)) >= MIN_TEXT_WIDTH:
            click.echo(f"{row}{first_sentence(entry, limit)}{suffix}")
        else:
            limit = max(room - len(below) - len(suffix), MIN_TEXT_WIDTH)
            click.echo(f"{row.rstrip()}\n{below}{first_sentence(entry, limit)}{suffix}")
    click.echo()
    _echo_pointer("Narrow with a key, for example:", "phasesweep explain 'phases[].sampler'")
    _echo_pointer(
        "General notes on the config file, paths, YAML typing and the study fingerprint:",
        "phasesweep explain --notes",
    )


def _echo_pointer(text: str, command: str) -> None:
    """Print prose that ends in a command to run, wrapped on a terminal with the command whole.

    :param str text: The prose before the command.
    :param str command: The command, which a terminal line break never splits.
    """
    room = prose_width(sys.stdout)
    if room is None:
        click.echo(f"{text} {command}")
        return
    click.echo("\n".join(pack([*text.split(), command], room, separator=" ")))


def _winner_code_text(state: CodeState | None, experiment: Experiment) -> str:
    """Render the winning trial's recorded code state for a ``show-winners`` comment line.

    :param CodeState | None state: The state the trial recorded at launch, ``None`` for none.
    :param Experiment experiment: The experiment whose patch directory holds the diff and whose
        storage says whether a ledger holds the trial.
    :return str: The commit, then the patch of any uncommitted changes, or ``unknown`` and why.
    """
    if state is None and not experiment.persistent:
        return "unknown (storage: null keeps no ledger to read it from)"
    if state is None:
        return "unknown (none recorded: no git work tree, or git failed)"
    if state["diff"] is None:
        return f"commit {state['commit']}"
    patch = display_path(patch_path(experiment, state["diff"]))
    return f"commit {state['commit']} with uncommitted changes {patch}"


@cli.command(
    name="show-winners",
    context_settings=CONTEXT_SETTINGS,
    help="Print concise phase winners, including unpublished results from the latest run.",
    short_help="Print saved phase winners.",
)
@click.argument("config_path", metavar="CONFIG", type=CONFIG_PATH)
@CONFIG_OVERRIDES
def show_winners(config_path: Path, settings: tuple[str, ...]) -> None:
    """Print concise winners from published or unfinished generation records.

    :param Path config_path: Config used to locate the publication and label drift as historical.
    :param tuple[str, ...] settings: The same config overrides used by the run.
    :raises PublicationAccessError: This user cannot validate the publication.
    :raises PublicationIntegrityError: The publication is corrupt; nothing is rendered.
    :raises WinnerIntegrityError: An unpublished winner's producing snapshot is unavailable or invalid.
    """
    config = _command_config(config_path, settings=settings)
    read = read_winners(config)
    views = [phase.winner for phase in read.phases if phase.winner is not None]
    if read.generation_id is not None:
        label = "" if read.is_published else " (unpublished)"
        click.echo(f"# generation: {read.generation_dir}{label}")
    if not read.is_published and any(
        not view.is_published and view.config_matches_current is False for view in views
    ):
        click.echo(
            f"# Historical experiment result: unpublished generation {read.generation_id} "
            "does not match the current config."
        )
    if (published := read.publication) is not None:
        if read.publication_matches is True and len(read.phases) > len(published.phase_plan):
            click.echo("# Published phase results; appended phases have not run yet.")
        elif read.publication_matches is False:
            click.echo(
                "# Historical experiment result: published generation "
                f"{published.generation_id} does not match the current config."
            )
            click.echo("# Rendering the saved phase plan and annotations.")
    multiple_sources = len({view.generation_id for view in views}) > 1
    for source_id, trainer_base in read.trainer_bases.items():
        source_label = f" for generation {source_id}" if multiple_sources else ""
        click.echo(f"# Producing argparse trainer base{source_label}, before phase overrides.")
        click.echo(
            yaml.dump({"trainer_config": trainer_base}, Dumper=_WinnerDumper, sort_keys=False)
        )

    for phase in read.phases:
        name, winner = phase.name, phase.winner
        if winner is not None:
            click.echo(f"=== {name} ===")
            carried = ""
            if winner.source is not None and winner.source.generation_id != winner.generation_id:
                carried = f"; winner trial from generation {winner.source.generation_id}"
            click.echo(
                f"# winner generation: {winner.generation_id} "
                f"({'published' if winner.is_published else 'unpublished'}){carried}"
            )
            click.echo(f"# winner code: {_winner_code_text(winner.code_state, config)}")
            if (
                winner.is_published
                and not read.is_published
                and winner.config_matches_current is False
            ):
                click.echo(
                    "# Historical published phase result: does not match the current config."
                )
            _render_phase_comment(phase.comment, prefix="# ")
            for warning in winner.checkpoint_warnings:
                click.echo(f"# WARNING: {warning}")
            if (interrupted := interrupted_clause(winner.reruns)) is not None:
                click.echo(f"# {INTERRUPTED_LABEL} {interrupted}")
            if winner.repeats is not None:
                repeats = winner.repeats
                click.echo(f"# metric is the {repeats['reduce']} over {repeats['n']} repeats.")
                click.echo(f"# trial_number {winner.trial_number} names the group's last member.")
                click.echo(
                    "# Choose a checkpoint explicitly from repeats.members below; each member includes its trial_dir."
                )
            if phase.record is not None:
                click.echo(f"# full record: {phase.record}")
            if winner.trial_dir is not None and winner.repeats is None:
                click.echo(f"# trial_dir: {read.experiment_dir / winner.trial_dir}")
            payload: JsonObject = {
                "trial_number": winner.trial_number,
                "metric": {phase.metric_name: winner.metric},
                "params": json_object(winner.params),
                "effective_overrides": json_object(winner.effective_overrides),
                "gates_passed": winner.gates_passed,
                "incomplete": winner.incomplete,
                "observed": dict(winner.observed),
                "confound": None if winner.confound is None else json_object(winner.confound),
                "repeats": None if winner.repeats is None else json_object(dict(winner.repeats)),
                "cost_advisory": winner.cost_advisory,
                "cost_advisory_status": winner.cost_advisory_status,
                "tie_groups": (
                    None
                    if winner.tie_groups is None
                    else [json_object(dict(group)) for group in winner.tie_groups]
                ),
                "edge_advisory": winner.edge_advisory,
                "edge_advisory_status": winner.edge_advisory_status,
                "inherited_advisory": winner.inherited_advisory,
            }
            if winner.repeats_detail is not None:
                detail = winner.repeats_detail
                if isinstance(payload["repeats"], dict):
                    payload["repeats"]["key"] = detail["key"]
                    payload["repeats"]["members"] = [
                        {
                            "trial_number": member["trial_number"],
                            "repeat": member["repeat"],
                            "trial_dir": str(read.experiment_dir / member["trial_dir"]),
                        }
                        for member in detail["members"]
                    ]
            click.echo(yaml.dump(payload, Dumper=_WinnerDumper, sort_keys=False).rstrip())
        else:
            click.echo(f"=== {name} === (no winner yet)")
            _render_phase_comment(phase.comment, prefix="# ")


class _WinnerDumper(yaml.SafeDumper):
    """Render winner floats to twelve significant digits, leaving the stored values alone."""

    def represent_float(self, value: float) -> yaml.ScalarNode:
        """Round to the display precision while preserving YAML's float type.

        :param float value: Stored value, left unchanged outside the display.
        :return yaml.ScalarNode: Safe YAML float scalar.
        """
        return super().represent_float(float(f"{value:.12g}"))


_WinnerDumper.add_representer(float, _WinnerDumper.represent_float)


def _status_run_is_active(config: Experiment) -> bool | None:
    """Probe the experiment's run locks once for status, without failing the read.

    :param Experiment config: Experiment whose run locks are probed.
    :return bool | None: Whether another operation holds the locks, ``None`` when the probe
        could not run, which status treats as neither idle nor active.
    """
    try:
        return experiment_is_busy(config)
    except BUSY_PROBE_ERRORS:
        return None


def _copy_refusal(config: Experiment) -> ArtifactRootConflictError | None:
    """Judge, writing nothing, whether a write here is refused as a copy of a standing original.

    :param Experiment config: Experiment whose tree is judged.
    :return ArtifactRootConflictError | None: The refusal any write here meets first, or
        ``None``, also when the sweep markers could not be probed.
    """
    try:
        return copy_refusal(config)
    except BUSY_PROBE_ERRORS:
        return None


#: What status says instead of a command that would start a second run, while one is active.
_RUN_ACTIVE_COMMENT = (
    "# A run is active on this experiment; counts and winners are as of this read."
)


@cli.command(
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Print read-only trial counts and phase state for a phasesweep experiment, as YAML; "
        "--trials prints a table of trials per phase for reading instead."
    ),
    short_help="Print read-only run status.",
)
@click.argument("config_path", metavar="CONFIG", type=CONFIG_PATH)
@CONFIG_OVERRIDES
@click.option(
    "--trials",
    "show_trials",
    is_flag=True,
    help=(
        "Print one table per phase instead of YAML: a column per swept parameter, rows sorted "
        "by value, the winner marked, repeat groups below. trials.csv in each phase's "
        "directory is the machine-readable form."
    ),
)
def status(config_path: Path, show_trials: bool, settings: tuple[str, ...]) -> None:
    """Print read-only run status for ``config_path``, in full before any publication error.

    :param Path config_path: Experiment YAML file to inspect.
    :param bool show_trials: Print per-phase trial tables instead of the YAML status.
    :param tuple[str, ...] settings: The same config overrides used by the run.
    :raises PublicationAccessError: The reported publication cannot be
        validated as the current user.
    :raises PublicationIntegrityError: The reported publication no longer validates.
    """
    config = _command_config(config_path, settings=settings)
    require_study(config)
    run_command = config_command("run", config_path, settings)
    # In a copy whose writes are refused, the refusal replaces every step that writes here.
    copied = _copy_refusal(config)
    # One probe serves every comment: flock cannot test a lock without taking it.
    active = _status_run_is_active(config)
    # A live run's own summary run has no record until its closeout, so only an idle read asks.
    unsaved = (
        unsaved_tracking_comment(config, config_path, settings)
        if active is False and copied is None
        else None
    )
    if show_trials:
        tables = read_trial_tables(config, latest=True)
        running = tables.unsettled_trials
    else:
        inspection = inspect_status(config, validate_ledger(config), run_active=active is True)
        running = inspection.unsettled_trials

    def kept(refusal: PhaseRefusal | None) -> PhaseRefusal | None:
        """Drop a notice that only asks for a run while a run is active or would be refused.

        :param PhaseRefusal | None refusal: A phase's refusal or notice.
        :return PhaseRefusal | None: The refusal, or None when the active run settles it or no
            run here can.
        """
        asks_for_run = isinstance(refusal, (PendingParentNotice, PendingRereadNotice))
        return None if (active or copied) and asks_for_run else refusal

    width = terminal_width(sys.stdout)
    if copied is not None:
        # A lock held here is the original's, through a journal the two trees share.
        click.echo("\n".join(refusal_lines(copied, width if show_trials else None, indent="# ")))
    elif active:
        click.echo(_RUN_ACTIVE_COMMENT)
    elif running and active is False:
        click.echo(unsettled_running_comment(running, run_command, width if show_trials else None))
    if unsaved:
        click.echo(unsaved)
    if show_trials:
        phases = tuple(replace(table, refusal=kept(table.refusal)) for table in tables.phases)
        click.echo(
            render_trial_tables(
                replace(tables, phases=phases),
                config,
                csv_root=None if config.persistent else _experiment_dir(config),
                width=width,
                color=use_color(sys.stdout),
                rerun_command=run_command,
            )
        )
        raise_for_unusable_publication(
            tables.experiment,
            tables.publication_integrity,
            tables.publication_error,
            _experiment_dir(config),
        )
        return
    payload = inspection.payload
    phases_payload = payload.get("phases")
    phase_payloads = (
        [phase for phase in phases_payload if isinstance(phase, dict)]
        if isinstance(phases_payload, list)
        else []
    )
    retained = any(
        phase.get("winner") is not None and phase.get("winner_is_published") is False
        for phase in phase_payloads
    )
    refusals = [refusal for refusal in map(kept, inspection.refusals.values()) if refusal]
    for refusal in refusals:
        click.echo("\n".join(refusal_lines(refusal, None, indent="# ", rerun=run_command)))
    for phase_name, pruned in inspection.pruned.items():
        click.echo(f"# {phase_name}: {pruned_trials_note(pruned)}")
    for phase_name, study in inspection.studies.items():
        if len(states := study_code_states(study.get_trials(deepcopy=False))) > 1:
            click.echo(f"# {phase_name}: {code_states_note(states, config)}")
    trial_data_available = not config.persistent or all(
        phase.get("trial_data_available") is True for phase in phase_payloads
    )
    if retained and active is False and copied is None and not refusals and trial_data_available:
        step = unpublished_winner_step(config, inspection.studies)
        click.echo(
            f"# Winner retained but not published{'.' if step.cause is None else f'; {step.cause}'}"
        )
        click.echo(f"# fix: {step.fix}")
    # The counts and generation print before a publication error, to show what to inspect.
    click.echo(yaml.dump(payload, Dumper=_WinnerDumper, sort_keys=False).rstrip())
    raise_for_unusable_publication(
        str(payload["experiment"]),
        str(payload["publication_integrity"]),
        None if payload.get("publication_error") is None else str(payload["publication_error"]),
        Path(str(payload["workdir"])),
    )


@cli.command(
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Report the trial directories no later run continues in or selects, with their sizes; "
        "--confirm deletes them. Each deleted trial keeps its recorded value and rank.\n\n"
        f"{_RETRY_HELP}, such as a run that holds the experiment's lock."
    ),
    short_help="Delete trial directories no later run needs.",
)
@click.argument("config_path", metavar="CONFIG", type=CONFIG_PATH)
@CONFIG_OVERRIDES
@click.option("--confirm", is_flag=True, help="Delete them, holding the experiment's lock.")
def prune(config_path: Path, settings: tuple[str, ...], confirm: bool) -> None:
    """Report, or with ``confirm`` delete, the trial directories no later run needs.

    :param Path config_path: Experiment YAML file.
    :param tuple[str, ...] settings: The same config overrides used by the run.
    :param bool confirm: Delete the directories instead of only reporting them.
    """
    from phasesweep.prune_report import prune_command  # keeps this command one block

    config = _command_config(config_path, settings=settings)
    require_study(config)
    prune_command(
        config,
        str(config_path),
        command=config_command("prune", config_path, settings, "--confirm"),
        rerun=config_command("run", config_path, settings),
        busy=None if confirm else _status_run_is_active(config),
        confirm=confirm,
    )


@cli.command(
    "sync-tracking",
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Reconcile MLflow run creations and retry uploads without training or selecting "
        f"winners.\n\n{_RETRY_HELP}, such as an MLflow server that gave no answer."
    ),
    short_help="Reconcile and retry MLflow uploads.",
)
@click.argument("config_path", metavar="CONFIG", type=CONFIG_PATH)
@CONFIG_OVERRIDES
@click.option(
    "--generation",
    "generation_id",
    default=None,
    help=(
        "Retry delivery for this generation, including any shared attempt upload it needs; "
        "all generations when omitted."
    ),
)
@click.option(
    "--new-store",
    is_flag=True,
    help=(
        "Declare that the MLflow store that held this experiment's runs is gone for good: new "
        "runs go to the store the config reaches now and finished trials keep their recorded "
        "results, but a later reading change that needs the earlier runs cannot be applied."
    ),
)
def sync_tracking(
    config_path: Path, generation_id: str | None, settings: tuple[str, ...], new_store: bool
) -> None:
    """Reconcile pending native MLflow runs and retry result delivery, naming itself while any is left.

    :param Path config_path: Matching experiment configuration.
    :param str | None generation_id: Generation to synchronize, or ``None`` for all.
    :param tuple[str, ...] settings: The same config overrides used by the run.
    :param bool new_store: Give up the store that held the experiment's runs first.
    :raises click.UsageError: ``new_store`` is combined with a generation.
    :raises ClickException: The generation name or a delivery record is malformed.
    :raises PhaseSweepError: Nothing matching can be synchronized, or records remain pending;
        its step is a retry when MLflow gave no answer or a creation's window is still open,
        and fixing the causes when it refused.
    """
    if new_store and generation_id is not None:
        raise click.UsageError(
            "--new-store applies to the whole experiment; it takes no --generation."
        )
    from phasesweep.tracking.publication import require_mlflow_block
    from phasesweep.tracking.publication import sync_tracking as sync
    from phasesweep.tracking.session import (
        DeliveryTally,
        count_text,
        creation_window_end,
        pending_creation_records,
        refused_text,
    )

    command = config_command(
        "sync-tracking",
        config_path,
        settings,
        # Giving a store up is declared once; a retry after it is the ordinary sync.
        *(() if generation_id is None else ("--generation", generation_id)),
    )
    tally = DeliveryTally()
    with _console_logging(verbose=False) as console:
        config = _command_config(config_path, settings=settings)
        console.phase_width = phase_column(config)
        require_mlflow_block(config)
        require_study(config)
        # Every creation search starts after this, so a window open now was open at its search.
        started = time.time()
        try:
            counts = sync(config, generation_id, tally=tally, new_store=new_store)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        except PhaseSweepShutdown:
            click.echo(sync_stopped_text(config, generation_id, command), err=True)
            raise
    click.echo(yaml.safe_dump(counts, sort_keys=False).rstrip())
    if not counts["pending"]:
        return
    again = f"run this command again:\n{command}"
    if tally.unanswered is not None:
        raise PhaseSweepError(
            f"MLflow delivery remains pending: {tally.unanswered}",
            action=OperatorAction.RETRY,
            remediation=f"Once the server answers, {again}",
        )
    if tally.refused:
        raise PhaseSweepError(
            "MLflow delivery remains pending:" + refused_text(tally.refused),
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                f"Fix {'each cause' if len(tally.refused) > 1 else 'the cause'} in MLflow, "
                f"then {again}"
            ),
        )
    creations = pending_creation_records(config, generation_id)
    open_windows = [
        end for end in (creation_window_end(config, path) for path in creations) if end > started
    ]
    if open_windows:
        assert config.mlflow is not None
        # MLflow answered that no run carries the identity yet, and the lost request may still
        # make one, so only a search after the window can settle the creation. The time is
        # rounded up, so a retry at the printed second is past the window.
        until = math.ceil(max(open_windows))
        left = math.ceil(until - time.time())
        raise PhaseSweepError(
            f"MLflow delivery remains pending: no run yet for {count_text(0, len(open_windows))}, "
            "which may still be created until timeout_seconds "
            f"({config.mlflow.timeout_seconds:g} s) after the request was sent.",
            action=OperatorAction.RETRY,
            remediation=(
                f"Wait until {time.strftime('%H:%M:%S', time.localtime(until))}, about {left} s "
                f"from now, then {again}"
                if left > 0
                else f"That window has closed since the search, so {again}"
            ),
        )
    # The counts printed above, less the creations the window check just listed, so the line
    # agrees with them without reading the records again.
    records = counts["pending"] - len(creations)
    raise PhaseSweepError(
        f"MLflow delivery remains pending: {count_text(records, len(creations))} could not be "
        "sent or settled; the warnings above give each cause.",
        action=OperatorAction.INSPECT_LOGS,
        remediation=f"Once those causes are resolved, {again}",
    )


@cli.group(
    context_settings=CONTEXT_SETTINGS,
    help="Manage the optional MCP server, catalog, and operator recovery.",
    short_help="Manage the MCP server and agent integrations.",
)
def mcp() -> None:
    """Run MCP operator commands."""


@mcp.command(
    name="recover-run",
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Recover an MCP run after uncertain cleanup, an interrupted publication or an "
        "unfinished result snapshot. Without --confirm it only reports the actions; "
        "--confirm performs them."
    ),
    short_help="Recover MCP cleanup or result finalization.",
)
@click.option(
    "--state-dir",
    required=True,
    # RunStore(existing=True) validates the normalized path without creating it.
    # Normalization happens inside the command because Click's resolve_path
    # does not expand "~", unlike the catalog loader.
    type=click.Path(file_okay=False, path_type=Path),
    help="MCP state_dir containing runs/ and logs/.",
)
@click.option("--run-id", required=True, help="MCP run id to recover.")
@click.option(
    "--catalog",
    metavar="PATH",
    type=CONFIG_PATH,
    help=(
        "MCP catalog whose entry names the run's project, and in its `workdir` the run's "
        "artifact tree, where they are now. Omitted: the config path recorded at launch, "
        "refused unless its tree holds the run's generation or the one current at launch."
    ),
)
@click.option(
    "--confirm",
    is_flag=True,
    help="Perform the reported cleanup and stored terminal-result actions.",
)
def mcp_recover_run(state_dir: Path, run_id: str, catalog: Path | None, confirm: bool) -> None:
    """Recover cleanup, interrupted publication, or result finalization.

    :param Path state_dir: MCP state directory containing the run metadata.
    :param str run_id: Identifier of the run to recover.
    :param Path | None catalog: Catalog naming the run's project and artifact tree where they
        are now, or ``None``.
    :param bool confirm: Whether to perform recovery instead of only reporting actions.
    :raises PhaseSweepShutdown: A shutdown signal stopped a confirmed pass, after its workers
        stopped and the command that finishes the recovery printed.
    :raises click.ClickException: If the host is not a supported MCP host, the state
        directory or run id is unknown, the launch outcome is still unresolved, an
        interrupted publication cannot be reconciled from its pointer, runner identity
        cannot rule out PID reuse, the runner or a trial lives in another PID namespace and this
        process cannot prove its processes gone, the runner still appears live, the run config snapshot is missing or
        does not match its recorded digest, no trial-level cleanup evidence can be
        confirmed, restored storage cannot account for published history, or study
        recovery fails with a ``RuntimeError``.
    """
    state_dir = state_dir.expanduser().resolve()
    try:
        require_supported_mcp_host()
    except CatalogError as exc:
        _refuse("mcp recover-run", with_fix(exc, exc.suggestion), status=_FAILURE_EXIT)
    # The engine's warnings, such as a record MLflow refused, print on the console as
    # sync-tracking's do; recovery writes no run.log of its own.
    with _console_logging(verbose=False):
        try:
            recover_run(state_dir, run_id, confirm=confirm, emit=click.echo, catalog=catalog)
        except PhaseSweepShutdown:
            # A stopped pass leaves the run recovery-required unless it had already cleared it,
            # and either way the same command finishes or confirms the recovery.
            command = confirm_command(state_dir, run_id, catalog)
            click.echo(stopped_text(command, step="finish the recovery"), err=True)
            raise


@mcp.command(
    name="serve",
    context_settings=CONTEXT_SETTINGS,
    help="Serve the optional MCP server over stdio using an operator-authored catalog.",
    short_help="Serve the MCP server.",
)
@MCP_CATALOG
@click.pass_context
def mcp_serve(ctx: click.Context, catalog: Path) -> None:
    """Serve the MCP server over stdio.

    :param click.Context ctx: Active Click context used to exit with the server return code.
    :param Path catalog: Operator-authored MCP catalog to load.
    """
    from phasesweep.mcp.server import serve

    ctx.exit(serve(catalog))


def _tool_arguments(ctx: click.Context, param: click.Parameter, value: str) -> JsonObject:
    """Parse the ``mcp call`` argument text as one strict JSON object.

    :param click.Context ctx: Active Click context, unused.
    :param click.Parameter param: Parameter being parsed, unused.
    :param str value: Argument text, ``{}`` when omitted.
    :raises click.BadParameter: If the text is not strict JSON or not an object.
    :return JsonObject: The decoded tool arguments.
    """
    del ctx, param
    try:
        return json_object(strict_json_loads(value))
    except ValueError as exc:
        raise click.BadParameter(f"expected a JSON object of tool arguments: {exc}") from exc


@mcp.command(
    name="call",
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Call one MCP tool in this process using the same dispatch as `mcp serve`. "
        "Start with get_guide, then list_experiments. "
        "launch_run starts a real detached run. If each command gets its own PID sandbox, "
        "launch from a host shell so the runner survives the command.\n\n"
        "Replace demo with an id from list_experiments and RUN_ID with run_id from "
        "launch_run or run.run_id from get_latest_run. "
        "Pass JSON_ARGS as one quoted object. It defaults to {}.\n\n"
        "\b\n"
        "get_guide\n"
        "list_experiments\n"
        'inspect_experiment  \'{"experiment_id":"demo"}\'\n'
        'explain_config      \'{"key":"phases[].sampler"}\'\n'
        'launch_run          \'{"experiment_id":"demo"}\'\n'
        'await_run           \'{"run_id":"RUN_ID"}\'\n'
        'get_run_status      \'{"run_id":"RUN_ID"}\'\n'
        'get_latest_run      \'{"experiment_id":"demo"}\'\n'
        'get_run_results     \'{"run_id":"RUN_ID"}\'\n'
        'cancel_run          \'{"run_id":"RUN_ID"}\'\n\n'
        "Omit key to list config keys. launch_run also accepts from_phase. "
        "await_run accepts timeout_seconds (5 to 600, default 20).\n\n"
        "Exit status 0 prints JSON or get_guide's text, 1 reports a tool error on stderr, "
        "and 2 means bad input or an unloadable catalog."
    ),
    short_help="Call one MCP tool from the shell.",
)
@click.argument("tool", type=click.Choice(TOOL_NAMES), metavar="TOOL")
@click.argument("json_args", metavar="[JSON_ARGS]", default="{}", callback=_tool_arguments)
@MCP_CATALOG
@click.pass_context
def mcp_call(ctx: click.Context, tool: str, json_args: JsonObject, catalog: Path) -> None:
    """Call one MCP tool without a client, for scripting or debugging.

    :param click.Context ctx: Active Click context used to exit with the call's return code.
    :param str tool: Tool name, such as ``list_experiments``.
    :param JsonObject json_args: Tool arguments, already parsed as a JSON object.
    :param Path catalog: Operator-authored MCP catalog to load.
    """
    from phasesweep.mcp.server import call

    ctx.exit(call(catalog, tool, json_args))


@mcp.command(
    name="check",
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Check an MCP catalog: print an ok/FAIL line per experiment, then provision and probe "
        "the state directory and report unreadable or orphaned run records. Runs that still "
        "need `phasesweep mcp recover-run` are not checked. Exit status 0 when all pass, "
        "2 otherwise."
    ),
    short_help="Preflight an MCP catalog.",
)
@MCP_CATALOG
@click.pass_context
def mcp_check(ctx: click.Context, catalog: Path) -> None:
    """Preflight an MCP catalog for the operator, every entry's verdict rather than the first.

    :param click.Context ctx: Active Click context used for the exit code.
    :param Path catalog: Operator-authored MCP catalog to validate.
    """
    try:
        report = check_catalog(catalog)
    except CatalogError as exc:
        _refuse("mcp check", with_fix(exc, exc.suggestion))
    _echo_catalog_report(report)
    override = lock_dir_override()
    if override is not None:
        click.echo("\nthis server's lock dir:")
        click.echo(f"{INDENT}{override}")
        for line in wrap(
            LOCK_DIR_OVERRIDE_HIDES,
            prose_width(sys.stdout),
            indent=INDENT,
            subsequent_indent=INDENT,
        ):
            click.echo(line)
    _refuse_unusable_state_dir("mcp check", report)
    if not report.ok:
        ctx.exit(2)


def _refuse_unusable_state_dir(command: str, report: CatalogCheckReport) -> None:
    """Refuse, after the entry table, a catalog whose state directory or run records failed.

    :param str command: The subcommand, such as ``mcp check``.
    :param CatalogCheckReport report: The catalog check, whose state-directory failure is printed.
    :raises click.exceptions.Exit: The state directory failed its probe.
    """
    if report.state_dir_error is not None:
        _refuse(command, with_fix(report.state_dir_error, report.state_dir_suggestion))


def _echo_catalog_report(report: CatalogCheckReport) -> None:
    """Print a per-experiment ok/FAIL table for an MCP catalog check, paths included.

    :param CatalogCheckReport report: Collected per-entry catalog verdicts; an ok line ends
        with the directory the entry's trainer starts in.
    """
    width = max(len(entry.experiment_id) for entry in report.entries)
    for entry in report.entries:
        if entry.ok:
            actions = f"({', '.join(entry.actions)})" if entry.actions else "(read-only)"
            click.echo(
                f"{entry.experiment_id:<{width}}  ok    {actions}  trainer cwd {entry.trainer_cwd}"
            )
            continue
        message = (entry.error or "").removeprefix(f"{entry.experiment_id!r}: ")
        click.echo(f"{entry.experiment_id:<{width}}  FAIL  {message}")
        if entry.suggestion:
            click.echo(f"{'':<{width}}        fix: {entry.suggestion}")


@mcp.command(
    name="init-catalog",
    context_settings=CONTEXT_SETTINGS,
    help=(
        "Write an annotated MCP catalog with one read-only entry per --from config "
        "(visible_params: none, no allow block) and an absolute state_dir under "
        "PHASESWEEP_HOME/mcp/<catalog-digest> or "
        "${XDG_STATE_HOME:-~/.local/state}/phasesweep/mcp/<catalog-digest>. Existing files "
        "are never overwritten. Edit it, then run `phasesweep mcp check`."
    ),
    short_help="Scaffold an MCP catalog.",
)
@click.option(
    "--from",
    "from_configs",
    multiple=True,
    required=True,
    metavar="PATH",
    type=CONFIG_PATH,
    help="Experiment config to catalog; repeat for more entries.",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("catalog.yaml"),
    show_default=True,
    help="Catalog file to write; an existing file is never overwritten.",
)
def init_catalog(from_configs: tuple[Path, ...], output: Path) -> None:
    """Scaffold an MCP catalog for the operator without overwriting a file.

    :param tuple[Path, ...] from_configs: Experiment configs to catalog.
    :param Path output: Catalog destination; must not already exist.
    """
    if entry_exists(output):
        _refuse("mcp init-catalog", _overwrite_refusal(output))

    def validate_scaffold(staged: Path) -> None:
        """Validate the staged catalog and record where it is published.

        :param Path staged: The staged catalog.
        :raises CatalogError: A cataloged config failed validation.
        """
        registry = Registry.load(staged)
        if registry.failures:
            first = registry.failures[0]
            raise CatalogError(first.error or first.experiment_id, suggestion=first.suggestion)
        private_atomic_write_text(registry.state_dir / "origin", str(output.resolve()) + "\n")

    try:
        text = scaffold_catalog_text(output, from_configs)
        written = atomic_create_text(output, text, validate=validate_scaffold)
    except CatalogError as exc:
        _refuse("mcp init-catalog", with_fix(exc, exc.suggestion))
    except OSError as exc:
        _refuse("mcp init-catalog", f"cannot write {output}: {exc}", status=_FAILURE_EXIT)
    if not written:
        _refuse("mcp init-catalog", _overwrite_refusal(output))
    click.echo(f"wrote {output}")
    # Show where each trainer will start before the operator grants anything.
    report = check_catalog(output)
    _echo_catalog_report(report)
    _refuse_unusable_state_dir("mcp init-catalog", report)
    click.echo(
        "next: fill in each description, decide allow/visible_params, then run "
        f"`{command_line('mcp', 'check', '--catalog', str(output.resolve()))}`"
    )


if __name__ == "__main__":
    main()
