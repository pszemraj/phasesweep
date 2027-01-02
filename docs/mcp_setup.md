# MCP agent setup

You need Python 3.11 or later on the Linux or macOS server, an experiment that passes validation, and a client with local stdio MCP support. See the [operator guide](mcp.md) for permissions, tools and recovery.

## Setup

### 1. Install the MCP extra

```bash
pip install "phasesweep[mcp]"
```

For tracked experiments, install `phasesweep[mcp,wandb]` for W&B or `phasesweep[mcp,mlflow]` for MLflow in the same environment. The runner needs access to the configured account or server. See [MLflow setup](mlflow.md) or [contributor setup](development.md) as needed.

### 2. Create and review the catalog

If you need an experiment, start with a [config template](config.md#templates). `phasesweep init` writes `starter.yaml`.

Before cataloging a source-checkout trainer, follow the [trainer environment preflight](config.md#source-checkout-preflight) to verify its imported library and supported arguments under the configured environment. Then create the catalog:

```bash
phasesweep mcp init-catalog --from ./starter.yaml
```

The scaffold validates and writes `catalog.yaml`, provisions [private state](mcp.md#fresh-mcp-state), and prints each trainer's working directory. Repeat `--from` to add experiments or use `-o` for another filename. The catalog must be new. Each ID comes from the config filename without its extension. Each sequence outside `A-Z`, `a-z`, `0-9`, `_` and `-` becomes one hyphen. Leading and trailing hyphens are stripped. Rename files that give an empty or duplicate ID. Entries are read-only with `visible_params: none` until you edit their [permissions](mcp.md#the-catalog).

For a config beneath the catalog directory, the scaffold writes a relative path and `cwd: "."`. Other configs get absolute paths and use their own directory as `cwd`. See the [catalog fields](mcp.md#the-catalog) for how `cwd` and `execution.cwd` interact.

The scaffold writes an absolute `state_dir` under `PHASESWEEP_HOME/mcp/<catalog-digest>` when set. Otherwise it uses `phasesweep/mcp/<catalog-digest>` beneath an absolute `XDG_STATE_HOME` or beneath `~/.local/state` when `XDG_STATE_HOME` is unset or relative. It creates missing directories on an absolute `PHASESWEEP_HOME` path with mode 0700, follows symlinks and keeps existing modes. It refuses a relative `PHASESWEEP_HOME`.

Later environment changes leave the recorded path in place. To use a different store, edit `state_dir` and restart the server. Previous runs stay in the original store. Use the same catalog for the server and shell calls, and pass its state path to [recovery](mcp.md#run-state-and-recovery). Each participating shell needs write access.

Validate the reviewed catalog with its absolute path:

```bash
phasesweep mcp check --catalog /absolute/path/to/catalog.yaml
```

The check prints `ok` with permissions and `trainer cwd` for each entry that passes. For a failure, it prints the reason and any fix. It also checks whether `state_dir` is usable and whether unreadable or orphaned records block launches. Exit status 0 means all checks passed, and 2 means the catalog, an entry or the state check failed. An experiment can still be busy or need [recovery](mcp.md#run-state-and-recovery) after a successful check. For launch-enabled entries, it checks the trainer directory, the executable path in a simple command, lock access, and write access to the artifact and journal directories. To check a bare program name, run [`phasesweep run CONFIG --dry-run`](runtime.md#validate-and-preview) from the catalog entry's working directory in the server's launch environment. The dry run checks the program when more training is planned.

### 3. Configure your client

Add a stdio server to your client with both paths absolute. The client manages the entry, configuration scope and restart behavior.

```text
/absolute/path/to/phasesweep-mcp --catalog /absolute/path/to/catalog.yaml
```

Use [SSH](#over-ssh) if the server is on another machine. To start the server directly from a shell, run

```bash
phasesweep mcp serve --catalog /absolute/path/to/catalog.yaml
```

For Codex CLI, the [official MCP instructions](https://learn.chatgpt.com/docs/extend/mcp?surface=cli) use:

```bash
codex mcp add phasesweep -- /absolute/path/to/phasesweep-mcp --catalog /absolute/path/to/catalog.yaml
codex mcp list
```

To keep a client from connecting the server at all, disable it in that client's own MCP settings.

The client supplies the server's environment. If the runner cannot find the trainer program, set `PATH` in the client entry or use an [absolute executable in the trainer command](config.md#trainer-contract). The [runner log](mcp.md#run-state-and-recovery) names the failed program. If the trainer relies on an ambient `PYTHONPATH`, list it in `execution.inherit_env` or use `inherit_env: all`. When switching between a shell and the server, match the [trainer directory and tracked environment](runtime.md#resolve-a-changed-study-or-trainer-environment). Ambient `PATH` and `LANG` can also affect training.

#### Over SSH

To serve a catalog that lives on another machine, make the client's stdio command an SSH command that starts the server there, with both paths absolute and no terminal allocated:

```text
ssh -T HOST /absolute/path/to/phasesweep-mcp --catalog /absolute/path/to/catalog.yaml
```

A relative `--catalog` resolves against the server's working directory, and a bare `phasesweep-mcp` runs only if the session's `PATH` finds it; otherwise the client sees only the connection close. A terminal (`ssh -t`) mixes the server's log lines and echoed input into the protocol stream and breaks it.

`ssh -T HOST printenv PATH LANG` shows these values in the SSH session's environment. To set `PATH` for the server, use `ssh -T HOST env PATH=/absolute/path/to/env/bin:/usr/bin:/bin /absolute/path/to/phasesweep-mcp --catalog /absolute/path/to/catalog.yaml`. Match the [tracked trainer environment](#3-configure-your-client) across launch contexts.

For the [catalog and trainer checks](#2-create-and-review-the-catalog), use the absolute `phasesweep` path and the same `env PATH=...` prefix if you set one for the server. Start the dry run from the [catalog entry's `cwd`](mcp.md#the-catalog).

```bash
ssh -T HOST /absolute/path/to/phasesweep mcp check --catalog /absolute/path/to/catalog.yaml
ssh -T HOST 'cd /absolute/path/to/entry-cwd && /absolute/path/to/phasesweep run /absolute/path/to/experiment.yaml --dry-run'
```

Confirm that nothing is printed before the server starts by running `ssh -T HOST true | wc -c`. It must print `0` because output from a shell start-up file corrupts the protocol stream.

The server starts each runner in a new process session. On hosts that put SSH logins in a systemd session scope, the runner and trainer stay in that scope. Check the server's logout policy with `loginctl show-session --property=KillUserProcesses --property=KillOnlyUsers --property=KillExcludeUsers`. Omit a session ID to query the login manager's settings. If the policy applies to the server account, logind stops the scope on logout. The systemd build sets the default. Lingering keeps the user service manager running while the SSH scope still follows the logout policy. See [logind.conf](https://www.freedesktop.org/software/systemd/man/latest/logind.conf.html#KillUserProcesses=).

After disconnecting, use the [reconnection workflow](mcp.md#tool-workflow) and run any [recovery](mcp.md#run-state-and-recovery) on the remote machine as the server's user.

### 4. Verify the connection

Restart or reconnect the client as required. Ask it to use PhaseSweep to list approved experiments and permitted actions. Check the entries and any `catalog_status` remedy. See the [tool workflow](mcp.md#tool-workflow) for launch authorization.

To check the same operation without a client, run it from a shell:

```bash
phasesweep mcp call list_experiments --catalog /absolute/path/to/catalog.yaml
```

See [shell calls](mcp.md#calling-a-tool-from-a-shell) for arguments, exit codes and monitoring.

## Maintenance and troubleshooting

Use the [catalog check](#2-create-and-review-the-catalog) after edits. If you replace the environment that supplies `phasesweep-mcp`, update the executable path in the client entry or SSH command.

- For `the MCP package is not installed`, follow [installation](#1-install-the-mcp-extra) in the server's environment.
- If the client cannot start the server, check the [stdio entry](#3-configure-your-client) or [SSH command](#over-ssh), then run [the catalog check](#2-create-and-review-the-catalog).
- For `catalog_status` failures, use the [catalog diagnostics](mcp.md#the-catalog).
- For a missing trainer program, check the [client](#3-configure-your-client) or [SSH](#over-ssh) environment.

For launch, lock or recovery failures, use the [operator recovery guide](mcp.md#run-state-and-recovery). For a sandboxed launch, see [PID namespaces](mcp.md#pid-namespaces). Follow `failure.remediation` when a [terminal snapshot is unavailable](mcp.md#reading-status-responses).
