# MCP agent setup

You need Python 3.11 or later on the Linux or macOS server, an experiment that passes validation, and a client with local stdio MCP support. See the [operator guide](mcp.md) for permissions, tools and recovery.

## Setup

### 1. Install the MCP extra

Install PhaseSweep and its optional MCP dependency in the Python environment that provides the server executable:

```bash
pip install "phasesweep[mcp]"
```

For tracked experiments, install `phasesweep[mcp,wandb]` for W&B or `phasesweep[mcp,mlflow]` for MLflow in the same environment. The runner needs access to the configured account or server. See [MLflow setup](mlflow.md) or [contributor setup](development.md) as needed.

### 2. Create and review the catalog

If you need an experiment, `phasesweep init` writes `starter.yaml` without overwriting files. See the [configuration guide](config.md) for other templates and reference lookups, including `explain_config`.

Before cataloging a source-checkout trainer, follow the [trainer environment preflight](config.md#source-checkout-preflight) to verify its imported library and supported arguments under the configured environment. Then create the catalog:

```bash
phasesweep mcp init-catalog --from ./starter.yaml
```

The scaffold validates and writes `catalog.yaml`, provisions its [private state](mcp.md#fresh-mcp-state), and prints each trainer's working directory. Repeat `--from` to add experiments or pass `-o` for another filename. The command refuses to overwrite an existing catalog. Each config filename supplies an entry ID. The entries are read-only with `visible_params: none` until you edit their [permissions](mcp.md#the-catalog).

For a config beneath the catalog directory, the scaffold writes a relative path and `cwd: "."`. Other configs get absolute paths and use their own directory as `cwd`. See the [catalog fields](mcp.md#the-catalog) for how `cwd` and `execution.cwd` interact.

The scaffold writes an absolute `state_dir` under `PHASESWEEP_HOME/mcp/<catalog-digest>` or, when unset, `${XDG_STATE_HOME:-~/.local/state}/phasesweep/mcp/<catalog-digest>`. It creates a missing absolute `PHASESWEEP_HOME`, and any missing parent, with mode 0700 and refuses a relative path. A `PHASESWEEP_HOME` that is or sits beneath a symlink works, and an existing directory keeps its mode. Later environment changes leave the recorded path in place. To move state, edit `state_dir` and restart the server. Use the same catalog for the server and shell calls, and pass its state path to recovery. Each participating shell needs write access.

Validate the reviewed catalog with its absolute path:

```bash
phasesweep mcp check --catalog /absolute/path/to/catalog.yaml
```

The check prints `ok` with permissions and `trainer cwd` for ready entries and a reason and fix for failures. It exits 0 when all checks pass and 2 when any entry fails. It probes the state directory whether or not an entry failed: an unusable `state_dir`, or unreadable or orphaned records that block launch, is named after the table and also exits 2. A catalog can pass while a recorded run still needs [recovery](mcp.md#run-state-and-recovery). For launch-enabled entries the check covers the trainer directory, a program written as an executable path, whether a launch could use the lock directory and read the experiment's lock files, and whether it could write the artifact root and journal directory. Run `phasesweep run CONFIG --dry-run` in the launch environment to check a program found through `PATH`.

### 3. Configure your client

PhaseSweep never reads or writes MCP client configuration files; the operator manages the client-owned server entry.

Configure your client's stdio server with the absolute `phasesweep-mcp` executable and reviewed catalog path, following its documentation for configuration scope and restart behavior:

```text
/absolute/path/to/phasesweep-mcp --catalog /absolute/path/to/catalog.yaml
```

For a server on another machine, the client's command is an [SSH command](#over-ssh) instead.

To run the stdio server directly instead:

```bash
phasesweep mcp serve --catalog /absolute/path/to/catalog.yaml
```

For Codex CLI, the [official MCP instructions](https://learn.chatgpt.com/docs/extend/mcp?surface=cli) use:

```bash
codex mcp add phasesweep -- /absolute/path/to/phasesweep-mcp --catalog /absolute/path/to/catalog.yaml
codex mcp list
```

To keep a client from connecting the server at all, disable it in that client's own MCP settings.

The client supplies the server's environment. If the runner cannot find the trainer program, set `PATH` in the client's server entry or in the experiment's [trainer environment](config.md#trainer-contract). You can also use an absolute program path such as `/absolute/path/to/python train.py --config {config_path}`. The runner log under `state_dir/logs/` names the failed program. A study started from a shell continues under the server unless a variable the experiment lists in `execution.inherit_env` differs; then match the [tracked trainer environment](runtime.md#resolve-a-changed-study-or-trainer-environment).

#### Over SSH

To serve a catalog that lives on another machine, make the client's stdio command an SSH command that starts the server there, with both paths absolute and no terminal allocated:

```text
ssh -T HOST /absolute/path/to/phasesweep-mcp --catalog /absolute/path/to/catalog.yaml
```

A relative `--catalog` resolves against the server's working directory, and a bare `phasesweep-mcp` runs only if the session's `PATH` finds it; otherwise the client sees only the connection close. A terminal (`ssh -t`) mixes the server's log lines and echoed input into the protocol stream and breaks it.

`ssh -T HOST printenv PATH LANG` shows these values in the SSH session's environment. To set `PATH` for the server, use `ssh -T HOST env PATH=/absolute/path/to/env/bin:/usr/bin:/bin /absolute/path/to/phasesweep-mcp --catalog /absolute/path/to/catalog.yaml`. If you will also run the study from a shell, make sure any variable the experiment lists in `execution.inherit_env`, the [tracked environment](config.md#trainer-contract), matches across both launch contexts; the base variables such as `PATH` and `LANG` are not compared unless listed.

To verify, use the absolute `phasesweep` path and the same `env PATH=...` prefix if you set one for the server. Start the dry run from the [catalog entry's `cwd`](mcp.md#the-catalog).

```bash
ssh -T HOST /absolute/path/to/phasesweep mcp check --catalog /absolute/path/to/catalog.yaml
ssh -T HOST 'cd /absolute/path/to/entry-cwd && /absolute/path/to/phasesweep run /absolute/path/to/experiment.yaml --dry-run'
```

The dry run names a missing program when the study still needs trials. Confirm that nothing is printed before the server starts by running `ssh -T HOST true | wc -c`. It must print `0` because output from a shell start-up file corrupts the protocol stream.

The server starts each runner in a new process session. On hosts that put SSH logins in a systemd session scope, the runner and trainer stay in that scope, so check the server's logout policy with `loginctl show-session --property=KillUserProcesses --property=KillOnlyUsers --property=KillExcludeUsers`. If `KillUserProcesses` is enabled for the server's account after the user-list overrides, logind stops the scope on logout with SIGTERM and SIGHUP, the runner records its trial interrupted and a new launch resumes it; the run needs [recovery](mcp.md#run-state-and-recovery) only when the stop escalates to SIGKILL. Otherwise logind leaves the scope running. The systemd build sets the default, and lingering only keeps the user service manager running. See [logind.conf](https://www.freedesktop.org/software/systemd/man/latest/logind.conf.html#KillUserProcesses=).

After disconnecting, use the [reconnection workflow](mcp.md#tool-workflow). Run recovery and troubleshooting on the remote machine as the server's user. If the runner log warns that a replayed winner used another environment, follow the [environment-cohort guidance](runtime.md#resolve-a-changed-study-or-trainer-environment) before using the result.

### 4. Verify the connection

Restart or reconnect the client as required. Ask the agent to use PhaseSweep to list the approved experiments and permitted actions. Name PhaseSweep because the server tells agents to wait for an explicit request to use it. Check the returned catalog entries and any `catalog_status` remedy. A launch needs a separately authorized request. See the [tool workflow](mcp.md#tool-workflow).

To check the same operation without a client, run it from a shell:

```bash
phasesweep mcp call list_experiments --catalog /absolute/path/to/catalog.yaml
```

See [shell calls](mcp.md#calling-a-tool-from-a-shell) for arguments, exit codes and monitoring.

## Maintenance and troubleshooting

Use the [catalog check](#2-create-and-review-the-catalog) after edits. If you replace the environment that supplies `phasesweep-mcp`, update the absolute executable path in the client entry or SSH command.

- `MCP support is not installed`: install the MCP extra in the environment that supplies `phasesweep-mcp`.
- The client cannot start the server: verify the paths in its [stdio entry](#3-configure-your-client) or [SSH command](#over-ssh), then run [the catalog check](#2-create-and-review-the-catalog).
- Permission refusals and catalog path or storage errors point to the [catalog rules](mcp.md#the-catalog). For `catalog_status.stale: true`, or a `catalog_status.remediation` naming an entry that failed to load, run the catalog check and read the server's stderr.
- For a missing trainer program, check the [client](#3-configure-your-client) or [SSH](#over-ssh) environment. For a changed cohort, see [the environment remedy](runtime.md#resolve-a-changed-study-or-trainer-environment).

For launch and lock refusals, unreadable or orphaned run records, a runner that exited before startup, or any required recovery, use the [operator recovery guide](mcp.md#run-state-and-recovery). [PID namespace guidance](mcp.md#pid-namespaces) applies to a run launched from a sandboxed shell. Follow `failure.remediation` when a [terminal snapshot is unavailable](mcp.md#reading-status-responses).
