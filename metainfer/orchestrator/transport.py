"""Command transport for the verify-patch-series oracle.

The six-gate ladder must run against THE tree it verifies.  Two modes:

* :class:`LocalTransport` — kernel tree, worktrees and gates all live on
  this host (default).
* :class:`SshTransport` — MetaInfer (orchestrator, agents, evidence
  chain) runs on THIS host; the kernel tree, worktrees and every gate
  command execute on a REMOTE host via SSH.  Evidence (stdout/stderr of
  each command, parsed reports) flows back through the SSH channel and
  is written to the LOCAL logs dir, so the review/attribution agents
  read local files and the evidence chain stays on this host.

SSH credentials are supplied by the contract's ``remote_ssh_command``
prefix — e.g. ``sshpass -p '…' ssh -F /dev/null -o
StrictHostKeyChecking=no xuwei@192.168.90.48``.  The oracle never
stores credentials; it shells out to whatever prefix it was given.

All transports raise nothing on command failure — they return
:class:`CmdResult` with the return code, mirroring the previous
subprocess semantics the gates rely on.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


class CmdResult:
    rc: int
    stdout: str
    stderr: str
    cmd: List[str]
    cwd: Optional[str]

    def __init__(self, rc: int, stdout: str, stderr: str,
                 cmd: List[str], cwd: Optional[str] = None) -> None:
        self.rc = rc
        self.stdout = stdout
        self.stderr = stderr
        self.cmd = cmd
        self.cwd = cwd

    @property
    def ok(self) -> bool:
        return self.rc == 0


PathLike = Union[str, Path]


def _env_exports(env: Optional[Dict[str, str]]) -> str:
    if not env:
        return ""
    return " ".join(
        f"export {k}={shlex.quote(str(v))};" for k, v in env.items()
    )


class LocalTransport:
    """Run commands as local subprocesses (original behavior)."""

    remote = False

    def run(self, cmd: List[str], cwd: PathLike, timeout_s: int,
            env: Optional[Dict[str, str]] = None) -> CmdResult:
        merged = dict(os.environ)
        if env:
            merged.update(env)
        try:
            proc = subprocess.run(
                cmd, cwd=str(cwd), capture_output=True, text=True,
                timeout=timeout_s, env=merged,
            )
            return CmdResult(proc.returncode, proc.stdout, proc.stderr,
                              cmd, str(cwd))
        except subprocess.TimeoutExpired as exc:
            return CmdResult(124, exc.stdout or "", exc.stderr or "",
                             cmd, str(cwd))
        except OSError as exc:
            return CmdResult(127, "", str(exc), cmd, str(cwd))

    def run_stdin(self, cmd: List[str], input_text: str, cwd: PathLike,
                  timeout_s: int,
                  env: Optional[Dict[str, str]] = None) -> CmdResult:
        merged = dict(os.environ)
        if env:
            merged.update(env)
        try:
            proc = subprocess.run(
                cmd, cwd=str(cwd), input=input_text, capture_output=True,
                text=True, timeout=timeout_s, env=merged,
            )
            return CmdResult(proc.returncode, proc.stdout, proc.stderr,
                             cmd, str(cwd))
        except subprocess.TimeoutExpired as exc:
            return CmdResult(124, exc.stdout or "", exc.stderr or "",
                             cmd, str(cwd))
        except OSError as exc:
            return CmdResult(127, "", str(exc), cmd, str(cwd))


class SshTransport:
    """Run commands on a remote host through an SSH prefix.

    ``ssh_prefix`` is the full ssh invocation up to (but excluding) the
    remote command — including any sshpass/ssh config parts, e.g.::

        ["sshpass", "-p", "…", "ssh", "-F", "/dev/null",
         "-o", "StrictHostKeyChecking=no", "xuwei@192.168.90.48"]

    Each :meth:`run` composes ``cd <cwd> && export … && <cmd>`` as the
    remote command string.  Timeouts kill the local ssh process (the
    remote side receives SIGHUP as usual for ssh sessions).
    """

    remote = True

    def __init__(self, ssh_prefix: List[str]) -> None:
        if not ssh_prefix:
            raise ValueError("ssh_prefix must not be empty")
        self.ssh_prefix = list(ssh_prefix)

    # -- helpers ------------------------------------------------------- #

    def compose(self, cmd: List[str], cwd: PathLike, env: Optional[Dict[str, str]] = None) -> str:
        """Build the remote command string (also used by unit tests)."""
        return (
            f"cd {shlex.quote(str(cwd))} && {_env_exports(env)} "
            f"{shlex.join(cmd)}"
        )

    def run(self, cmd: List[str], cwd: PathLike, timeout_s: int,
            env: Optional[Dict[str, str]] = None) -> CmdResult:
        remote_cmd = self.compose(cmd, cwd, env)
        return self._exec(remote_cmd, timeout_s, cmd, cwd)

    def run_stdin(self, cmd: List[str], input_text: str, cwd: PathLike,
                  timeout_s: int,
                  env: Optional[Dict[str, str]] = None) -> CmdResult:
        # bash -s reads the script from stdin: no file upload needed.
        remote_cmd = self.compose(cmd, cwd, env)
        return self._exec(remote_cmd, timeout_s, cmd, cwd, stdin=input_text)

    def _exec(self, remote_cmd: str, timeout_s: int, orig_cmd: List[str],
              cwd: PathLike, stdin: Optional[str] = None) -> CmdResult:
        try:
            proc = subprocess.run(
                [*self.ssh_prefix, remote_cmd], capture_output=True,
                text=True, timeout=timeout_s, input=stdin,
            )
            return CmdResult(proc.returncode, proc.stdout, proc.stderr,
                              orig_cmd, str(cwd))
        except subprocess.TimeoutExpired as exc:
            return CmdResult(124, exc.stdout or "", exc.stderr or "",
                             orig_cmd, str(cwd))
        except OSError as exc:
            return CmdResult(127, "", str(exc), orig_cmd, str(cwd))


def normalize_remote_mode(value: Any) -> str:
    """Normalize the form's remote_mode answer to "local" | "ssh".

    The WebUI stores the select LABEL (e.g. "ssh (remote arm64 server)"),
    not a machine value — treat anything containing "ssh" as remote mode.
    """
    mode = str(value or "local").strip().lower()
    return "ssh" if "ssh" in mode else "local"


def build_transport(contract: Dict[str, Any]) -> Union["LocalTransport", "SshTransport"]:
    """Build the transport the contract asks for.

    Local mode (default) needs nothing.  SSH mode requires either a
    full ``remote_ssh_command`` prefix or a ``remote_host`` (default
    ``ssh`` invocation is composed then).
    """
    if normalize_remote_mode(contract.get("remote_mode")) != "ssh":
        return LocalTransport()
    ssh_command = str(contract.get("remote_ssh_command") or "").strip()
    if ssh_command:
        return SshTransport(shlex.split(ssh_command))
    host = str(contract.get("remote_host") or "").strip()
    if not host:
        raise ValueError(
            "remote_mode=ssh requires remote_host or remote_ssh_command"
        )
    return SshTransport([
        "ssh", "-F", "/dev/null", "-o", "StrictHostKeyChecking=no", host,
    ])
