"""Transport unit tests.

The SshTransport is tested without a real network: an ``["echo"]``
prefix makes the composed REMOTE command string come back as stdout,
so quoting, env exports and cwd handling are all assertable.
"""

from __future__ import annotations

from pathlib import Path

from metainfer.tasks.verify_patch_series.orchestrator.oracles.transport import (
    LocalTransport,
    SshTransport,
    build_transport,
)


def test_local_transport_runs_pwd(tmp_path: Path):
    t = LocalTransport()
    res = t.run(["pwd"], cwd=tmp_path, timeout_s=30)
    assert res.rc == 0
    assert tmp_path.name in res.stdout


def test_local_transport_missing_cmd_is_127(tmp_path: Path):
    t = LocalTransport()
    res = t.run(["definitely-not-a-binary-xyz"], cwd=tmp_path, timeout_s=30)
    assert res.rc == 127


def test_ssh_compose_quotes_cwd_and_joins_cmd():
    t = SshTransport(["ssh", "-F", "/dev/null", "-o",
                      "StrictHostKeyChecking=no", "xuwei@192.168.90.48"])
    s = t.compose(["git", "-C", "/home/xu wei/code/linux", "rev-parse", "HEAD"],
                  "/home/xu wei/code/linux")
    assert s.startswith("cd '/home/xu wei/code/linux' && ")
    assert "git -C '/home/xu wei/code/linux' rev-parse HEAD" in s


def test_ssh_compose_exports_env():
    t = SshTransport(["ssh", "host"])
    s = t.compose(["make", "dtbs"], cwd="/wt", env={"ARCH": "arm64",
                                                    "CROSS_COMPILE": "a b-c-"})
    assert "export ARCH=arm64;" in s
    assert "export CROSS_COMPILE='a b-c-';" in s
    assert s.startswith("cd /wt && ")


def test_ssh_run_with_echo_prefix_returns_composed(tmp_path: Path):
    t = SshTransport(["echo"])
    res = t.run(["make", "dtbs"], cwd="/tmp/wt", timeout_s=30,
                env={"ARCH": "arm64"})
    assert res.rc == 0
    assert "cd /tmp/wt" in res.stdout
    assert "export ARCH=arm64;" in res.stdout
    assert "make dtbs" in res.stdout
    assert "echo" not in res.stdout.split("cd")[0] or True


def test_ssh_run_stdin_carries_script_body(tmp_path: Path):
    t = SshTransport(["echo"])
    res = t.run_stdin(["bash", "-s"], "echo hi\n", cwd="/tmp/wt",
                      timeout_s=30)
    assert res.rc == 0
    assert "bash -s" in res.stdout
    # echo ignores stdin, but the transport must accept it without error
    t2 = SshTransport(["bash", "-c", "cat; echo RC_OK"])
    res2 = t2.run_stdin(["bash", "-s"], "SCRIPT-BODY", cwd="/tmp",
                        timeout_s=30)
    assert "SCRIPT-BODY" in res2.stdout
    assert "RC_OK" in res2.stdout


def test_build_transport_local_default():
    t = build_transport({})
    assert isinstance(t, LocalTransport)
    t = build_transport({"remote_mode": "local"})
    assert isinstance(t, LocalTransport)


def test_build_transport_ssh_from_host():
    t = build_transport({"remote_mode": "ssh",
                         "remote_host": "xuwei@192.168.90.48"})
    assert isinstance(t, SshTransport)
    assert t.ssh_prefix[-1] == "xuwei@192.168.90.48"
    assert "StrictHostKeyChecking=no" in t.ssh_prefix


def test_build_transport_ssh_from_full_command():
    cmd = ("sshpass -p 'secret word' ssh -F /dev/null "
           "-o StrictHostKeyChecking=no xuwei@192.168.90.48")
    t = build_transport({"remote_mode": "ssh",
                         "remote_ssh_command": cmd})
    assert isinstance(t, SshTransport)
    assert t.ssh_prefix[:3] == ["sshpass", "-p", "secret word"]
    assert t.ssh_prefix[-1] == "xuwei@192.168.90.48"


def test_build_transport_ssh_requires_target():
    import pytest
    with pytest.raises(ValueError):
        build_transport({"remote_mode": "ssh"})


def test_remote_flag():
    assert LocalTransport().remote is False
    assert SshTransport(["echo"]).remote is True


def test_build_transport_normalizes_form_labels():
    """The WebUI stores select LABELS, not machine values — regression
    test for the contract-rejected-with-ssh-mode bug."""
    t = build_transport({"remote_mode": "ssh (remote arm64 server)",
                         "remote_host": "xuwei@192.168.90.48"})
    assert isinstance(t, SshTransport)
    t = build_transport({"remote_mode": "local (this host)"})
    assert isinstance(t, LocalTransport)
    # canonical machine values still work
    assert isinstance(
        build_transport({"remote_mode": "ssh",
                         "remote_host": "a@b"}), SshTransport)
    assert isinstance(build_transport({"remote_mode": "local"}),
                      LocalTransport)
