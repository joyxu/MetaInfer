# Remote setup — run the Ascend E2E on the A3 / CANNLab host

This folder connects your local Windows box to the Ascend A3 (Atlas 900 A3 /
CANNLab) host so the end-to-end test can be generated and evaluated there.

Nothing here contains credentials — `remote.env` is gitignored.

---

## Path A — VS Code Remote-SSH (AtomGit Dev Space) ← likely your case

If CANNLab access is an **AtomGit Dev Space** opened with the VS Code **Remote-SSH**
extension, the connection and auth (AtomGit login) are handled by the extension —
you do **not** need `remote.env`, an SSH key, or `remote.ps1`.

1. In VS Code, use Remote-SSH to attach to the CANNLab Dev Space (AtomGit login).
2. Open the **remote terminal** (`Terminal → New Terminal`); it runs on the NPU node.
3. Get the harness + MetaInfer onto the node (the Dev Space usually is a git
   workspace — clone/pull there, or drag-drop the `evaluation/` folder in).
4. Run the read-only environment check:

   ```bash
   bash remote_env_check.sh
   ```

5. Run the end-to-end test (see [Step 4](#step-4--run-the-end-to-end-test-on-the-node)).

Nothing needs to leave the Dev Space, and no credential is ever typed.

> I could not verify the exact CANNLab/AtomGit Dev Space mechanics from public
> docs. If the remote terminal does **not** see the NPUs directly (login node vs
> compute node, container, `module load`), tell me — the dev-space manual page
> would settle it.

---

## Path B — raw SSH from PowerShell (fallback)

Use this only if the node also exposes a normal SSH endpoint (host/port/user +
key). If the VS Code extension is the only way in, ignore Path B.

### Prerequisites

- **Local**: OpenSSH client (`ssh`, `scp`) — already present on this machine.
- **Remote A3 node**: CANN toolkit + ops, the NPU driver (so `npu-smi` works),
  and the **opencode** CLI with a provider configured (`METAINFER_AGENT_BACKEND=opencode`).
- You must be on the network that can reach the node (VPN / jump host if required).

## Step 1 — fill in the connection info

```powershell
Copy-Item remote.env.example remote.env
notepad remote.env        # set REMOTE_HOST / REMOTE_USER / REMOTE_PORT (+ key, jump)
```

## Step 2 — verify the remote environment (read-only)

```powershell
.\remote.ps1 env
```

This runs `remote_env_check.sh` on the node and reports: NPU devices, CANN env
(`ASCEND_HOME_PATH`, ops path), the toolchain (`ccec`/`bisheng`/`msprof`/`cmake`),
the Python stack (`torch`/`torch_npu`/`transformers`/`vllm`), and the `opencode`
CLI. Share the output if something is missing.

## Step 3 — ship the code

The E2E needs, on the remote:

1. the two MetaInfer checkouts (baseline + ascend-kb), and
2. this `evaluation/ascend_framework_quality/` folder.

```powershell
# create the remote workdir
.\remote.ps1 run "mkdir -p $($env:REMOTE_DIR)"

# push the eval harness (from the repo root)
.\remote.ps1 push "..\evaluation\ascend_framework_quality" "/tmp/metainfer-e2e/"

# push a MetaInfer checkout (git is usually better on the node; see below)
```

Preferred: **clone on the node** (or `git push` to an internal remote) rather than
scp a large tree. Both checkouts live in one repo: the baseline is a worktree of
commit `f12c6bd`:

```bash
# on the node
git clone <your-remote> MetaInfer && cd MetaInfer
git worktree add ../MetaInfer-baseline f12c6bd
```

## Step 4 — run the end-to-end test on the node

```bash
cd <remote>/metainfer-e2e/ascend_framework_quality
export ASCEND_RT_VISIBLE_DEVICES=0            # pick the assigned NPU(s)

# 1) generate with each build (opencode backend)
python generate_with_metainfer.py \
    --metainfer-root <...>/MetaInfer-baseline \
    --requirements requirements.ascend.gen-cpp.json \
    --model-path /models/Qwen3-8B/qwen3-8b-f16.gguf \
    --run-dir runs/baseline
python generate_with_metainfer.py \
    --metainfer-root <...>/MetaInfer \
    --requirements requirements.ascend.gen-cpp.json \
    --model-path /models/Qwen3-8B/qwen3-8b-f16.gguf \
    --run-dir runs/ascend-kb

# 2) golden ground truth (Qwen3-8B via HF, or a trusted reference)
python capture_golden.py --hf /models/Qwen3-8B --out golden.json

# 3) evaluate each framework + the vLLM-Ascend reference
python evaluate_framework.py --launch "bash <baseline-fw>/serve.sh"  --framework-name baseline    --golden golden.json --out baseline_result.json
python evaluate_framework.py --launch "bash <ascend-fw>/serve.sh"    --framework-name ascend-kb   --golden golden.json --out ascend_kb_result.json
python evaluate_framework.py --launch "bash <vllm-ascend>/serve.sh"  --framework-name vllm-ascend --out vllm_result.json

# 4) compare (with vLLM ratios)
python compare_results.py baseline_result.json ascend_kb_result.json \
    --reference vllm_result.json --min-ratio 0.5 --out comparison.json
```

## What I need from you to finish the setup

1. The **CANNLab Dev Space manual page** (or the `user@host:port` the VS Code
   Remote-SSH extension shows) — to confirm whether Path A alone is enough.
2. Whether the remote terminal sees the NPUs directly — paste the `npu-smi info`
   output from `remote_env_check.sh`, and note login vs compute node / container /
   `module load`.
3. Whether a **Qwen3-8B F16 GGUF** model and **vLLM-Ascend** are present or need
   installing, plus the **assigned NPU id(s)**.
4. For Path B only: host/port/user and a key path (never paste a password in chat).

## Security

- `remote.env`, keys (`*.pem`, `id_rsa*`, `id_ed25519*`) are gitignored here.
- Prefer an SSH key over a password; prefer `ssh-agent` so secrets stay out of
  files. Never paste credentials into committed files or command history you share.
