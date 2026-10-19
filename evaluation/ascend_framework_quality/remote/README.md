# Remote setup — run the Ascend E2E on the A3 / CANNLab host

This folder connects your local Windows box to the Ascend A3 (Atlas 900 A3 /
CANNLab) host so the end-to-end test can be generated and evaluated there.

Nothing here contains credentials — `remote.env` is gitignored.

## Prerequisites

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

1. **How to reach the node**: direct SSH by IP, SSH via a jump host, or VPN then SSH.
2. **Host / port / username**.
3. **Auth**: private-key path, or password (or a short-lived token/certificate).
4. Whether a **model** (Qwen3-8B F16 GGUF) and **vLLM-Ascend** are already present
   on the node, or need installing, and the **assigned NPU id(s)**.
5. Any CANNLab-specific quirks (login node vs compute node, module load, container).

## Security

- `remote.env`, keys (`*.pem`, `id_rsa*`, `id_ed25519*`) are gitignored here.
- Prefer an SSH key over a password; prefer `ssh-agent` so secrets stay out of
  files. Never paste credentials into committed files or command history you share.
