#!/usr/bin/env bash
# Provision an Ubuntu 24.04 LTS x86_64 GCP VM for Google PLE Harbor evaluations.
# Recommended machine: e2-standard-8 (8 vCPU, 32 GB RAM, 200 GB SSD) or
# n2-standard-16 (16 vCPU, 64 GB RAM, 250 GB SSD for 2-3 parallel tasks).
set -euo pipefail

echo "=== [1/6] Checking architecture & disk ==="
ARCH="$(uname -m)"
if [[ "$ARCH" != "x86_64" ]]; then
  echo "WARNING: Expected x86_64 (linux/amd64), got $ARCH"
fi
df -h /

echo "=== [2/6] Installing system tools & Docker Engine ==="
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl git tmux jq python3 python3-pip

if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
  echo "Docker installed. If permission errors appear below, log out and SSH back in."
fi

echo "=== [3/6] Installing uv & Harbor 0.20.0 (with websockets) ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv tool install --force harbor==0.20.0 --with websockets

echo "=== [4/6] Cloning google-research/ple ==="
mkdir -p "$HOME/ple-competition"
cd "$HOME/ple-competition"
if [[ ! -d ple ]]; then
  git clone https://github.com/google-research/ple.git
else
  git -C ple pull --ff-only
fi

echo "=== [5/6] Checking gcloud authentication ==="
if command -v gcloud >/dev/null 2>&1; then
  gcloud --version | head -n 1
else
  echo "gcloud CLI not found; install Google Cloud SDK if running Vertex AI proxy here."
fi

echo "=== [6/6] Next manual steps on this VM ==="
cat <<'EOF'
1. Authenticate GCP Application Default Credentials (for Vertex AI proxy):
     gcloud auth application-default login

2. Create ~/ple-competition/ple/local.env (gitignored):
     cat > ~/ple-competition/ple/local.env <<'ENV'
     MODEL_PROXY_URL=http://localhost:4000
     MODEL_PROXY_KEY=<generate with: openssl rand -hex 24>
     HF_TOKEN=<your huggingface read token>
     ENV

3. Start the Vertex AI model proxy in a tmux window (binds 0.0.0.0:4000 for Docker):
     export VERTEXAI_PROJECT=<your-gcp-project-id>
     export MODEL_PROXY_KEY=<same key from local.env>
     tmux new -d -s ple-proxy "cd ~/ple-competition/ple && kit/model_proxy/start.sh"

4. Clone or sync pe-gate-harness into ~/ple-competition/pe-gate-harness, then run:
     cd ~/ple-competition/ple
     uv run python -m kit check ../pe-gate-harness --env-file local.env
EOF
