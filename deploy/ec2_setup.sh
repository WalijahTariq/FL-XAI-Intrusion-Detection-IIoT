#!/usr/bin/env bash
# One-time setup + deploy on a fresh Ubuntu 24.04 AWS EC2 instance.
#   curl -fsSL https://raw.githubusercontent.com/WalijahTariq/FL-XAI-Intrusion-Detection-IIoT/main/deploy/ec2_setup.sh | bash
# Re-running it pulls the latest code and restarts the stack (safe to repeat).
set -euo pipefail

REPO="${REPO:-https://github.com/WalijahTariq/FL-XAI-Intrusion-Detection-IIoT.git}"
DIR="$HOME/FL-XAI-Intrusion-Detection-IIoT"

echo "==> 1/5 Docker Engine + Compose plugin"
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi
sudo docker --version
sudo docker compose version

echo "==> 2/5 Swap (small instances need it to build the Next.js frontend)"
MEM_MB=$(free -m | awk '/^Mem:/{print $2}')
if [ "$MEM_MB" -lt 3000 ] && ! sudo swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi
free -m | awk '/^Mem:|^Swap:/'

echo "==> 3/5 Code"
if [ -d "$DIR/.git" ]; then git -C "$DIR" pull --ff-only; else git clone "$REPO" "$DIR"; fi
cd "$DIR"

echo "==> 4/5 .env for this instance's public IP"
IMDS_TOKEN=$(curl -fsS -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
PUBLIC_IP=$(curl -fsS -H "X-aws-ec2-metadata-token: $IMDS_TOKEN" http://169.254.169.254/latest/meta-data/public-ipv4)
cp .env.example .env
sed -i \
  -e "s#^FRONTEND_PORT=.*#FRONTEND_PORT=80#" \
  -e "s#^BACKEND_PORT=.*#BACKEND_PORT=8000#" \
  -e "s#^PUBLIC_API_URL=.*#PUBLIC_API_URL=http://$PUBLIC_IP:8000#" \
  -e "s#^CORS_ORIGINS=.*#CORS_ORIGINS=http://$PUBLIC_IP#" \
  .env
grep -E '^(APP_VERSION|FRONTEND_PORT|BACKEND_PORT|PUBLIC_API_URL|CORS_ORIGINS)=' .env

echo "==> 5/5 Build and start (first build takes several minutes on a small instance)"
sudo docker compose up -d --build --wait --wait-timeout 900
sudo docker compose ps

echo
echo "Live:"
echo "  Website   http://$PUBLIC_IP/"
echo "  PHP API   http://$PUBLIC_IP:8000/api/health"
