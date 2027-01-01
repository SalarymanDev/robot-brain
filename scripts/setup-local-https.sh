#!/usr/bin/env bash
# Generate a locally trusted HTTPS certificate for the docked phone PWA over your LAN.
# Mobile Safari & Chrome require HTTPS for camera, microphone, and IMU access on LAN IPs.
set -euo pipefail

if ! command -v mkcert >/dev/null 2>&1; then
  echo "mkcert not found. Install it first:"
  echo "  macOS:  brew install mkcert && mkcert -install"
  echo "  Linux:  https://github.com/FiloSottile/mkcert#installation"
  exit 1
fi

LAN_IP="${1:-$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || echo '127.0.0.1')}"
CERT_DIR="certs"
mkdir -p "$CERT_DIR"

mkcert -cert-file "$CERT_DIR/lan-cert.pem" -key-file "$CERT_DIR/lan-key.pem" \
  localhost 127.0.0.1 "::1" "$LAN_IP"

echo ""
echo "Certificates created in $CERT_DIR/ for localhost and $LAN_IP"
echo ""
echo "To trust on iPhone (one-time):"
echo "  1. AirDrop $(mkcert -CAROOT)/rootCA.pem to your iPhone and install the profile."
echo "  2. On iPhone: Settings -> General -> About -> Certificate Trust Settings -> enable mkcert."
echo ""
echo "Then start Robot Brain with HTTPS:"
echo "  uv run robot-brain run --ble --ssl-certfile $CERT_DIR/lan-cert.pem --ssl-keyfile $CERT_DIR/lan-key.pem"
echo "  Phone Face URL:      https://$LAN_IP:8000"
echo "  Desktop Inspector:   https://localhost:8000/inspector"
