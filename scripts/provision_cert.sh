#!/usr/bin/env bash
#
# Provision a new IoT Thing + certificate for a team device.
#
# Usage: ./provision_cert.sh <thing-name>
# Example: ./provision_cert.sh hybrid-netaji-01
#
# Output: ./certs/<thing-name>/ containing:
#   - certificate.pem.crt
#   - private.pem.key
#   - public.pem.key
#   - AmazonRootCA1.pem
#   - README.txt (which endpoint + policy is attached)
#
# Prerequisites: AWS CLI configured with Learner Lab credentials,
# team policy "ecg-team-device-policy" already exists.

set -euo pipefail

THING_NAME="${1:-}"
POLICY_NAME="ecg-team-device-policy"
OUTPUT_DIR="./certs/${THING_NAME}"
REGION="us-east-1"

if [[ -z "$THING_NAME" ]]; then
  echo "Usage: $0 <thing-name>"
  echo "Example: $0 hybrid-netaji-01"
  exit 1
fi

if [[ -d "$OUTPUT_DIR" ]]; then
  echo "ERROR: $OUTPUT_DIR already exists. Refusing to overwrite existing certs."
  echo "If you want to rotate, delete the directory first and revoke the old cert in the console."
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "==> Creating Thing: $THING_NAME"
aws iot create-thing --thing-name "$THING_NAME" --region "$REGION" > /dev/null

echo "==> Creating certificate and keys"
CERT_OUTPUT=$(aws iot create-keys-and-certificate \
  --set-as-active \
  --region "$REGION" \
  --certificate-pem-outfile "${OUTPUT_DIR}/certificate.pem.crt" \
  --public-key-outfile "${OUTPUT_DIR}/public.pem.key" \
  --private-key-outfile "${OUTPUT_DIR}/private.pem.key")

CERT_ARN=$(echo "$CERT_OUTPUT" | python3 -c "import sys,json; print(json.load(sys.stdin)['certificateArn'])")
echo "    Certificate ARN: $CERT_ARN"

echo "==> Attaching policy: $POLICY_NAME"
aws iot attach-policy \
  --policy-name "$POLICY_NAME" \
  --target "$CERT_ARN" \
  --region "$REGION"

echo "==> Attaching certificate to Thing"
aws iot attach-thing-principal \
  --thing-name "$THING_NAME" \
  --principal "$CERT_ARN" \
  --region "$REGION"

echo "==> Downloading Amazon Root CA"
curl -s -o "${OUTPUT_DIR}/AmazonRootCA1.pem" \
  https://www.amazontrust.com/repository/AmazonRootCA1.pem

ENDPOINT=$(aws iot describe-endpoint \
  --endpoint-type iot:Data-ATS \
  --region "$REGION" \
  --query 'endpointAddress' \
  --output text)

cat > "${OUTPUT_DIR}/README.txt" <<EOF
Thing name:   $THING_NAME
Region:       $REGION
Endpoint:     $ENDPOINT
Policy:       $POLICY_NAME
Certificate:  $CERT_ARN
Created:      $(date -u +"%Y-%m-%dT%H:%M:%SZ")

Files in this bundle:
  certificate.pem.crt   -- device certificate (public)
  private.pem.key       -- device private key (SECRET — never commit, email, or Slack)
  public.pem.key        -- public key (not used at runtime but don't lose it)
  AmazonRootCA1.pem     -- root CA for verifying the AWS endpoint

Usage in Python (awsiotsdk):
  ENDPOINT     = "$ENDPOINT"
  CERT_PATH    = ".../certificate.pem.crt"
  KEY_PATH     = ".../private.pem.key"
  ROOT_CA_PATH = ".../AmazonRootCA1.pem"
  CLIENT_ID    = "$THING_NAME"

Topics allowed:
  Publish:   ecg/windows/*, ecg/results/*
  Subscribe: ecg/windows/*, ecg/results/*
EOF

echo ""
echo "==> Done!"
echo "    Certs written to: $OUTPUT_DIR"
echo "    Send the contents of that directory to the teammate via Signal."
echo "    DO NOT commit certs/ to git."