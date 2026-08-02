#!/usr/bin/env bash
# End-to-end curl walkthrough: register -> login -> upload -> wait for ingestion -> chat.
# Usage: ./curl_walkthrough.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000/api/v1}"
EMAIL="demo-$(date +%s)@acme.com"
PASSWORD="SuperSecret123!"
SAMPLE_DOC="$(dirname "$0")/../sample_documents/acme_employee_handbook.pdf"

echo "==> Registering ${EMAIL}"
curl -s -X POST "${BASE_URL}/auth/register" \
  -H "Content-Type: application/json" \
  -d "{\"email\": \"${EMAIL}\", \"password\": \"${PASSWORD}\", \"full_name\": \"Demo User\"}" | python3 -m json.tool

echo "==> Logging in"
TOKEN=$(curl -s -X POST "${BASE_URL}/auth/login" \
  -H "Content-Type: application/json" \
  -d "{\"email\": \"${EMAIL}\", \"password\": \"${PASSWORD}\"}" | python3 -c "import sys, json; print(json.load(sys.stdin)['access_token'])")
echo "Access token acquired."

echo "==> Uploading ${SAMPLE_DOC}"
UPLOAD_RESPONSE=$(curl -s -X POST "${BASE_URL}/documents/upload" \
  -H "Authorization: Bearer ${TOKEN}" \
  -F "file=@${SAMPLE_DOC}")
echo "${UPLOAD_RESPONSE}" | python3 -m json.tool
DOCUMENT_ID=$(echo "${UPLOAD_RESPONSE}" | python3 -c "import sys, json; print(json.load(sys.stdin)['document_id'])")

echo "==> Waiting for ingestion to complete..."
for i in $(seq 1 30); do
  STATUS=$(curl -s "${BASE_URL}/documents/${DOCUMENT_ID}" -H "Authorization: Bearer ${TOKEN}" \
    | python3 -c "import sys, json; print(json.load(sys.stdin)['status'])")
  echo "  attempt ${i}: status=${STATUS}"
  if [ "${STATUS}" = "completed" ]; then
    break
  fi
  if [ "${STATUS}" = "failed" ]; then
    echo "Ingestion failed. Fetching error detail:"
    curl -s "${BASE_URL}/documents/${DOCUMENT_ID}" -H "Authorization: Bearer ${TOKEN}" | python3 -m json.tool
    exit 1
  fi
  sleep 2
done

echo "==> Asking a grounded question"
curl -s -X POST "${BASE_URL}/chat" \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"message": "How many days of PTO do employees accrue per month?", "stream": false}' | python3 -m json.tool

echo "==> Streaming a follow-up question (raw SSE output)"
curl -N -s -X POST "${BASE_URL}/chat/stream" \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"message": "Summarize the remote work policy.", "stream": true}'

echo
echo "==> Done."
