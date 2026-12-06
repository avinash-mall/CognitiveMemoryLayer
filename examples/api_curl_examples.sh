#!/usr/bin/env sh
# EXAMPLE_META: {"name":"api_curl_examples","kind":"shell","summary":"Direct curl examples for health, write, write_batch, consolidate_windowed, read (fast_mode), simulate, feedback, turn, forget, stats, and sessions.","requires_api":true,"requires_api_key":true,"requires_base_url":true,"requires_admin_key":false,"requires_embedded":false,"requires_openai":false,"requires_anthropic":false,"interactive":false,"timeout_sec":60}

set -eu

_CALLER_BASE_URL="${CML_BASE_URL:-}"
_CALLER_API_KEY="${CML_API_KEY:-}"

if [ -f ".env" ]; then
  tmp_env="$(mktemp)"
  trap 'rm -f "$tmp_env"' EXIT HUP INT TERM
  tr -d '\r' < .env > "$tmp_env"
  set -a
  . "$tmp_env"
  set +a
fi

if [ -n "${_CALLER_BASE_URL}" ]; then
  CML_BASE_URL="${_CALLER_BASE_URL}"
fi
if [ -n "${_CALLER_API_KEY}" ]; then
  CML_API_KEY="${_CALLER_API_KEY}"
fi

if [ -z "${CML_BASE_URL:-}" ]; then
  echo "Set CML_BASE_URL in the repo root .env before running this example."
  exit 1
fi

if [ -z "${CML_API_KEY:-}" ]; then
  echo "Set CML_API_KEY in the repo root .env before running this example."
  exit 1
fi

BASE_URL="${CML_BASE_URL%/}"
case "${BASE_URL}" in
  */api/v1) API_URL="${BASE_URL}" ;;
  *) API_URL="${BASE_URL}/api/v1" ;;
esac

echo "# Health Check"
curl -fsS "${API_URL}/health" -H "X-API-Key: ${CML_API_KEY}"
printf "\n\n"

echo "# Write Memory"
curl -fsS -X POST "${API_URL}/memory/write" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -d '{"content":"User likes tea and works in product engineering.","session_id":"curl-demo","context_tags":["preferences","career"]}'
printf "\n\n"

echo "# Batch Write Memories (/memory/write_batch)"
curl -fsS -X POST "${API_URL}/memory/write_batch" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -H "X-Eval-Mode: true" \
  -d '{"turns":[{"content":"Release pipeline transitioned from QA to production.","session_id":"curl-demo","memory_type":"state_transition","context_tags":["ops"]},{"content":"Gotcha: verify API key headers before calling admin endpoints.","session_id":"curl-demo","memory_type":"gotcha","context_tags":["ops","gotcha"]}]}'
printf "\n\n"

echo "# Windowed Micro-Sleep Consolidation (/memory/consolidate_windowed)"
curl -fsS -X POST "${API_URL}/memory/consolidate_windowed" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -d '{"session_id":"curl-demo"}'
printf "\n\n"

echo "# Read Memory (fast_mode packet)"
curl -fsS -X POST "${API_URL}/memory/read" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -d '{"query":"user preferences","max_results":5,"format":"packet","fast_mode":true}'
printf "\n\n"

echo "# Read Memory (llm_context)"
curl -fsS -X POST "${API_URL}/memory/read" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -d '{"query":"summarize the user","format":"llm_context"}'
printf "\n\n"

echo "# Counterfactual Preplay Simulation (/memory/simulate)"
curl -fsS -X POST "${API_URL}/memory/simulate" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -d '{"scenario":"Deploy without checking admin headers"}'
printf "\n\n"

echo "# Dopaminergic RPE Feedback (/memory/feedback)"
curl -fsS -X POST "${API_URL}/memory/feedback" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -d '{"outcome_reward":1.0,"query":"deployment checklist","preferred_steps":["Verify headers before deploy"],"session_id":"curl-demo"}'
printf "\n\n"

echo "# Process Turn"
curl -fsS -X POST "${API_URL}/memory/turn" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -d '{"user_message":"What drink do I prefer?","assistant_response":"You prefer tea and work in product engineering.","session_id":"curl-demo","max_context_tokens":500}'
printf "\n\n"

echo "# Forget Memory"
curl -fsS -X POST "${API_URL}/memory/forget" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -d '{"query":"tea","action":"archive"}'
printf "\n\n"

echo "# Memory Stats"
curl -fsS "${API_URL}/memory/stats" -H "X-API-Key: ${CML_API_KEY}"
printf "\n\n"

echo "# Create Session"
curl -fsS -X POST "${API_URL}/session/create" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CML_API_KEY}" \
  -d '{"ttl_hours":24}'
printf "\n"
