# mcp-plugin-judge

1-click Cloudflare Workers plugin for [mcp-core](https://github.com/mdesenfants/mcp-core): Workers AI calibrated judgment (`clef-flash`, `clef-2`, `clef-omni`), inbox triage, swap-debiased Condorcet/beatpath list ranking, `@cf/baai/bge-reranker-base` cross-encoder reranking, and D1 calibration/telemetry logging.

[![Deploy to Cloudflare](https://deploy.workers.cloudflare.com/button)](https://deploy.workers.cloudflare.com/?url=https://github.com/mdesenfants/mcp-plugin-judge)

## MCP Tools

- `judge_evaluate` — Evaluate typed `noul` (yes/no), `choice` (enum), or `score` (rubric) questions with 3-band confidence verdicts (`auto_act >= 0.85`, `confirm >= 0.45`, `skip < 0.45`), plus `feedback`, `stats`, and `telemetry`
- `judge_triage` — Classify raw inbox text/JSON/photos into destination (`memory`, `plane`, `inventory`, `calendar_later`, `ignore`), owner, priority, and urgency
- `judge_rank` — Pairwise swap-debiased ranking (2–20 items, 1–8 criteria) with cycle-safe beatpath aggregation, cycle detection, and near-tie flags

## Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `POST /mcp` | MCP JSON-RPC 2.0 endpoint |
| `GET /judge/view` | Hosted HTML dashboard for decisions, overrides, and tool telemetry |
| `POST /internal/rerank` | Cross-encoder rerank endpoint for `mcp-plugin-memory` and `mcp-plugin-plane` (`JUDGE_URL`) |
| `POST /internal/decide` | Typed decision endpoint for `mcp-plugin-memory` auto-triage & dedup |
| `GET /.well-known/mcp-plugin.json` | Auto-discovery manifest for `mcp-core` |
| `POST /register` | Explicitly register with `CORE_ROUTER_URL` |
