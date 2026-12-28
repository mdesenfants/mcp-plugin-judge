# mcp-plugin-judge

1-click Cloudflare Workers plugin for [mcp-core](https://github.com/mdesenfants/mcp-core): Workers AI calibrated judgment (`clef-flash`, `clef-2`, `clef-omni`), inbox triage, swap-debiased Condorcet/beatpath list ranking, `@cf/baai/bge-reranker-base` cross-encoder reranking, and D1 calibration/telemetry logging.

[![Deploy to Cloudflare](https://deploy.workers.cloudflare.com/button)](https://deploy.workers.cloudflare.com/?url=https://github.com/mdesenfants/mcp-plugin-judge)

## Why It Exists (LLM Guardrail)

Free-form model ratings suffer from positional bias, uncalibrated confidence, and flat inbox dumps. This plugin adds 3-band probability gates, swap-debiased ranking, and telemetry.

## MCP Tools & Examples

- `judge_triage` — `{"input":"Leaky kitchen faucet needs washer"}`
- `judge_evaluate` — `{"state":"PR diff...","questions":{"safe":{"type":"noul","instructions":"Safe to merge?"}}}`
- `judge_rank` — `{"items":["Option A","Option B","Option C"],"criteria":"Maintainability and low risk"}`

## Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `POST /mcp` | MCP JSON-RPC 2.0 endpoint |
| `GET /judge/view` | Hosted HTML dashboard for decisions, overrides, and tool telemetry |
| `POST /internal/rerank` | Cross-encoder rerank endpoint for `mcp-plugin-memory` and `mcp-plugin-plane` (`JUDGE_URL`) |
| `POST /internal/decide` | Typed decision endpoint for `mcp-plugin-memory` auto-triage & dedup |
| `GET /.well-known/mcp-plugin.json` | Auto-discovery manifest for `mcp-core` |
| `POST /register` | Explicitly register with `CORE_ROUTER_URL` |
