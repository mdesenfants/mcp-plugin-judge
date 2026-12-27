// ============================================================================
// Feature Worker: mcp-plugin-judge (v1.2.0)
// Public surface: judge_triage, judge_evaluate, judge_rank
//
// Capabilities:
//   - Typed classification, rubric scoring & inbox triage
//   - Pairwise swap-debiased list ranking with cycle-safe beatpath aggregation
//   - Cross-encoder reranking (@cf/baai/bge-reranker-base) via /internal/rerank
//   - D1 calibration log & tool-usage telemetry (CLEF_DB)
//   - 3-Band Confidence Policy: >= 0.85 auto_act | 0.45..0.84 confirm | < 0.45 skip
// ============================================================================

const SERVICE_INFO = { name: "mcp-plugin-judge", public_surface: "judge", version: "1.2.0" };
const MODEL_MAP = {
  "clef-flash": "@cf/cloudflare/clef-flash",
  "clef-2": "@cf/cloudflare/clef-2",
  "clef-omni": "@cf/cloudflare/clef-omni",
};
const RERANK_MODEL = "@cf/baai/bge-reranker-base";
const BAND_AUTO = 0.85;
const BAND_CONFIRM = 0.45;
const MAX_QUESTIONS_PER_CALL = 64;
const MAX_RANK_ITEMS = 20;
const MAX_RANK_QUESTIONS = 384;

const esc = (s = "") => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const r4 = (v) => (Number.isFinite(v) ? Number(v.toFixed(4)) : null);
const slugifyId = (s, fallback) => {
  const base = String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 32);
  return base || fallback;
};

function resolveModel(name, hasImages = false) {
  const key = String(name || (hasImages ? "clef-2" : "clef-flash")).toLowerCase().trim();
  const mapped = MODEL_MAP[key];
  if (!mapped) throw new Error("Unsupported decision model: '" + key + "'. Use clef-flash, clef-2, or clef-omni.");
  return { selector: key, modelId: mapped };
}

function answerTopProb(ans) {
  if (!ans || typeof ans !== "object") return null;
  if (ans.type === "noul" && typeof ans.noul === "number") return ans.noul;
  if (ans.type === "choice" && ans.probabilities && ans.choice && typeof ans.probabilities[ans.choice] === "number") {
    return ans.probabilities[ans.choice];
  }
  if (ans.probabilities && typeof ans.probabilities === "object") {
    const vals = Object.values(ans.probabilities).filter((v) => typeof v === "number");
    if (vals.length) return Math.max(...vals);
  }
  if (typeof ans.confidence === "number") return ans.confidence;
  return null;
}

function classifyBand(prob) {
  if (typeof prob !== "number" || !Number.isFinite(prob)) return "confirm";
  if (prob >= BAND_AUTO) return "auto_act";
  if (prob >= BAND_CONFIRM) return "confirm";
  return "skip";
}

function summarizeDecision(answers, primaryKey) {
  const keys = Object.keys(answers || {});
  if (!keys.length) return { primary_key: null, top_probability: null, band: "confirm" };
  const key = primaryKey && answers[primaryKey] ? primaryKey : keys[0];
  const prob = answerTopProb(answers[key]);
  return { primary_key: key, top_probability: r4(prob), band: classifyBand(prob) };
}

async function runDecision(env, { workflow = "judge_evaluate", model, state, images, questions, primary_question, log = true }) {
  if (state === undefined || state === null || String(state).trim() === "") {
    throw new Error("Missing required parameter: state (text or JSON object).");
  }
  if (!questions || typeof questions !== "object" || Object.keys(questions).length === 0) {
    throw new Error("Missing required parameter: questions (object mapping question_name -> { type, instructions, criteria? }).");
  }
  const qKeys = Object.keys(questions);
  if (qKeys.length > MAX_QUESTIONS_PER_CALL) throw new Error("At most " + MAX_QUESTIONS_PER_CALL + " questions allowed per call.");

  const stateStr = typeof state === "string" ? state.slice(0, 24000) : JSON.stringify(state).slice(0, 24000);
  const imgList = Array.isArray(images) ? images.slice(0, 32) : [];
  const { selector, modelId } = resolveModel(model, imgList.length > 0);

  const payload = {
    model: selector,
    state: stateStr,
    questions,
    ...(imgList.length ? { images: imgList } : {}),
  };

  const resp = await env.AI.run(modelId, payload);
  const answers = resp?.answers || {};
  const summary = summarizeDecision(answers, primary_question);
  const decisionId = crypto.randomUUID();
  const now = new Date().toISOString();

  if (log && env.CLEF_DB) {
    try {
      await env.CLEF_DB.prepare(
        "INSERT INTO clef_decisions (id, workflow, model, input_preview, questions_json, answers_json, top_confidence, band, created_at) " +
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
      ).bind(
        decisionId,
        String(workflow).slice(0, 64),
        selector,
        stateStr.slice(0, 240),
        JSON.stringify(qKeys),
        JSON.stringify(answers).slice(0, 8000),
        summary.top_probability,
        summary.band,
        now
      ).run();
    } catch {}
  }

  return {
    decision_id: decisionId,
    workflow,
    model: selector,
    policy: {
      band: summary.band,
      primary_question: summary.primary_key,
      top_probability: summary.top_probability,
      thresholds: { auto_act: BAND_AUTO, confirm: BAND_CONFIRM },
    },
    answers,
    usage: resp?.usage || null,
  };
}

async function runRerank(env, { query, items, top_k }) {
  if (!query || !Array.isArray(items) || items.length === 0) {
    return { model: RERANK_MODEL, scores: [] };
  }
  const capped = items.slice(0, 30);
  const contexts = capped.map((it) => ({
    text: String(typeof it === "string" ? it : (it.text || "")).slice(0, 1500),
  }));
  const k = top_k ? Math.min(capped.length, Math.max(1, Math.floor(Number(top_k)))) : capped.length;
  const raw = await env.AI.run(RERANK_MODEL, {
    query: String(query).slice(0, 1000),
    contexts,
    top_k: k,
  });
  const rows = Array.isArray(raw?.response) ? raw.response : [];
  const scores = rows
    .map((r) => {
      const idx = Number(r.id);
      const item = capped[idx];
      return {
        index: idx,
        id: item && typeof item === "object" ? item.id : String(idx),
        score: r4(Number(r.score)),
      };
    })
    .filter((s) => Number.isFinite(s.score))
    .sort((a, b) => b.score - a.score);

  return { model: RERANK_MODEL, returned: scores.length, scores };
}

async function runRecover(env, { tool_name, args, error_message, catalog }) {
  if (!Array.isArray(catalog) || catalog.length === 0) return null;
  const criteria = {};
  for (const item of catalog.slice(0, 25)) {
    if (item?.name) criteria[item.name] = String(item.summary || item.name).slice(0, 140);
  }
  criteria.keep_same_tool = "The caller already chose the right tool and only needs to fix missing or invalid parameters.";

  const state = JSON.stringify({
    failed_tool: tool_name,
    provided_arguments: args || {},
    error: String(error_message || "").slice(0, 400),
  });

  const res = await runDecision(env, {
    workflow: "router_recovery",
    model: "clef-flash",
    state,
    primary_question: "best_tool",
    questions: {
      best_tool: {
        type: "choice",
        instructions: "Which MCP tool should be called to fulfill this failed request, or keep_same_tool if only arguments need fixing?",
        criteria,
      },
      arg_fix_only: {
        type: "noul",
        instructions: "Is this error just a missing/invalid argument on the right tool rather than picking the wrong tool?",
      },
    },
    log: true,
  });

  const choiceAns = res.answers?.best_tool || {};
  const chosen = choiceAns.choice || "keep_same_tool";
  const prob = answerTopProb(choiceAns);
  return {
    decision_id: res.decision_id,
    suggested_tool: chosen === "keep_same_tool" ? tool_name : chosen,
    switch_tool: chosen !== "keep_same_tool" && chosen !== tool_name,
    probability: r4(prob),
    band: classifyBand(prob),
    arg_fix_only_prob: r4(res.answers?.arg_fix_only?.noul),
  };
}

async function recordTelemetry(env, { tool_name, is_error = false }) {
  if (!tool_name || !env.CLEF_DB) return { recorded: false };
  const now = new Date().toISOString();
  const errInc = is_error ? 1 : 0;
  await env.CLEF_DB.prepare(
    "INSERT INTO tool_telemetry (tool_name, call_count, error_count, last_called_at) VALUES (?, 1, ?, ?) " +
    "ON CONFLICT(tool_name) DO UPDATE SET call_count = call_count + 1, error_count = error_count + excluded.error_count, last_called_at = excluded.last_called_at"
  ).bind(String(tool_name).slice(0, 80), errInc, now).run();
  return { recorded: true, tool_name, is_error: Boolean(is_error) };
}

async function getTelemetryRanks(env) {
  if (!env.CLEF_DB) return [];
  return (await env.CLEF_DB.prepare(
    "SELECT tool_name, call_count, error_count, last_called_at FROM tool_telemetry ORDER BY call_count DESC, last_called_at DESC LIMIT 100"
  ).all()).results || [];
}

async function handleEvaluateTool(env, args, originUrl) {
  const mode = String(args.mode || "decide").toLowerCase();

  if (mode === "decide") {
    const result = await runDecision(env, {
      workflow: args.workflow || "judge_evaluate",
      model: args.model,
      state: args.state,
      images: args.images,
      questions: args.questions,
      primary_question: args.primary_question,
      log: args.log !== false,
    });
    return { ...result, view_url: originUrl + "/judge/view" };
  }

  if (mode === "feedback") {
    if (!args.decision_id || !args.override_label) {
      throw new Error("feedback requires decision_id and override_label.");
    }
    const r = await env.CLEF_DB.prepare(
      "UPDATE clef_decisions SET override_label = ?, override_note = ? WHERE id = ?"
    ).bind(String(args.override_label).slice(0, 120), String(args.override_note || "").slice(0, 300), String(args.decision_id)).run();
    return {
      status: r.meta?.changes ? "recorded" : "not_found",
      decision_id: args.decision_id,
      override_label: args.override_label,
      view_url: originUrl + "/judge/view",
    };
  }

  if (mode === "telemetry") {
    const ranks = await getTelemetryRanks(env);
    return { mode: "telemetry", tracked_tools: ranks.length, ranks, view_url: originUrl + "/judge/view" };
  }

  if (mode === "stats") {
    const limit = Math.min(50, Math.max(1, Math.floor(Number(args.limit) || 15)));
    const [totals, byBand, byWf, recent] = await Promise.all([
      env.CLEF_DB.prepare("SELECT COUNT(*) as total, SUM(CASE WHEN override_label IS NOT NULL THEN 1 ELSE 0 END) as overrides FROM clef_decisions").first(),
      env.CLEF_DB.prepare("SELECT band, COUNT(*) as count FROM clef_decisions GROUP BY band").all(),
      env.CLEF_DB.prepare("SELECT workflow, COUNT(*) as count, ROUND(AVG(top_confidence), 4) as avg_prob FROM clef_decisions GROUP BY workflow ORDER BY count DESC").all(),
      env.CLEF_DB.prepare("SELECT id, workflow, model, input_preview, top_confidence, band, override_label, created_at FROM clef_decisions ORDER BY created_at DESC LIMIT ?").bind(limit).all(),
    ]);
    const total = totals?.total || 0;
    const overrides = totals?.overrides || 0;
    return {
      mode: "stats",
      total_decisions: total,
      overrides,
      override_rate: total ? r4(overrides / total) : 0,
      by_band: byBand.results || [],
      by_workflow: byWf.results || [],
      recent: recent.results || [],
      view_url: originUrl + "/judge/view",
    };
  }

  throw new Error("Unknown judge_evaluate mode: " + mode);
}

async function handleTriageTool(env, args, originUrl) {
  if (!args?.input && (!Array.isArray(args?.images) || args.images.length === 0)) {
    throw new Error("judge_triage requires input text/JSON and/or images.");
  }
  const hasImages = Array.isArray(args.images) && args.images.length > 0;
  const state = typeof args.input === "string"
    ? args.input
    : JSON.stringify(args.input || "Inspect attached image(s).");

  const questions = {
    destination: {
      type: "choice",
      instructions: "Which system should own this inbox item?",
      criteria: {
        memory: "Reference fact, procedure, contact, warranty, spec, or reusable note for shared memory",
        plane: "Actionable chore, repair, project task, errand, or follow-up item to track until done",
        inventory: "Consumable stock change, supply quantity update, or restock alert",
        calendar_later: "Time-bound event, appointment, activity, or date to put on a calendar",
        ignore: "Promotional spam, noise, or already-resolved chatter that needs no storage",
      },
    },
    actionable: {
      type: "noul",
      instructions: "Does this require someone to take a concrete action?",
    },
    owner: {
      type: "choice",
      instructions: "What is the primary ownership scope?",
      criteria: {
        shared: "Shared household or team responsibility",
        personal: "Personal item",
        work: "Work or professional item",
      },
    },
    priority: {
      type: "choice",
      instructions: "What task priority level fits best?",
      criteria: {
        urgent: "Safety, active breakage, or due today",
        high: "Important deadline this week or blocking operations",
        medium: "Routine chore or planned project work",
        low: "Someday/nice-to-have improvement",
        none: "Pure reference note or non-actionable item",
      },
    },
    urgency: {
      type: "score",
      instructions: "How time-sensitive is this item?",
      criteria: ["No rush", "This week", "Soon (24-48h)", "Immediate"],
    },
  };

  const res = await runDecision(env, {
    workflow: "inbox_triage",
    model: args.model || (hasImages ? "clef-2" : "clef-flash"),
    state,
    images: args.images,
    questions,
    primary_question: "destination",
    log: true,
  });

  const dest = res.answers?.destination?.choice || "memory";
  const owner = res.answers?.owner?.choice || "shared";
  const priority = res.answers?.priority?.choice || "medium";
  const nextToolMap = {
    memory: { tool: "memory_upsert", hint: "Search memory_search(mode='semantic') first, then memory_upsert or memory_patch with owner='" + owner + "'." },
    plane: { tool: "plane_issue", hint: "Create in Plane via plane_issue(mode='create', priority='" + priority + "')." },
    inventory: { tool: "sim_inventory", hint: "Update stock via sim_inventory(mode='adjust'|'upsert')." },
    calendar_later: { tool: "memory_upsert", hint: "Capture event date/details or save a temporary reminder note." },
    ignore: { tool: null, hint: "No storage action needed." },
  };

  return {
    decision_id: res.decision_id,
    model: res.model,
    policy: res.policy,
    routing: {
      destination: dest,
      owner,
      priority,
      actionable_prob: r4(res.answers?.actionable?.noul),
      urgency_score: r4(res.answers?.urgency?.score),
      next_step: nextToolMap[dest] || nextToolMap.memory,
    },
    answers: res.answers,
    usage: res.usage,
    view_url: originUrl + "/judge/view",
  };
}

function normalizeRankItems(rawItems) {
  if (!Array.isArray(rawItems)) throw new Error("judge_rank requires items (array of 2 to " + MAX_RANK_ITEMS + " items).");
  if (rawItems.length < 2) throw new Error("judge_rank requires at least 2 items.");
  if (rawItems.length > MAX_RANK_ITEMS) throw new Error("judge_rank supports at most " + MAX_RANK_ITEMS + " items per call.");
  const seen = new Set();
  return rawItems.map((raw, idx) => {
    let id, label, detail = "";
    if (typeof raw === "string") {
      label = raw.trim().slice(0, 160) || ("Item " + (idx + 1));
      id = slugifyId(label, "item_" + (idx + 1));
    } else if (raw && typeof raw === "object") {
      label = String(raw.label ?? raw.title ?? raw.name ?? raw.id ?? ("Item " + (idx + 1))).trim().slice(0, 160);
      detail = String(raw.detail ?? raw.description ?? raw.content ?? "").trim().slice(0, 500);
      id = slugifyId(raw.id ?? label, "item_" + (idx + 1));
    } else {
      label = String(raw ?? ("Item " + (idx + 1))).slice(0, 160);
      id = "item_" + (idx + 1);
    }
    let uniqueId = id;
    let suffix = 2;
    while (seen.has(uniqueId)) { uniqueId = id + "_" + suffix++; }
    seen.add(uniqueId);
    return { idx, id: uniqueId, label, detail };
  });
}

function normalizeCriteria(rawCriteria) {
  if (typeof rawCriteria === "string" && rawCriteria.trim()) {
    return [{ idx: 0, name: "overall", weight: 1, instructions: rawCriteria.trim().slice(0, 500) }];
  }
  if (Array.isArray(rawCriteria) && rawCriteria.length > 0) {
    if (rawCriteria.length > 8) throw new Error("judge_rank supports at most 8 criteria.");
    const parsed = rawCriteria.map((c, idx) => {
      if (typeof c === "string") {
        return { idx, name: slugifyId(c, "criterion_" + (idx + 1)), weight: 1, instructions: c.trim().slice(0, 500) };
      }
      const w = Number(c?.weight ?? 1);
      if (!Number.isFinite(w) || w <= 0) throw new Error("Each criterion weight must be a positive number.");
      const instructions = String(c?.instructions ?? c?.description ?? c?.name ?? "").trim().slice(0, 500);
      if (!instructions) throw new Error("Criterion " + (idx + 1) + " is missing instructions.");
      return { idx, name: String(c?.name || ("criterion_" + (idx + 1))).trim().slice(0, 64), weight: w, instructions };
    });
    const wSum = parsed.reduce((acc, c) => acc + c.weight, 0);
    return parsed.map((c) => ({ ...c, weight: c.weight / wSum }));
  }
  throw new Error("judge_rank requires criteria (a rubric string or non-empty array of { name, weight?, instructions }).");
}

function computeCondorcetOrdering(items, winProb) {
  const n = items.length;
  const d = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i !== j && winProb[i][j] > winProb[j][i]) d[i][j] = winProb[i][j];
    }
  }
  const p = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i !== j && d[i][j] > d[j][i]) p[i][j] = d[i][j];
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      for (let k = 0; k < n; k++) {
        if (i === k || j === k) continue;
        p[j][k] = Math.max(p[j][k], Math.min(p[j][i], p[i][k]));
      }
    }
  }

  const stats = items.map((it, i) => {
    let beatpathWins = 0, pairwiseWins = 0, probSum = 0;
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      if (p[i][j] > p[j][i]) beatpathWins++;
      if (winProb[i][j] > 0.5) pairwiseWins++;
      probSum += winProb[i][j];
    }
    return { idx: i, id: it.id, label: it.label, beatpath_wins: beatpathWins, pairwise_wins: pairwiseWins, avg_win_prob: probSum / (n - 1) };
  });

  stats.sort((a, b) => {
    if (b.beatpath_wins !== a.beatpath_wins) return b.beatpath_wins - a.beatpath_wins;
    if (b.pairwise_wins !== a.pairwise_wins) return b.pairwise_wins - a.pairwise_wins;
    if (b.avg_win_prob !== a.avg_win_prob) return b.avg_win_prob - a.avg_win_prob;
    return a.idx - b.idx;
  });

  const ranked = stats.map((s, pos) => {
    const next = stats[pos + 1];
    return {
      rank: pos + 1,
      id: s.id,
      label: s.label,
      beatpath_wins: s.beatpath_wins,
      pairwise_wins: s.pairwise_wins,
      avg_win_prob: r4(s.avg_win_prob),
      margin_over_next: next ? r4(winProb[s.idx][next.idx] - 0.5) : null,
    };
  });

  const unanimousWinner = stats.find((s) => s.pairwise_wins === n - 1) || null;
  const lowestCandidate = stats.find((s) => {
    for (let j = 0; j < n; j++) if (j !== s.idx && winProb[s.idx][j] >= 0.5) return false;
    return true;
  }) || null;

  const reach = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (__, j) => i === j || winProb[i][j] >= 0.5));
  for (let k = 0; k < n; k++) for (let i = 0; i < n; i++) if (reach[i][k]) for (let j = 0; j < n; j++) if (reach[k][j]) reach[i][j] = true;
  const smithSet = [];
  for (let i = 0; i < n; i++) if (reach[i].every(Boolean)) smithSet.push(items[i].id);

  const cycles = [];
  for (let a = 0; a < n && cycles.length < 5; a++) {
    for (let b = a + 1; b < n && cycles.length < 5; b++) {
      for (let c = a + 1; c < n && cycles.length < 5; c++) {
        if (b !== c && winProb[a][b] > 0.5 && winProb[b][c] > 0.5 && winProb[c][a] > 0.5) {
          cycles.push([items[a].id, items[b].id, items[c].id]);
        }
      }
    }
  }

  const nearTies = [];
  for (let pos = 0; pos < stats.length - 1; pos++) {
    const a = stats[pos], b = stats[pos + 1];
    const pAB = winProb[a.idx][b.idx];
    if (Math.max(pAB, 1 - pAB) < 0.65) {
      nearTies.push({ higher: a.id, lower: b.id, win_prob: r4(pAB), rank_pair: [pos + 1, pos + 2] });
    }
  }

  return {
    ranked,
    unanimousWinner: unanimousWinner ? { id: unanimousWinner.id, label: unanimousWinner.label } : null,
    lowestItem: lowestCandidate ? { id: lowestCandidate.id, label: lowestCandidate.label } : null,
    hasCycle: cycles.length > 0,
    tiedTopSet: smithSet,
    cycles,
    nearTies,
  };
}

async function handleRankTool(env, args, originUrl) {
  const items = normalizeRankItems(args?.items);
  const criteria = normalizeCriteria(args?.criteria);
  const context = args?.context ? String(args.context).trim().slice(0, 2000) : "";
  const { selector, modelId } = resolveModel(args?.model, false);
  const n = items.length;
  const pairCount = (n * (n - 1)) / 2;
  const fullSwapFitsSingleCall = pairCount * criteria.length * 2 <= MAX_QUESTIONS_PER_CALL;
  const mitigateBias = args?.mitigate_bias !== undefined ? Boolean(args.mitigate_bias) : fullSwapFitsSingleCall;

  const questionSpecs = [];
  for (let c = 0; c < criteria.length; c++) {
    const crit = criteria[c];
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const itemI = items[i], itemJ = items[j];
        const makeOpt = (it) => (it.detail ? it.label + " - " + it.detail.slice(0, n > 10 ? 80 : 120) : it.label);
        if (mitigateBias) {
          questionSpecs.push({
            key: "p_" + i + "_" + j + "_" + c + "_f", i, j, c, swapped: false,
            def: { type: "choice", instructions: "Criterion (" + crit.name + "): " + crit.instructions + " Between a and b, which ranks HIGHER?", criteria: { a: makeOpt(itemI), b: makeOpt(itemJ) } },
          });
          questionSpecs.push({
            key: "p_" + i + "_" + j + "_" + c + "_r", i, j, c, swapped: true,
            def: { type: "choice", instructions: "Criterion (" + crit.name + "): " + crit.instructions + " Between a and b, which ranks HIGHER?", criteria: { a: makeOpt(itemJ), b: makeOpt(itemI) } },
          });
        } else {
          const swapped = (i + j + c) % 2 === 1;
          const first = swapped ? itemJ : itemI, second = swapped ? itemI : itemJ;
          questionSpecs.push({
            key: "p_" + i + "_" + j + "_" + c + (swapped ? "_r" : "_f"), i, j, c, swapped,
            def: { type: "choice", instructions: "Criterion (" + crit.name + "): " + crit.instructions + " Between a and b, which ranks HIGHER?", criteria: { a: makeOpt(first), b: makeOpt(second) } },
          });
        }
      }
    }
  }

  if (questionSpecs.length > MAX_RANK_QUESTIONS) {
    throw new Error("Comparison count (" + questionSpecs.length + ") exceeds limit (" + MAX_RANK_QUESTIONS + "). Reduce items, criteria, or set mitigate_bias=false.");
  }

  const statePayload = JSON.stringify({
    ...(context ? { context } : {}),
    items: items.map((it) => ({ id: it.id, label: it.label, ...(it.detail ? { detail: it.detail.slice(0, n > 10 ? 180 : 300) } : {}) })),
  });

  const chunks = [];
  for (let start = 0; start < questionSpecs.length; start += MAX_QUESTIONS_PER_CALL) {
    chunks.push(questionSpecs.slice(start, start + MAX_QUESTIONS_PER_CALL));
  }

  const responses = await Promise.all(
    chunks.map(async (chunk) => {
      const questions = {};
      for (const q of chunk) questions[q.key] = q.def;
      return env.AI.run(modelId, { model: selector, state: statePayload, questions });
    })
  );

  const allAnswers = {};
  let inputTokens = 0, outputTokens = 0;
  for (const r of responses) {
    if (r?.answers) Object.assign(allAnswers, r.answers);
    if (r?.usage?.input_tokens) inputTokens += r.usage.input_tokens;
    if (r?.usage?.output_tokens) outputTokens += r.usage.output_tokens;
  }

  const critSums = criteria.map(() => Array.from({ length: n }, () => new Array(n).fill(0)));
  const critCounts = criteria.map(() => Array.from({ length: n }, () => new Array(n).fill(0)));

  for (const spec of questionSpecs) {
    const ans = allAnswers[spec.key];
    const paRaw = Number(ans?.probabilities?.a), pbRaw = Number(ans?.probabilities?.b);
    let pA = 0.5;
    if (Number.isFinite(paRaw) && Number.isFinite(pbRaw) && paRaw + pbRaw > 0) pA = paRaw / (paRaw + pbRaw);
    else if (ans?.choice === "a") pA = 1;
    else if (ans?.choice === "b") pA = 0;
    const pIGreaterJ = spec.swapped ? (1 - pA) : pA;
    critSums[spec.c][spec.i][spec.j] += pIGreaterJ;
    critCounts[spec.c][spec.i][spec.j] += 1;
  }

  const winProb = Array.from({ length: n }, () => new Array(n).fill(0.5));
  const perCriterionWinners = [];

  for (let c = 0; c < criteria.length; c++) {
    const cMat = Array.from({ length: n }, () => new Array(n).fill(0.5));
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const cnt = critCounts[c][i][j] || 1;
        const pIJ = critSums[c][i][j] / cnt;
        cMat[i][j] = pIJ;
        cMat[j][i] = 1 - pIJ;
      }
    }
    const cOrder = computeCondorcetOrdering(items, cMat);
    perCriterionWinners.push({ criterion: criteria[c].name, weight: r4(criteria[c].weight), winner_id: cOrder.ranked[0].id, winner_label: cOrder.ranked[0].label, has_cycle: cOrder.hasCycle });
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        if (c === 0) winProb[i][j] = 0;
        winProb[i][j] += criteria[c].weight * cMat[i][j];
      }
    }
  }

  const agg = computeCondorcetOrdering(items, winProb);
  const winMatrixObj = {};
  for (let i = 0; i < n; i++) {
    winMatrixObj[items[i].id] = {};
    for (let j = 0; j < n; j++) if (i !== j) winMatrixObj[items[i].id][items[j].id] = r4(winProb[i][j]);
  }

  const rankingId = crypto.randomUUID();
  const topAvgProb = agg.ranked[0]?.avg_win_prob ?? null;
  const band = classifyBand(agg.ranked[0]?.margin_over_next != null ? (agg.ranked[0].margin_over_next + 0.5) : topAvgProb);

  if (args?.log !== false && env.CLEF_DB) {
    try {
      const preview = "Rank " + n + " items on [" + criteria.map((c) => c.name).join(", ") + "]: " + items.map((x) => x.label).join(" | ");
      await env.CLEF_DB.prepare(
        "INSERT INTO clef_decisions (id, workflow, model, input_preview, questions_json, answers_json, top_confidence, band, created_at) " +
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
      ).bind(
        rankingId, "judge_rank", selector, preview.slice(0, 240),
        JSON.stringify(criteria.map((c) => c.name)),
        JSON.stringify({ top: agg.ranked[0], order: agg.ranked.map((r) => r.id), has_cycle: agg.hasCycle }).slice(0, 8000),
        topAvgProb, band, new Date().toISOString()
      ).run();
    } catch {}
  }

  return {
    ranking_id: rankingId,
    model: selector,
    criteria: criteria.map((c) => ({ name: c.name, weight: r4(c.weight) })),
    comparison_stats: { items: n, pairs: pairCount, questions_evaluated: questionSpecs.length, batches: chunks.length, bias_mitigated: mitigateBias },
    top_item: { id: agg.ranked[0].id, label: agg.ranked[0].label },
    unanimous_winner: agg.unanimousWinner,
    lowest_item: agg.lowestItem,
    has_cycle: agg.hasCycle,
    tied_top_set: agg.tiedTopSet,
    cycles: agg.cycles,
    near_ties: agg.nearTies,
    ranked: agg.ranked,
    ...(criteria.length > 1 ? { per_criterion_winners: perCriterionWinners } : {}),
    win_probability_matrix: winMatrixObj,
    usage: { input_tokens: inputTokens, output_tokens: outputTokens },
    view_url: originUrl + "/judge/view",
  };
}

async function renderDashboard(env) {
  const [recent, ranks, totals] = await Promise.all([
    env.CLEF_DB.prepare("SELECT * FROM clef_decisions ORDER BY created_at DESC LIMIT 25").all(),
    getTelemetryRanks(env),
    env.CLEF_DB.prepare("SELECT COUNT(*) as total, SUM(CASE WHEN override_label IS NOT NULL THEN 1 ELSE 0 END) as overrides FROM clef_decisions").first(),
  ]);
  const rows = recent.results || [];
  const decRows = rows.map((d) =>
    '<tr><td><code>' + esc(d.workflow) + '</code></td><td><code>' + esc(d.model) + '</code></td>' +
    '<td><span class="b-' + esc(d.band) + '">' + esc(d.band) + '</span> (' + (d.top_confidence ?? "-") + ')</td>' +
    '<td>' + esc(String(d.input_preview || "").slice(0, 95)) + '</td>' +
    '<td>' + esc(d.override_label || "-") + '</td>' +
    '<td>' + esc(String(d.created_at).slice(0, 16).replace("T", " ")) + ' UTC</td></tr>'
  ).join("");
  const telRows = ranks.slice(0, 20).map((t) =>
    '<tr><td><code>' + esc(t.tool_name) + '</code></td><td>' + t.call_count + '</td><td>' + t.error_count + '</td><td>' + esc(String(t.last_called_at).slice(0, 16).replace("T", " ")) + ' UTC</td></tr>'
  ).join("");

  return [
    '<!doctype html><html lang="en"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width,initial-scale=1" />',
    '<title>MCP Judge & Telemetry</title><style>',
    'body{margin:0;padding:1.5rem;font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#f8fafc;max-width:1080px;margin-inline:auto;}',
    'h1{margin:0 0 .35rem;font-size:1.35rem;}h2{font-size:1.05rem;margin:1.5rem 0 .6rem;color:#38bdf8;}',
    '.sub{color:#94a3b8;margin:0 0 1.25rem;font-size:.9rem;}',
    'table{width:100%;border-collapse:collapse;background:#1e293b;border-radius:10px;overflow:hidden;}',
    'th,td{text-align:left;padding:.55rem .8rem;border-bottom:1px solid #334155;font-size:.86rem;}th{background:#0b1220;color:#94a3b8;}',
    '.b-auto_act{color:#34d399;font-weight:700;}.b-confirm{color:#fbbf24;font-weight:700;}.b-skip{color:#94a3b8;font-weight:700;}',
    '.muted{color:#94a3b8;font-size:.86rem;}',
    '</style></head><body><h1>MCP Judge & Telemetry</h1>',
    '<p class="sub">Total decisions: <strong>' + (totals?.total || 0) + '</strong> · Overrides: <strong>' + (totals?.overrides || 0) + '</strong> · Policy bands: auto_act &ge; 0.85, confirm &ge; 0.45, skip &lt; 0.45</p>',
    '<h2>Recent Judgments & Rankings (' + rows.length + ')</h2>',
    rows.length ? '<table><thead><tr><th>Workflow</th><th>Model</th><th>Band (Prob)</th><th>Input Preview</th><th>Override</th><th>Time</th></tr></thead><tbody>' + decRows + '</tbody></table>' : '<p class="muted">No judgments logged yet.</p>',
    '<h2>Tool Usage Telemetry (' + ranks.length + ' tracked)</h2>',
    ranks.length ? '<table><thead><tr><th>Tool</th><th>Calls</th><th>Errors</th><th>Last Called</th></tr></thead><tbody>' + telRows + '</tbody></table>' : '<p class="muted">No tool calls recorded yet.</p>',
    '</body></html>',
  ].join("\n");
}

const TOOLS = {
  judge_evaluate: {
    definition: {
      name: "judge_evaluate",
      description: "Evaluate typed yes/no (noul), enum (choice), or rubric (score) questions on text, JSON, or images with calibrated probabilities and a 3-band confidence verdict (auto_act >= 0.85, confirm >= 0.45, skip < 0.45). Also records human overrides (mode='feedback'), views calibration stats (mode='stats'), and inspects MCP tool usage telemetry (mode='telemetry').",
      inputSchema: {
        type: "object",
        properties: {
          mode: { type: "string", enum: ["decide", "feedback", "stats", "telemetry"], default: "decide" },
          model: { type: "string", enum: ["clef-flash", "clef-2", "clef-omni"], description: "Optional backing model selector." },
          workflow: { type: "string", default: "judge_evaluate", description: "Label for D1 calibration audit log." },
          state: { description: "Text or JSON state to evaluate (mode='decide')." },
          images: { type: "array", items: { type: "string" }, description: "Optional base64 data URI images (up to 32)." },
          questions: { type: "object", description: "Map of question_name -> { type: 'noul'|'choice'|'score', instructions, criteria? }." },
          primary_question: { type: "string", description: "Optional question key used for top-level 3-band policy verdict." },
          log: { type: "boolean", default: true },
          decision_id: { type: "string", description: "Decision UUID (mode='feedback')." },
          override_label: { type: "string", description: "Corrected outcome label (mode='feedback')." },
          override_note: { type: "string" },
          limit: { type: "number", default: 15 },
        },
      },
    },
    handler: (env, args, originUrl) => handleEvaluateTool(env, args, originUrl),
  },
  judge_triage: {
    definition: {
      name: "judge_triage",
      description: "Classify raw inbox inputs (notes, messages, emails, JSON, or photos) into destination (memory, plane, inventory, calendar_later, ignore), owner, priority, actionability probability, and urgency score with a 3-band confidence verdict and concrete next-tool recommendation.",
      inputSchema: {
        type: "object",
        properties: {
          input: { description: "Raw note, message, email snippet, or JSON payload." },
          images: { type: "array", items: { type: "string" }, description: "Optional base64 data URI photos (flyers, receipts, shelves)." },
          model: { type: "string", enum: ["clef-flash", "clef-2", "clef-omni"] },
        },
      },
    },
    handler: (env, args, originUrl) => handleTriageTool(env, args, originUrl),
  },
  judge_rank: {
    definition: {
      name: "judge_rank",
      description: "Rank an unstructured list (2-20 items) against a natural-language rubric or weighted criteria array using pairwise comparison and cycle-safe beatpath aggregation. Supports positional bias mitigation (swap-averaging, default on when <= 64 questions fit one pass), cycle detection, near-tie flags, and per-criterion winners.",
      inputSchema: {
        type: "object",
        properties: {
          items: { type: "array", description: "2 to 20 items to rank (strings or objects with { id?, label, detail? })." },
          criteria: { description: "Single natural-language rubric string, or array of 1-8 criteria ({ name, weight?, instructions })." },
          context: { type: "string", description: "Optional shared background context for all comparisons." },
          mitigate_bias: { type: "boolean", description: "Evaluate both (A,B) and (B,A) orientations and average probabilities. Defaults true when total questions <= 64." },
          model: { type: "string", enum: ["clef-flash", "clef-2", "clef-omni"] },
          log: { type: "boolean", default: true },
        },
        required: ["items", "criteria"],
      },
    },
    handler: (env, args, originUrl) => handleRankTool(env, args, originUrl),
  },
};

const jsonRpc = (id, body) => new Response(JSON.stringify({ jsonrpc: "2.0", id, ...body }), {
  headers: { "Content-Type": "application/json", "X-MCP-Route": "mcp-plugin-judge" },
});
const jsonResp = (obj, status = 200) => new Response(JSON.stringify(obj, null, 2), {
  status,
  headers: { "Content-Type": "application/json" },
});

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const { pathname } = url;
    const publicOrigin = request.headers.get("X-Forwarded-Origin") || url.origin;

    if (pathname === "/health" || pathname === "/judge/health") {
      const [dec, tel] = await Promise.all([
        env.CLEF_DB.prepare("SELECT COUNT(*) as total, SUM(CASE WHEN override_label IS NOT NULL THEN 1 ELSE 0 END) as overrides FROM clef_decisions").first(),
        env.CLEF_DB.prepare("SELECT COUNT(*) as tools, COALESCE(SUM(call_count), 0) as calls FROM tool_telemetry").first(),
      ]);
      return jsonResp({
        status: "ok",
        service: SERVICE_INFO,
        tools: Object.keys(TOOLS),
        bindings: { d1: Boolean(env.CLEF_DB), ai: Boolean(env.AI) },
        models: { decision: Object.values(MODEL_MAP), reranker: RERANK_MODEL },
        counts: { decisions: dec?.total || 0, overrides: dec?.overrides || 0, tracked_tools: tel?.tools || 0, total_tool_calls: tel?.calls || 0 },
      });
    }

    if (pathname === "/" || pathname === "/judge/view" || pathname === "/judge/view/") {
      return new Response(await renderDashboard(env), { headers: { "Content-Type": "text/html; charset=utf-8" } });
    }

    if (pathname === "/internal/rerank" && request.method === "POST") {
      try { return jsonResp(await runRerank(env, await request.json())); }
      catch (err) { return jsonResp({ error: err.message }, 500); }
    }
    if (pathname === "/internal/decide" && request.method === "POST") {
      try { return jsonResp(await runDecision(env, await request.json())); }
      catch (err) { return jsonResp({ error: err.message }, 500); }
    }
    if (pathname === "/internal/recover" && request.method === "POST") {
      try { return jsonResp(await runRecover(env, await request.json())); }
      catch (err) { return jsonResp({ error: err.message }, 500); }
    }
    if (pathname === "/internal/telemetry/record" && request.method === "POST") {
      try { return jsonResp(await recordTelemetry(env, await request.json())); }
      catch (err) { return jsonResp({ error: err.message }, 500); }
    }
    if (pathname === "/internal/telemetry/ranks" && request.method === "GET") {
      try { return jsonResp({ ranks: await getTelemetryRanks(env) }); }
      catch (err) { return jsonResp({ error: err.message }, 500); }
    }

    if (pathname === "/mcp" && request.method === "POST") {
      let rpc;
      try { rpc = await request.json(); } catch { return jsonRpc(null, { error: { code: -32700, message: "Invalid JSON" } }); }
      const { id, method, params } = rpc;
      if (method === "ping") return jsonRpc(id, { result: {} });
      if (method === "initialize") {
        return jsonRpc(id, { result: { protocolVersion: params?.protocolVersion || "2025-03-26", capabilities: { tools: {} }, serverInfo: SERVICE_INFO } });
      }
      if (method === "tools/list") return jsonRpc(id, { result: { tools: Object.values(TOOLS).map((t) => t.definition) } });
      if (method === "tools/call") {
        const toolName = params?.name || "";
        const tool = TOOLS[toolName];
        if (!tool) return jsonRpc(id, { error: { code: -32601, message: "Unknown judge tool: " + toolName } });
        try {
          const data = await tool.handler(env, params?.arguments || {}, publicOrigin);
          return jsonRpc(id, { result: { content: [{ type: "text", text: JSON.stringify(data, null, 2) }] } });
        } catch (err) {
          return jsonRpc(id, { result: { isError: true, content: [{ type: "text", text: err.message }] } });
        }
      }
      return jsonRpc(id, { error: { code: -32601, message: "Unsupported method: " + method } });
    }
    return new Response("Not Found", { status: 404 });
  },
};
