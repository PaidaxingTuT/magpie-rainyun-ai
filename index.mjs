// Rainyun AI (雨云 AI, https://ai.rainyun.com) provider plugin for Magpie and OpenCode.
//
// Rainyun AI runs a New API gateway at https://ai.rainyun.com/v1 supporting:
//   - GET  /v1/models                          (per-key model catalog)
//   - POST /v1/chat/completions                (OpenAI Chat Completions)
//   - POST /v1/responses                       (OpenAI Responses)
//   - POST /v1/messages                        (Anthropic Messages)
//   - GET  /v1/dashboard/billing/subscription  (New API key/account quota)
//   - GET  /v1/dashboard/billing/usage         (New API key/account spend)
//   - GET  /api/status                         (public currency & exchange rate metadata)

const ID = "rainyun"
const NAME = "雨云 AI"
const DEFAULT_BASE = "https://ai.rainyun.com/v1"

const CHAT = "@ai-sdk/openai-compatible"
const RESPONSES = "@ai-sdk/openai"
const MESSAGES = "@ai-sdk/anthropic"

const TIMEOUT_MS = 15_000
const STATUS_TTL = 6 * 60 * 60 * 1000
const UNLIMITED_SENTINEL = 100_000_000
const DEFAULT_QUOTA_PER_UNIT = 500_000
const DEFAULT_CNY_RATE = 7.3

// Non-chat utility models filtered out of the text/multimodal chat catalog.
const NON_CHAT_RE =
  /(^|[/_-])(embedding|text-embedding|bge-|rerank|whisper|tts|moderation|dall-e|midjourney|seedream|happywan|cogvideo|wanx|flux|sdxl|stable-diffusion)/i

const REASONING_RE =
  /(deepseek-(r1|reasoner|v3|v4)|qwq|qwen[34]|glm-4\.[567]|glm-5|kimi-k[23]|minimax-m|claude-(3[.-]7|4|5|sonnet-4|opus-4|haiku-4)|(^|\/)o[134](-|$)|gpt-[56]|gemini-(2\.5|3|4)|thinking|reasoner)/i

const VISION_RE =
  /(vision|vl\b|omni|4o|gpt-[56]|claude-(3|4|5|sonnet|opus|haiku)|gemini-|kimi-k2\.5|kimi-k3|glm-4v|glm-4\.[56]v|glm-5|doubao-seed-(1\.6|2))/i

// Bootstrap models shown before first sign-in; GET /v1/models replaces them.
const SEED_MODELS = [
  { id: "deepseek-chat", name: "DeepSeek Chat", context: 131072, output: 8192 },
  { id: "deepseek-reasoner", name: "DeepSeek Reasoner", context: 131072, output: 65536 },
  { id: "glm-5.3-flash", name: "GLM 5.3 Flash", context: 262144, output: 65536 },
  { id: "glm-5.4", name: "GLM 5.4", context: 262144, output: 65536 },
  { id: "kimi-k3.2-flash", name: "Kimi K3.2 Flash", context: 262144, output: 65536 },
  { id: "kimi-k3.1-pro", name: "Kimi K3.1 Pro", context: 262144, output: 65536 },
  { id: "qwen4-max", name: "Qwen4 Max", context: 262144, output: 65536 },
  { id: "minimax-m4", name: "MiniMax M4", context: 262144, output: 65536 },
]

const KNOWN_LIMITS = [
  [/claude-(4|5|sonnet-4|opus-4|haiku-4)/i, { context: 200000, output: 64000 }],
  [/claude-3/i, { context: 200000, output: 8192 }],
  [/gpt-[56]/i, { context: 400000, output: 128000 }],
  [/(^|\/)o[134](-|$)/i, { context: 200000, output: 100000 }],
  [/gemini-(2\.5|3|4)/i, { context: 1048576, output: 65536 }],
  [/deepseek-v4/i, { context: 1048576, output: 131072 }],
  [/deepseek-(chat|reasoner|v3|r1)/i, { context: 131072, output: 65536 }],
  [/glm-5/i, { context: 262144, output: 65536 }],
  [/kimi-k3/i, { context: 262144, output: 65536 }],
  [/qwen[34]/i, { context: 262144, output: 65536 }],
  [/minimax-m/i, { context: 262144, output: 65536 }],
]

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v)
const positive = (v) => typeof v === "number" && Number.isFinite(v) && v > 0
const nonNeg = (v) => typeof v === "number" && Number.isFinite(v) && v >= 0
const roundMoney = (v) => Math.round(v * 10000) / 10000

function isLocalHost(hostname) {
  return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "[::1]" || hostname === "::1"
}

/**
 * Normalize a Rainyun AI gateway URL to an API base ending in `/v1` (or an explicit path).
 * Defaults to `https://ai.rainyun.com/v1`.
 */
function normalizeBase(raw) {
  const value = typeof raw === "string" ? raw.trim() : ""
  if (!value) return DEFAULT_BASE
  const withScheme = /^https?:\/\//i.test(value) ? value : `https://${value}`
  let url
  try {
    url = new URL(withScheme)
  } catch {
    throw new Error("无效的雨云 AI 网关地址，请输入有效的 HTTPS URL")
  }
  if (url.protocol !== "https:" && !(url.protocol === "http:" && isLocalHost(url.hostname))) {
    throw new Error("雨云 AI 网关地址必须使用 HTTPS")
  }
  if (url.username || url.password || url.search || url.hash) {
    throw new Error("雨云 AI 网关地址不能包含凭据、查询参数或锚点")
  }
  const pathname = url.pathname.replace(/\/+$/, "")
  if (!pathname || pathname === "/") return `${url.origin}/v1`
  return `${url.origin}${pathname}`
}

function safeBase(raw) {
  try {
    return normalizeBase(raw)
  } catch {
    return DEFAULT_BASE
  }
}

function originOf(base) {
  return new URL(base).origin
}

function keyOf(auth) {
  const raw = typeof auth?.key === "string" ? auth.key : typeof auth?.apiKey === "string" ? auth.apiKey : ""
  return raw.trim()
}

function prettyName(id) {
  const leaf = id.includes("/") ? id.split("/").pop() : id
  return leaf.replace(/[_]+/g, " ").trim() || id
}

function isChatModel(entry) {
  const id = typeof entry === "string" ? entry : typeof entry?.id === "string" ? entry.id.trim() : ""
  if (!id) return false
  if (isObject(entry) && Array.isArray(entry.supported_endpoint_types) && entry.supported_endpoint_types.length > 0) {
    const types = new Set(entry.supported_endpoint_types.map((t) => String(t).toLowerCase()))
    const chatTypes = ["openai", "openai-response", "anthropic", "gemini", "chat"]
    return chatTypes.some((t) => types.has(t))
  }
  return !NON_CHAT_RE.test(id)
}

function npmOf(id, entry) {
  const types =
    isObject(entry) && Array.isArray(entry.supported_endpoint_types)
      ? new Set(entry.supported_endpoint_types.map((t) => String(t).toLowerCase()))
      : null

  if (/(^|\/)claude[-/]/i.test(id)) {
    if (!types || types.has("anthropic")) return MESSAGES
  }
  if (/(^|\/)(gpt-[56]|o[134](-|$)|codex)/i.test(id)) {
    if (!types || types.has("openai-response") || types.has("openai")) return RESPONSES
  }
  if (types && types.size > 0) {
    if (types.has("openai")) return CHAT
    if (types.has("openai-response")) return RESPONSES
    if (types.has("anthropic")) return MESSAGES
  }
  return CHAT
}

function alsoOf(primary, entry) {
  const types =
    isObject(entry) && Array.isArray(entry.supported_endpoint_types) && entry.supported_endpoint_types.length > 0
      ? new Set(entry.supported_endpoint_types.map((t) => String(t).toLowerCase()))
      : null

  const all = [CHAT, MESSAGES, RESPONSES].filter((p) => p !== primary)
  if (!types) return all
  return all.filter((p) => {
    if (p === CHAT) return types.has("openai")
    if (p === RESPONSES) return types.has("openai-response") || types.has("openai")
    if (p === MESSAGES) return types.has("anthropic")
    return false
  })
}

function limitOf(id, entry) {
  const ctx = Number(entry?.context_length ?? entry?.context_window ?? entry?.context ?? entry?.max_context_tokens)
  const out = Number(entry?.max_output_tokens ?? entry?.max_completion_tokens ?? entry?.output)
  if (positive(ctx) || positive(out)) {
    return { context: positive(ctx) ? ctx : 0, output: positive(out) ? out : 0 }
  }
  for (const [re, lim] of KNOWN_LIMITS) {
    if (re.test(id)) return { ...lim }
  }
  return { context: 0, output: 0 }
}

function row(entry, base) {
  const id = typeof entry === "string" ? entry.trim() : String(entry?.id ?? "").trim()
  const name = (isObject(entry) && typeof entry.name === "string" && entry.name.trim()) || prettyName(id)
  const npm = npmOf(id, entry)
  const also = alsoOf(npm, entry)
  const limit = limitOf(id, entry)
  const reasoning = (isObject(entry) && entry.reasoning === true) || REASONING_RE.test(id)
  const image =
    (isObject(entry) &&
      (entry.vision === true || (Array.isArray(entry.modalities?.input) && entry.modalities.input.includes("image")))) ||
    VISION_RE.test(id)

  return {
    id,
    name,
    api: { id, url: base, npm },
    ...(npm !== CHAT ? { provider: { npm, api: base } } : {}),
    ...(also.length ? { also } : {}),
    limit,
    reasoning,
    tool_call: true,
    attachment: image,
    modalities: { input: image ? ["text", "image"] : ["text"], output: ["text"] },
    capabilities: {
      reasoning,
      toolcall: true,
      attachment: image,
      input: { text: true, image },
      output: { text: true },
    },
  }
}

function rowsFor(entries, base) {
  const out = {}
  for (const entry of entries) {
    if (!isChatModel(entry)) continue
    const built = row(entry, base)
    if (built.id) out[built.id] = built
  }
  return out
}

async function fetchModels(fetchImpl, base, key) {
  return await fetchImpl(`${base}/models`, {
    headers: {
      authorization: `Bearer ${key}`,
      accept: "application/json",
    },
    signal: AbortSignal.timeout(TIMEOUT_MS),
    redirect: "error",
  })
}

async function fetchBilling(fetchImpl, base, key, path) {
  return await fetchImpl(`${base}${path}`, {
    headers: {
      authorization: `Bearer ${key}`,
      accept: "application/json",
    },
    signal: AbortSignal.timeout(TIMEOUT_MS),
    redirect: "error",
  })
}

async function fetchTokenUsage(fetchImpl, base, key) {
  return await fetchImpl(`${originOf(base)}/api/usage/token/`, {
    headers: {
      authorization: `Bearer ${key}`,
      accept: "application/json",
    },
    signal: AbortSignal.timeout(TIMEOUT_MS),
    redirect: "error",
  })
}

function formatMoney(amount, unit) {
  const value = nonNeg(amount) ? amount : 0
  const prefix = unit === "CNY" ? "¥" : "$"
  return `${prefix}${value.toFixed(2)}`
}

function createPlugin({ fetchImpl = globalThis.fetch, options = {}, now = Date.now } = {}) {
  const defaultBase = safeBase(options?.baseUrl)
  const currencyPref = typeof options?.currency === "string" ? options.currency.trim().toUpperCase() : "AUTO"

  // Cache /api/status per origin so we avoid hitting it on every usage refresh.
  const statusCache = new Map()

  async function readStatus(base) {
    const origin = originOf(base)
    const cached = statusCache.get(origin)
    if (cached && now() - cached.at < STATUS_TTL) return cached.data
    try {
      const res = await fetchImpl(`${origin}/api/status`, {
        headers: { accept: "application/json" },
        signal: AbortSignal.timeout(10_000),
        redirect: "error",
      })
      if (!res.ok) return cached?.data ?? null
      const body = await res.json()
      const data = isObject(body?.data) ? body.data : null
      if (data) {
        statusCache.set(origin, { at: now(), data })
        return data
      }
    } catch {
      // Keep stale status if available, otherwise fall back to defaults.
    }
    return cached?.data ?? null
  }

  function resolveCurrency(status) {
    if (currencyPref === "USD") return { unit: "USD", rate: 1 }
    if (currencyPref === "CNY") {
      const rate = positive(Number(status?.usd_exchange_rate))
        ? Number(status.usd_exchange_rate)
        : positive(Number(status?.price))
          ? Number(status.price)
          : DEFAULT_CNY_RATE
      return { unit: "CNY", rate }
    }
    const displayType = typeof status?.quota_display_type === "string" ? status.quota_display_type.toUpperCase() : "CNY"
    if (displayType === "USD") return { unit: "USD", rate: 1 }
    const rate = positive(Number(status?.usd_exchange_rate))
      ? Number(status.usd_exchange_rate)
      : positive(Number(status?.price))
        ? Number(status.price)
        : DEFAULT_CNY_RATE
    return { unit: "CNY", rate }
  }

  function baseOf(auth) {
    return safeBase(auth?.baseUrl || defaultBase)
  }

  return {
    config: async (cfg) => {
      cfg.provider ??= {}
      cfg.provider[ID] ??= {
        name: NAME,
        npm: CHAT,
        api: defaultBase,
        models: rowsFor(SEED_MODELS, defaultBase),
      }
    },

    auth: {
      provider: ID,
      methods: [
        {
          type: "api",
          label: "雨云 AI API Key",
          placeholder: "sk-…",
        },
      ],

      async loader(getAuth) {
        const auth = await getAuth()
        const key = keyOf(auth)
        if (!key) return {}
        return { baseURL: baseOf(auth), apiKey: key }
      },

      async usage(getAuth) {
        const auth = await getAuth()
        const key = keyOf(auth)
        if (!key) return {}
        const base = baseOf(auth)

        // Prefer New API's /api/usage/token/ endpoint: it returns real account
        // remaining quota even for keys with unlimited_quota enabled.
        let tokenRes, status
        try {
          ;[tokenRes, status] = await Promise.all([fetchTokenUsage(fetchImpl, base, key), readStatus(base)])
        } catch (err) {
          return {
            error: `雨云 AI 网关不可达：${err?.cause?.code || err?.message || "网络错误"}`,
            windows: [],
          }
        }

        if (tokenRes.status === 401) {
          return {
            error: "雨云 AI 拒绝了该 API Key（HTTP 401），请重新登录",
            signIn: "expired",
            windows: [],
          }
        }

        const { unit, rate } = resolveCurrency(status)
        const quotaPerUnit = positive(Number(status?.quota_per_unit))
          ? Number(status.quota_per_unit)
          : DEFAULT_QUOTA_PER_UNIT

        if (tokenRes.ok) {
          let tokenBody
          try {
            tokenBody = await tokenRes.json()
          } catch {
            tokenBody = null
          }
          const data = isObject(tokenBody?.data) ? tokenBody.data : null
          if (data && (nonNeg(Number(data.total_available)) || nonNeg(Number(data.total_granted)) || isObject(data.user_quota))) {
            const unlimited = data.unlimited_quota === true
            const keyAvailQuota = Number(data.total_available)
            const userAvailQuota = isObject(data.user_quota) ? Number(data.user_quota.total_available) : NaN
            const usedQuota = Number(data.total_used)
            const grantedQuota = Number(data.total_granted)
            const expiresAt = Number(data.expires_at)
            const until = positive(expiresAt) ? new Date(expiresAt * 1000).toISOString() : undefined

            // Match New API's effective balance semantics:
            // - For unlimited keys, token.total_available is often 0; the real balance lives in user_quota.total_available.
            // - For limited keys, effective balance is min(token.total_available, user_quota.total_available).
            let effectiveAvailQuota
            if (unlimited) {
              if (nonNeg(userAvailQuota)) effectiveAvailQuota = userAvailQuota
              else if (positive(keyAvailQuota)) effectiveAvailQuota = keyAvailQuota
            } else if (nonNeg(keyAvailQuota) && nonNeg(userAvailQuota)) {
              effectiveAvailQuota = Math.min(keyAvailQuota, userAvailQuota)
            } else if (nonNeg(keyAvailQuota)) {
              effectiveAvailQuota = keyAvailQuota
            } else if (nonNeg(userAvailQuota)) {
              effectiveAvailQuota = userAvailQuota
            }

            const availUsd = effectiveAvailQuota !== undefined ? effectiveAvailQuota / quotaPerUnit : undefined
            const usedUsd = nonNeg(usedQuota) ? usedQuota / quotaPerUnit : 0
            const grantedUsd = nonNeg(grantedQuota) ? grantedQuota / quotaPerUnit : undefined

            const windows = []
            if (availUsd !== undefined && availUsd < UNLIMITED_SENTINEL) {
              windows.push({
                name: "剩余额度",
                balance: roundMoney(availUsd * rate),
                unit,
              })
            }
            if (unlimited) {
              if (nonNeg(usedQuota)) {
                windows.push({
                  name: "已用额度",
                  display: formatMoney(usedUsd * rate, unit),
                  aside: true,
                })
              }
            } else if (grantedUsd !== undefined && grantedUsd > 0 && grantedUsd < UNLIMITED_SENTINEL) {
              const limit = roundMoney(grantedUsd * rate)
              const usedAmount = roundMoney(usedUsd * rate)
              windows.push({
                name: "密钥用量",
                used: Math.min(100, Math.max(0, (usedAmount / limit) * 100)),
                amount: usedAmount,
                limit,
                unit,
                aside: true,
              })
            }

            return {
              kind: "balance",
              plan: unlimited ? "按量计费（无限额度）" : "按量计费",
              ...(until ? { until } : {}),
              windows,
            }
          }
        }

        // Fall back to OpenAI-compatible /v1/dashboard/billing/* endpoints.
        let subRes, usageRes
        try {
          ;[subRes, usageRes] = await Promise.all([
            fetchBilling(fetchImpl, base, key, "/dashboard/billing/subscription"),
            fetchBilling(fetchImpl, base, key, "/dashboard/billing/usage"),
          ])
        } catch (err) {
          return {
            error: `雨云 AI 网关不可达：${err?.cause?.code || err?.message || "网络错误"}`,
            windows: [],
          }
        }

        if (subRes.status === 401 || usageRes.status === 401) {
          return {
            error: "雨云 AI 拒绝了该 API Key（HTTP 401），请重新登录",
            signIn: "expired",
            windows: [],
          }
        }

        // Some New API deployments disable billing endpoints; fall back to /v1/models health check.
        if (!subRes.ok) {
          let probe
          try {
            probe = await fetchModels(fetchImpl, base, key)
          } catch (err) {
            return {
              error: `雨云 AI 网关不可达：${err?.cause?.code || err?.message || "网络错误"}`,
              windows: [],
            }
          }
          if (probe.status === 401 || probe.status === 403) {
            return {
              error: `雨云 AI 拒绝了该 API Key（HTTP ${probe.status}），请重新登录`,
              signIn: "expired",
              windows: [],
            }
          }
          if (!probe.ok) {
            return { error: `雨云 AI 返回 HTTP ${probe.status}`, windows: [] }
          }
          return { kind: "balance", plan: "按量计费", windows: [] }
        }

        let subBody, usageBody
        try {
          subBody = await subRes.json()
        } catch {
          return { kind: "balance", plan: "按量计费", windows: [] }
        }
        if (usageRes.ok) {
          try {
            usageBody = await usageRes.json()
          } catch {
            usageBody = null
          }
        }

        const rawLimit = Number(subBody?.hard_limit_usd ?? subBody?.soft_limit_usd ?? subBody?.system_hard_limit_usd)
        const rawUsedCents = Number(usageBody?.total_usage)
        const usedUsd = nonNeg(rawUsedCents) ? rawUsedCents / 100 : 0
        const accessUntil = Number(subBody?.access_until)
        const until = positive(accessUntil) ? new Date(accessUntil * 1000).toISOString() : undefined

        if (positive(rawLimit) && rawLimit >= UNLIMITED_SENTINEL) {
          const windows = nonNeg(rawUsedCents)
            ? [{ name: "已用额度", display: formatMoney(usedUsd * rate, unit), aside: true }]
            : []
          return {
            kind: "balance",
            plan: "按量计费（无限额度）",
            ...(until ? { until } : {}),
            windows,
          }
        }

        if (nonNeg(rawLimit)) {
          const remainingUsd = Math.max(0, rawLimit - usedUsd)
          const remaining = roundMoney(remainingUsd * rate)
          const limit = roundMoney(rawLimit * rate)
          const usedAmount = roundMoney(usedUsd * rate)
          const windows = [
            {
              name: "剩余额度",
              balance: remaining,
              unit,
            },
          ]
          if (limit > 0) {
            windows.push({
              name: "密钥用量",
              used: Math.min(100, Math.max(0, (usedAmount / limit) * 100)),
              amount: usedAmount,
              limit,
              unit,
              aside: true,
            })
          }
          return {
            kind: "balance",
            plan: "按量计费",
            ...(until ? { until } : {}),
            windows,
          }
        }

        return { kind: "balance", plan: "按量计费", ...(until ? { until } : {}), windows: [] }
      },
    },

    provider: {
      id: ID,
      async models(provider, { auth } = {}) {
        const key = keyOf(auth)
        if (!key) return provider.models
        const base = baseOf(auth)

        let res
        try {
          res = await fetchModels(fetchImpl, base, key)
        } catch {
          return provider.models
        }

        if (res.status === 401 || res.status === 403) {
          throw Object.assign(new Error(`雨云 AI 拒绝了该 API Key（HTTP ${res.status}），请重新登录`), {
            signIn: "expired",
          })
        }
        if (!res.ok) return provider.models

        let body
        try {
          body = await res.json()
        } catch {
          throw new Error("雨云 AI 返回的模型列表无法解析")
        }

        if (!Array.isArray(body?.data) || body.data.some((m) => typeof m?.id !== "string" || !m.id.trim())) {
          throw new Error("雨云 AI 未返回有效的模型列表")
        }

        return rowsFor(body.data, base)
      },
    },
  }
}

export const RainyunPlugin = async (_input, options) => createPlugin({ options })
export const _internal = {
  ID,
  NAME,
  DEFAULT_BASE,
  CHAT,
  RESPONSES,
  MESSAGES,
  SEED_MODELS,
  UNLIMITED_SENTINEL,
  createPlugin,
  normalizeBase,
  isChatModel,
  npmOf,
  alsoOf,
  limitOf,
  row,
  rowsFor,
  prettyName,
  formatMoney,
}
