import { describe, test } from "node:test"
import assert from "node:assert/strict"
import { RainyunPlugin, _internal } from "./index.mjs"
import * as opencodeV1 from "./opencode.mjs"
import opencodeV2 from "./opencode2.mjs"

const {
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
  row,
  rowsFor,
} = _internal

function jsonRes(status, body) {
  return new Response(body === undefined ? null : JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  })
}

function fakeFetch(handler) {
  const calls = []
  const fn = async (input, init) => {
    const url = String(input)
    calls.push({ url, init })
    return handler(url, init, calls.length - 1)
  }
  fn.calls = calls
  return fn
}

const sampleAuth = { type: "api", key: "sk-rainyun-test-key" }

describe("entry points (OpenCode 1.x & 2.x)", () => {
  test("opencode.mjs exports only plugin functions", () => {
    const entries = Object.entries(opencodeV1)
    assert.equal(entries.length, 1)
    assert.equal(entries[0][0], "RainyunPlugin")
    assert.equal(typeof entries[0][1], "function")
  })

  test("opencode2.mjs exports default { id, setup }", () => {
    assert.equal(typeof opencodeV2, "object")
    assert.equal(typeof opencodeV2.id, "string")
    assert.ok(opencodeV2.id.length > 0)
    assert.equal(typeof opencodeV2.setup, "function")
  })

  test("RainyunPlugin returns auth, config, and provider hooks", async () => {
    const hooks = await RainyunPlugin({})
    assert.equal(hooks.auth.provider, ID)
    assert.equal(typeof hooks.auth.loader, "function")
    assert.equal(typeof hooks.auth.usage, "function")
    assert.equal(typeof hooks.config, "function")
    assert.equal(hooks.provider.id, ID)
    assert.equal(typeof hooks.provider.models, "function")
  })
})

describe("normalizeBase", () => {
  test("defaults to https://ai.rainyun.com/v1 and appends /v1 to bare origins", () => {
    assert.equal(normalizeBase(""), DEFAULT_BASE)
    assert.equal(normalizeBase("https://ai.rainyun.com"), DEFAULT_BASE)
    assert.equal(normalizeBase("https://ai.rainyun.com/"), DEFAULT_BASE)
    assert.equal(normalizeBase("https://ai.rainyun.com/v1/"), DEFAULT_BASE)
    assert.equal(normalizeBase("ai.rainyun.com"), DEFAULT_BASE)
    assert.equal(normalizeBase("http://127.0.0.1:3000"), "http://127.0.0.1:3000/v1")
  })

  test("rejects non-HTTPS remote URLs and URLs with credentials or query", () => {
    assert.throws(() => normalizeBase("http://ai.rainyun.com/v1"))
    assert.throws(() => normalizeBase("https://user:pass@ai.rainyun.com/v1"))
    assert.throws(() => normalizeBase("https://ai.rainyun.com/v1?foo=bar"))
    assert.throws(() => normalizeBase("https://ai.rainyun.com/v1#frag"))
  })
})

describe("config hook", () => {
  test("declares rainyun provider with seed models and preserves user overrides", async () => {
    const plugin = createPlugin()
    const existing = { provider: { [ID]: { name: "Custom Rainyun" } } }
    await plugin.config(existing)
    assert.equal(existing.provider[ID].name, "Custom Rainyun")

    const fresh = {}
    await plugin.config(fresh)
    const p = fresh.provider[ID]
    assert.equal(p.name, NAME)
    assert.equal(p.npm, CHAT)
    assert.equal(p.api, DEFAULT_BASE)
    assert.deepEqual(
      Object.keys(p.models),
      SEED_MODELS.map((m) => m.id),
    )
    assert.equal(p.models["deepseek-reasoner"].reasoning, true)
    assert.equal(p.models["glm-5.4"].capabilities.input.image, true)
  })
})

describe("auth.methods & auth.loader", () => {
  test("loader maps API key and optional custom baseUrl", async () => {
    const plugin = createPlugin()
    assert.deepEqual(await plugin.auth.loader(async () => sampleAuth), {
      baseURL: DEFAULT_BASE,
      apiKey: "sk-rainyun-test-key",
    })
    assert.deepEqual(
      await plugin.auth.loader(async () => ({
        type: "api",
        key: "sk-custom",
        baseUrl: "https://proxy.example.com/v1",
      })),
      {
        baseURL: "https://proxy.example.com/v1",
        apiKey: "sk-custom",
      },
    )
    assert.deepEqual(await plugin.auth.loader(async () => undefined), {})
  })

  test("verified sign-in method validates key against /v1/models and generates accountId", async () => {
    const fetchImpl = fakeFetch((url) => {
      assert.equal(url, `${DEFAULT_BASE}/models`)
      return jsonRes(200, { object: "list", data: [{ id: "deepseek-chat" }] })
    })
    const plugin = createPlugin({ fetchImpl })
    const verified = plugin.auth.methods[1]
    assert.equal(verified.type, "api")
    const res = await verified.authorize({ apiKey: "sk-valid-key" })
    assert.equal(res.type, "success")
    assert.equal(res.key, "sk-valid-key")
    assert.match(res.accountId, /^rainyun-[0-9a-f]{8}$/)
    assert.equal(fetchImpl.calls[0].init.headers.authorization, "Bearer sk-valid-key")
  })

  test("verified sign-in fails cleanly on 401 or network error", async () => {
    const plugin401 = createPlugin({ fetchImpl: fakeFetch(() => jsonRes(401, { error: { message: "Invalid token" } })) })
    const failed401 = await plugin401.auth.methods[1].authorize({ apiKey: "sk-bad" })
    assert.equal(failed401.type, "failed")
    assert.match(failed401.error, /401/)

    const pluginErr = createPlugin({
      fetchImpl: async () => {
        throw new Error("ECONNREFUSED")
      },
    })
    const failedNet = await pluginErr.auth.methods[1].authorize({ apiKey: "sk-net" })
    assert.equal(failedNet.type, "failed")
    assert.match(failedNet.error, /ECONNREFUSED/)
  })
})

describe("model classification & protocol routing", () => {
  test("filters non-chat models and respects supported_endpoint_types", () => {
    assert.equal(isChatModel({ id: "deepseek-chat" }), true)
    assert.equal(isChatModel({ id: "text-embedding-3-large" }), false)
    assert.equal(isChatModel({ id: "doubao-seedream-5-0-pro" }), false)
    assert.equal(isChatModel({ id: "happywan-2.0" }), false)
    assert.equal(isChatModel({ id: "custom-model", supported_endpoint_types: ["image-generation"] }), false)
    assert.equal(isChatModel({ id: "custom-model", supported_endpoint_types: ["openai", "anthropic"] }), true)
  })

  test("routes Claude to Anthropic, GPT-5/o3 to Responses, and others to Chat", () => {
    assert.equal(npmOf("claude-sonnet-4-5"), MESSAGES)
    assert.equal(npmOf("gpt-5.4"), RESPONSES)
    assert.equal(npmOf("o3-mini"), RESPONSES)
    assert.equal(npmOf("deepseek-chat"), CHAT)
    assert.equal(npmOf("glm-5.4"), CHAT)

    assert.deepEqual(alsoOf(MESSAGES, { id: "claude-sonnet-4-5" }), [CHAT, RESPONSES])
    assert.deepEqual(
      alsoOf(CHAT, { id: "deepseek-chat", supported_endpoint_types: ["openai", "anthropic"] }),
      [MESSAGES, RESPONSES],
    )
  })

  test("row sets both config and capabilities shapes", () => {
    const claude = row({ id: "claude-sonnet-4-5" }, DEFAULT_BASE)
    assert.equal(claude.api.npm, MESSAGES)
    assert.equal(claude.provider.npm, MESSAGES)
    assert.equal(claude.reasoning, true)
    assert.equal(claude.capabilities.input.image, true)

    const ds = row({ id: "deepseek-chat" }, DEFAULT_BASE)
    assert.equal(ds.api.npm, CHAT)
    assert.equal(ds.provider, undefined)
    assert.equal(ds.capabilities.input.image, false)
  })
})

describe("provider.models hook", () => {
  test("fetches live per-key models and filters non-chat entries", async () => {
    const fetchImpl = fakeFetch(() =>
      jsonRes(200, {
        object: "list",
        data: [
          { id: "deepseek-chat", supported_endpoint_types: ["openai", "anthropic"] },
          { id: "claude-sonnet-4-5", supported_endpoint_types: ["anthropic", "openai"] },
          { id: "text-embedding-3-small", supported_endpoint_types: ["embeddings"] },
        ],
      }),
    )
    const plugin = createPlugin({ fetchImpl })
    const models = await plugin.provider.models({ models: {} }, { auth: sampleAuth })
    assert.deepEqual(Object.keys(models), ["deepseek-chat", "claude-sonnet-4-5"])
    assert.equal(models["claude-sonnet-4-5"].api.npm, MESSAGES)
  })

  test("marks account expired on 401/403 and keeps previous list on 5xx/network error", async () => {
    const plugin401 = createPlugin({ fetchImpl: fakeFetch(() => jsonRes(401, {})) })
    await assert.rejects(
      () => plugin401.provider.models({ models: {} }, { auth: sampleAuth }),
      (err) => err?.signIn === "expired",
    )

    const kept = { models: { "deepseek-chat": { name: "kept" } } }
    const plugin502 = createPlugin({ fetchImpl: fakeFetch(() => jsonRes(502, "bad gateway")) })
    assert.equal(await plugin502.provider.models(kept, { auth: sampleAuth }), kept.models)

    const pluginOffline = createPlugin({
      fetchImpl: async () => {
        throw new Error("offline")
      },
    })
    assert.equal(await pluginOffline.provider.models(kept, { auth: sampleAuth }), kept.models)
  })

  test("throws on malformed JSON or invalid data shape", async () => {
    const pluginBad = createPlugin({ fetchImpl: fakeFetch(() => jsonRes(200, { data: "not-array" })) })
    await assert.rejects(() => pluginBad.provider.models({ models: {} }, { auth: sampleAuth }))
  })
})

describe("auth.usage hook", () => {
  test("reports CNY balance and key usage using /api/status exchange rate", async () => {
    const fetchImpl = fakeFetch((url) => {
      if (url.endsWith("/dashboard/billing/subscription")) {
        return jsonRes(200, { hard_limit_usd: 10, access_until: 1800000000 })
      }
      if (url.endsWith("/dashboard/billing/usage")) {
        return jsonRes(200, { total_usage: 250 }) // $2.50 used
      }
      if (url.endsWith("/api/status")) {
        return jsonRes(200, { success: true, data: { quota_display_type: "CNY", usd_exchange_rate: 7.3 } })
      }
      throw new Error(`unexpected url ${url}`)
    })
    const plugin = createPlugin({ fetchImpl })
    const card = await plugin.auth.usage(async () => sampleAuth)
    assert.equal(card.kind, "balance")
    assert.equal(card.plan, "按量计费")
    assert.equal(card.until, new Date(1800000000 * 1000).toISOString())
    assert.equal(card.windows.length, 2)
    assert.equal(card.windows[0].unit, "CNY")
    assert.equal(card.windows[0].balance, 54.75) // (10 - 2.5) * 7.3
    assert.equal(card.windows[1].used, 25)
    assert.equal(card.windows[1].amount, 18.25)
    assert.equal(card.windows[1].limit, 73)
    assert.equal(card.windows[1].aside, true)
  })

  test("handles unlimited quota sentinel cleanly without fake 0% meter", async () => {
    const fetchImpl = fakeFetch((url) => {
      if (url.endsWith("/dashboard/billing/subscription")) {
        return jsonRes(200, { hard_limit_usd: UNLIMITED_SENTINEL })
      }
      if (url.endsWith("/dashboard/billing/usage")) {
        return jsonRes(200, { total_usage: 100 }) // $1.00
      }
      if (url.endsWith("/api/status")) {
        return jsonRes(200, { success: true, data: { quota_display_type: "USD", usd_exchange_rate: 7.3 } })
      }
      throw new Error(`unexpected url ${url}`)
    })
    const plugin = createPlugin({ fetchImpl })
    const card = await plugin.auth.usage(async () => sampleAuth)
    assert.equal(card.kind, "balance")
    assert.equal(card.plan, "按量计费（无限额度）")
    assert.equal(card.windows.length, 1)
    assert.equal(card.windows[0].display, "$1.00")
    assert.equal(card.windows[0].aside, true)
  })

  test("falls back to /v1/models when billing endpoints return 404", async () => {
    const fetchImpl = fakeFetch((url) => {
      if (url.includes("/dashboard/billing/")) return jsonRes(404, {})
      if (url.endsWith("/api/status")) return jsonRes(200, { data: {} })
      if (url.endsWith("/models")) return jsonRes(200, { data: [{ id: "deepseek-chat" }] })
      throw new Error(`unexpected url ${url}`)
    })
    const plugin = createPlugin({ fetchImpl })
    const card = await plugin.auth.usage(async () => sampleAuth)
    assert.deepEqual(card, { kind: "balance", plan: "按量计费", windows: [] })
  })

  test("marks sign-in expired on 401 and keeps sign-in on network error", async () => {
    const plugin401 = createPlugin({
      fetchImpl: fakeFetch((url) => (url.endsWith("/api/status") ? jsonRes(200, { data: {} }) : jsonRes(401, {}))),
    })
    const expired = await plugin401.auth.usage(async () => sampleAuth)
    assert.equal(expired.signIn, "expired")

    const pluginNet = createPlugin({
      fetchImpl: async () => {
        throw new Error("ETIMEDOUT")
      },
    })
    const netCard = await pluginNet.auth.usage(async () => sampleAuth)
    assert.match(netCard.error, /ETIMEDOUT/)
    assert.equal(netCard.signIn, undefined)
  })
})
