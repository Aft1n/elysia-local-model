import { mkdtemp, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { afterEach, describe, expect, it } from "bun:test"
import { Elysia } from "elysia"
import {
  defineLocalModelConfig,
  getDecisionModel,
  localModel,
  LocalModelQueueTimeoutError,
  resetDecisionModelCache,
  resetLocalModelCache,
  resetModelStatuses,
  resolveLocalModelConfig,
  type DecisionAdapterFactory,
  type DecisionModelLoadOptions,
  type DecisionRequest,
  type DecisionResult,
  type LocalModelDefinition,
} from "../src/index"
import { DecisionRequestSchema } from "../src/schemas"
import { resolveDecisionModelDefinition, resolveModelDefinition } from "../src/utils"

const REQUEST: DecisionRequest = {
  state: "the sky is blue",
  questions: { verdict: { type: "noul", instructions: "Is the sky blue?" } },
}

const RESULT: DecisionResult = { answers: { verdict: { type: "noul", noul: 1 } } }
const tempDirs: string[] = []

function createStub() {
  const calls: DecisionModelLoadOptions[] = []
  const disposes: number[] = []

  const factory: DecisionAdapterFactory = (options) => {
    const index = calls.push(options) - 1
    return {
      decide: async () => RESULT,
      dispose: () => {
        disposes.push(index)
      },
    }
  }

  return { factory, calls, disposes }
}

async function createFakeWorkerEntry(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "elm-worker-"))
  tempDirs.push(dir)
  const workerPath = join(dir, "fake-worker.mjs")
  await writeFile(
    workerPath,
    `import { parentPort, workerData } from "node:worker_threads";
const { id } = workerData;
parentPort.on("message", async (msg) => {
  if (msg.type === "dispose") {
    parentPort.postMessage({ id, ok: true, type: "dispose" });
    return;
  }
  if (msg.type === "stream") {
    const tokens = ["Hello", " ", "Elysia", "!"];
    for (const token of tokens) {
      parentPort.postMessage({ id, requestId: msg.requestId, type: "stream-chunk", token });
    }
    parentPort.postMessage({ id, requestId: msg.requestId, ok: true, type: "stream-end" });
    return;
  }
  if (msg.type === "run") {
    const [input, opts] = msg.args;
    if (input === "slow") {
      await new Promise((r) => setTimeout(r, 60));
    }
    if (msg.transfer === "typed-array") {
      const vec = new Float32Array([0.25, 0.75]);
      parentPort.postMessage(
        { id, requestId: msg.requestId, ok: true, type: "run", result: { data: vec, dims: [1, 2] } },
        [vec.buffer],
      );
      return;
    }
    parentPort.postMessage({
      id,
      requestId: msg.requestId,
      ok: true,
      type: "run",
      result: { input, opts },
    });
  }
});
`,
  )
  return workerPath
}

afterEach(async () => {
  await Promise.all([
    resetDecisionModelCache(),
    resetLocalModelCache(),
    ...tempDirs.splice(0).map(dir => rm(dir, { recursive: true, force: true })),
  ])
  resetModelStatuses()
})

describe("plugin API config errors", () => {
  it("surfaces an unknown model alias as the documented config error", async () => {
    const app = new Elysia()
      .use(localModel({ models: { known: { task: "feature-extraction", model: "org/known" } } }))
      .get("/run", ({ localModel: api }) => api.run("missing", "hello"))

    const response = await app.handle(new Request("http://localhost/run"))

    expect(response.status).toBe(500)
    expect(await response.json()).toMatchObject({
      detail: 'Local model "missing" is not defined in the elysia-local-model config.',
    })
  })

  it("surfaces an unknown decision alias as the documented config error", async () => {
    const app = new Elysia()
      .use(localModel({ decisionModels: { verdict: { source: "./models/verdict.onnx" } } }))
      .post("/decide", ({ localModel: api }) => api.decision("missing"))

    const response = await app.handle(new Request("http://localhost/decide", { method: "POST" }))

    expect(response.status).toBe(500)
    expect(await response.json()).toMatchObject({
      detail: 'Decision model "missing" is not defined in the elysia-local-model config.',
    })
  })
})

describe("localModel.decision", () => {
  it("resolves the configured definition and runs decide() through the override adapter", async () => {
    const stub = createStub()
    const app = new Elysia()
      .use(
        localModel({
          decisionModels: { verdict: { source: "./models/verdict.onnx", maxTokens: 32 } },
        }),
      )
      .post("/decide", async ({ localModel: api }) => {
        const model = await api.decision("verdict", { adapter: stub.factory })
        return { definition: model.definition, answer: (await model.decide(REQUEST)).answers.verdict }
      })

    const response = await app.handle(new Request("http://localhost/decide", { method: "POST" }))

    expect(response.status).toBe(200)
    expect(await response.json()).toMatchObject({
      definition: { source: "./models/verdict.onnx", maxTokens: 32 },
      answer: { type: "noul", noul: 1 },
    })
    expect(stub.calls[0]).toMatchObject({ source: "./models/verdict.onnx", maxTokens: 32 })
  })

  it("supports one-shot localModel.decide() with narrowed answer types", async () => {
    const stubResult: DecisionResult = {
      answers: {
        dept: {
          type: "choice",
          choice: "billing",
          probabilities: { billing: 0.9, tech: 0.1 },
          confidence: 0.53,
        },
      },
    }
    const stubFactory: DecisionAdapterFactory = () => ({
      decide: async () => stubResult,
    })

    const app = new Elysia()
      .use(localModel({ decisionModels: { triage: { source: "./models/triage.onnx" } } }))
      .post("/triage", async ({ localModel: api }) => {
        const result = await api.decide(
          "triage",
          {
            state: "double charge",
            questions: {
              dept: {
                type: "choice",
                instructions: "Pick dept",
                criteria: { billing: "refunds", tech: "bugs" },
              },
            },
          },
          { adapter: stubFactory },
        )
        const choice: "billing" | "tech" = result.answers.dept.choice
        return { choice }
      })

    const res = await app.handle(new Request("http://localhost/triage", { method: "POST" }))
    expect(res.status).toBe(200)
    expect(await res.json()).toEqual({ choice: "billing" })
  })

  it("lets an overrides.source win over the configured source", async () => {
    const stub = createStub()
    const config = resolveLocalModelConfig({
      decisionModels: { verdict: { source: "./models/verdict.onnx" } },
    })

    const model = await getDecisionModel("verdict", config, {
      source: "./models/override.onnx",
      adapter: stub.factory,
    })

    expect(model.definition.source).toBe("./models/override.onnx")
    expect(stub.calls[0]?.source).toBe("./models/override.onnx")
  })

  it("shares one adapter for identical definitions and disposes it on the last release", async () => {
    const stub = createStub()
    const config = resolveLocalModelConfig({
      decisionModels: { cached: { source: "./models/cached.onnx" } },
    })

    const first = await getDecisionModel("cached", config, { adapter: stub.factory })
    const second = await getDecisionModel("cached", config, { adapter: stub.factory })

    expect(first.definition).toEqual({ source: "./models/cached.onnx" })
    expect(stub.calls).toHaveLength(1)
    expect((await second.decide(REQUEST)).answers).toEqual(RESULT.answers)

    await first.dispose()
    expect(stub.disposes).toHaveLength(0)

    await second.dispose()
    expect(stub.disposes).toEqual([0])
  })

  it("keeps a distinct session per resolved definition", async () => {
    const stub = createStub()
    const config = resolveLocalModelConfig({
      decisionModels: { split: { source: "./models/a.onnx" } },
    })

    const first = await getDecisionModel("split", config, { adapter: stub.factory })
    const second = await getDecisionModel("split", config, {
      source: "./models/b.onnx",
      adapter: stub.factory,
    })

    expect(stub.calls.map((options) => options.source)).toEqual(["./models/a.onnx", "./models/b.onnx"])

    await first.dispose()
    await second.dispose()
    expect(stub.disposes).toEqual([0, 1])
  })
})

describe("Elysia v2 features (worker, SSE, macros, healthRoute, limits, schemas)", () => {
  it("runs serverWorker inference, zero-copy typed-array transfer, and SSE streaming", async () => {
    const workerEntry = await createFakeWorkerEntry()
    const cfg = defineLocalModelConfig({
      serverWorker: true,
      serverWorkerEntry: workerEntry,
      models: {
        chat: { task: "text-generation", model: "org/tiny-chat" },
        embed: { task: "feature-extraction", model: "org/tiny-embed" },
      },
    })

    const app = new Elysia()
      .use(localModel(cfg))
      .get("/embed", async ({ localModel: api }) => {
        const res = (await api.run("embed", "hello", { transfer: "typed-array" })) as {
          data: Float32Array
          dims: number[]
        }
        return { isFloat32: res.data instanceof Float32Array, values: Array.from(res.data) }
      })
      .get("/sse", ({ localModel: api, request }) =>
        api.sse("chat", "hi", { signal: request.signal, event: "token", includeDone: true, doneEvent: "done" }),
      )

    const embedRes = await app.handle(new Request("http://localhost/embed"))
    expect(embedRes.status).toBe(200)
    expect(await embedRes.json()).toEqual({ isFloat32: true, values: [0.25, 0.75] })

    const sseRes = await app.handle(new Request("http://localhost/sse"))
    expect(sseRes.status).toBe(200)
    expect(sseRes.headers.get("content-type")).toContain("text/event-stream")
    const bodyText = await sseRes.text()
    expect(bodyText).toContain("event: token")
    expect(bodyText).toContain("data: Hello")
    expect(bodyText).toContain("data: Elysia")
    expect(bodyText).toContain("event: done")
  })

  it("injects models via useModel macro and maps queue timeouts to HTTP 503", async () => {
    const workerEntry = await createFakeWorkerEntry()
    const app = new Elysia()
      .use(
        localModel({
          serverWorker: true,
          serverWorkerEntry: workerEntry,
          serverLimits: { maxConcurrency: 1, queueTimeoutMs: 25 },
          models: {
            chat: { task: "text-generation", model: "org/tiny-chat" },
          },
        }),
      )
      .get("/macro", { useModel: "chat" }, ({ model }) => model("slow"))

    const [first, second] = await Promise.all([
      app.handle(new Request("http://localhost/macro")),
      app.handle(new Request("http://localhost/macro")),
    ])

    const statuses = [first.status, second.status].sort((a, b) => a - b)
    expect(statuses).toEqual([200, 503])
    const rejected = first.status === 503 ? first : second
    expect(rejected.headers.get("retry-after")).toBe("1")
    expect(await rejected.json()).toMatchObject({
      status: 503,
      title: "Service Unavailable",
    })
  })

  it("mounts opt-in healthRoute only when enabled and prewarms/disposes on lifecycle", async () => {
    const workerEntry = await createFakeWorkerEntry()

    const disabledApp = new Elysia().use(localModel())
    const notFound = await disabledApp.handle(new Request("http://localhost/_local-model/health"))
    expect(notFound.status).toBe(404)

    const app = new Elysia()
      .use(
        localModel({
          serverWorker: true,
          serverWorkerEntry: workerEntry,
          prewarm: ["embed"],
          healthRoute: true,
          models: { embed: { task: "feature-extraction", model: "org/embed" } },
        }),
      )
      .post("/prewarm", ({ localModel: api }) => api.prewarm())
      .post("/dispose", ({ localModel: api }) => api.dispose())

    await app.modules
    await app.handle(new Request("http://localhost/prewarm", { method: "POST" }))

    const healthRes = await app.handle(new Request("http://localhost/_local-model/health"))
    expect(healthRes.status).toBe(200)
    const health = (await healthRes.json()) as {
      ok: boolean
      serverWorker: boolean
      pipelines: { loaded: number }
      models: Record<string, { status: string }>
    }
    expect(health.ok).toBe(true)
    expect(health.serverWorker).toBe(true)
    expect(health.pipelines.loaded).toBe(1)
    expect(health.models.embed?.status).toBe("ready")

    await app.handle(new Request("http://localhost/dispose", { method: "POST" }))
    const afterDispose = (await (await app.handle(new Request("http://localhost/_local-model/health"))).json()) as {
      pipelines: { loaded: number }
    }
    expect(afterDispose.pipelines.loaded).toBe(0)
  })

  it("validates decision requests with DecisionRequestSchema and deduplicates via seed", async () => {
    const sharedConfig = defineLocalModelConfig({
      models: { a: { task: "feature-extraction", model: "org/a" } },
    })
    const router1 = new Elysia().use(localModel(sharedConfig)).get("/r1", () => "ok")
    const router2 = new Elysia().use(localModel(sharedConfig)).get("/r2", () => "ok")
    const app = new Elysia()
      .use(router1)
      .use(router2)
      .post("/validate", { body: DecisionRequestSchema }, ({ body }) => body)

    const invalid = await app.handle(
      new Request("http://localhost/validate", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ state: 123, questions: {} }),
      }),
    )
    expect(invalid.status).toBe(422)

    const valid = await app.handle(
      new Request("http://localhost/validate", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(REQUEST),
      }),
    )
    expect(valid.status).toBe(200)

    const err = new LocalModelQueueTimeoutError("embed", 50)
    expect(err.code).toBe("LOCAL_MODEL_QUEUE_TIMEOUT")
    expect(err.timeoutMs).toBe(50)
  })
})

describe("resolveModelDefinition", () => {
  it("merges registry options with per-load options, per-load winning", () => {
    const config = resolveLocalModelConfig({
      models: {
        embed: { task: "feature-extraction", model: "org/embed", options: { dtype: "q8", revision: "main" } },
      },
    })

    expect(resolveModelDefinition("embed", config, { dtype: "fp32", local_files_only: true })).toEqual({
      task: "feature-extraction",
      model: "org/embed",
      options: { dtype: "fp32", revision: "main", local_files_only: true },
    })
  })

  it("falls back to defaultTask when the entry omits task", () => {
    const config = resolveLocalModelConfig({
      defaultTask: "image-classification",
      models: { embed: { model: "org/embed" } as LocalModelDefinition },
    })

    expect(resolveModelDefinition("embed", config).task).toBe("image-classification")
  })

  it("uses the alias as the model id when the entry omits model", () => {
    const config = resolveLocalModelConfig({
      models: { "Xenova/all-MiniLM-L6-v2": { task: "feature-extraction" } as LocalModelDefinition },
    })

    expect(resolveModelDefinition("Xenova/all-MiniLM-L6-v2", config).model).toBe("Xenova/all-MiniLM-L6-v2")
  })
})

describe("resolveDecisionModelDefinition", () => {
  it("throws when the entry declares only a blank source", () => {
    const config = resolveLocalModelConfig({ decisionModels: { blank: { source: "   " } } })

    expect(() => resolveDecisionModelDefinition("blank", config)).toThrow(
      'Decision model "blank" must declare a non-empty "source" in the config.',
    )
  })
})
