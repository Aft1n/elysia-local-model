import { describe, expect, it } from "bun:test"
import { resolveDecisionAdapter } from "../src/decision/decision-adapter"
import { createDecisionOnnxAdapter } from "../src/decision/decision-onnx"
import type { OrtLike } from "../src/decision/decision-ort"
import { createDecisionSharedPrefixAdapter } from "../src/decision/decision-shared-prefix"
import { isHfId, isHttpUrl, resolveDecisionSource, resolveModelFile } from "../src/decision/decision-source"

describe("decision source resolution & security", () => {
  it("passes local paths and full URLs through untouched", () => {
    expect(resolveDecisionSource("./models/triage")).toBe("./models/triage")
    expect(resolveDecisionSource("/data/models/triage")).toBe("/data/models/triage")
    const url = "https://huggingface.co/my-org/my-decision-model/resolve/main/onnx/model.onnx"
    expect(resolveDecisionSource(url)).toBe(url)
    expect(isHttpUrl(url)).toBe(true)
    expect(isHttpUrl("./models/triage")).toBe(false)
  })

  it("resolves Hugging Face ids with revisions and cache dirs", () => {
    expect(resolveDecisionSource("my-org/my-decision-model"))
      .toBe("https://huggingface.co/my-org/my-decision-model/resolve/main/")
    expect(isHfId("my-org/my-decision-model")).toBe(true)
    expect(isHfId("./models/triage")).toBe(false)
    expect(isHfId("https://example.com/model.onnx")).toBe(false)
    expect(resolveDecisionSource("my-org/my-decision-model@cf92c2f"))
      .toBe("https://huggingface.co/my-org/my-decision-model/resolve/cf92c2f/")
    expect(resolveDecisionSource("my-org/my-decision-model", { cacheDir: "./.ai-models" }))
      .toBe("./.ai-models/my-org/my-decision-model/main")
  })

  it("joins directory bases with manifest model files and blocks path traversal", () => {
    expect(resolveModelFile("https://example.com/models/triage/", "model.onnx"))
      .toBe("https://example.com/models/triage/model.onnx")
    expect(resolveModelFile("./models/triage")).toBe("./models/triage/model.onnx")
    expect(isHfId("org/..")).toBe(false)
    expect(isHfId("org/repo@../../secret")).toBe(false)
    expect(() => resolveDecisionSource("org/repo", { revision: "../../etc/passwd" })).toThrow(/Unsafe/)
    expect(() => resolveModelFile("./models/triage", "../../etc/passwd")).toThrow(/Unsafe/)
    expect(() => resolveModelFile("https://example.com/models/", "https://evil.com/model.onnx")).toThrow(/Unsafe/)
  })

  it("blocks remote/data/blob URL schemes in custom adapter specifiers", async () => {
    await expect(
      resolveDecisionAdapter("https://evil.example/adapter.js", { allowCustomSpecifier: true }),
    ).rejects.toThrow(/disallowed URL scheme/)
    await expect(
      resolveDecisionAdapter("data:text/javascript,export default () => {}", { allowCustomSpecifier: true }),
    ).rejects.toThrow(/disallowed URL scheme/)
    await expect(
      resolveDecisionAdapter("./custom-adapter.js", { allowCustomSpecifier: false }),
    ).rejects.toThrow(/cannot be loaded dynamically/)
  })
})

describe("decision ONNX adapter", () => {
  it("maps outputs via outputMap, projects logits, and reports usage", async () => {
    const fakeOrt: OrtLike = {
      Tensor: class {
        constructor(public type: string, public data: unknown, public dims?: number[]) {}
      },
      InferenceSession: {
        create: async () => ({
          run: async () => ({
            logits: { data: Float32Array.from([0.1, 2.5, 0.2]), dims: [1, 3] },
          }),
        }),
      },
    }

    const adapter = await createDecisionOnnxAdapter({
      source: "./models/triage.onnx",
      outputMap: { logits: "dept" },
      maxTokens: 16,
      ort: fakeOrt,
      encode: async () => ({
        input_ids: { dims: [1, 16] },
      }),
    })

    const result = await adapter.decide({
      state: { ticket: "refund" },
      questions: {
        dept: {
          type: "choice",
          instructions: "Which team?",
          criteria: { sales: "Sales", billing: "Billing", support: "Support" },
        },
      },
    })

    expect(result.answers.dept.choice).toBe("billing")
    expect(result.usage).toEqual({ stateTokens: 16, truncated: true })
  })
})

describe("shared-prefix decision adapter", () => {
  const MANIFEST = {
    tasks: ["choice", "noul", "score", "true", "false"],
    model_file: "model.onnx",
    query_length: 64,
    document_length: 16,
    cls_token_id: 1,
    sep_token_id: 2,
    pad_token_id: 0,
  }

  const encode = async (text: string) => text.split(/\s+/).filter(Boolean).map(w => (w.length % 50) + 10)

  function makeFakeOrt(logitsFor: (docIndex: number) => number[]): OrtLike {
    return {
      Tensor: class {
        constructor(public type: string, public data: unknown, public dims?: number[]) {}
      },
      InferenceSession: {
        create: async () => ({
          run: async (feeds) => {
            const docTensor = feeds.doc_ids as { dims: number[] }
            const count = docTensor.dims[0] ?? 2
            const data: number[] = []
            for (let doc = 0; doc < count; doc += 1) data.push(...logitsFor(doc))
            return {
              logits: { data: Float32Array.from(data), dims: [count, MANIFEST.tasks.length] },
            }
          },
        }),
      },
    }
  }

  async function fetchStub(url: string, manifestOverride?: unknown) {
    const name = url.split("/").pop()!
    if (name === "model.onnx") return new Response(new Uint8Array([1, 2, 3]), { status: 200 })
    if (name === "manifest.json") return new Response(JSON.stringify(manifestOverride ?? MANIFEST), { status: 200 })
    if (name === "tokenizer.json" || name === "tokenizer_config.json") return new Response("{}", { status: 200 })
    return new Response("missing", { status: 404 })
  }

  it("answers choice, noul, and score from batched logits", async () => {
    const adapter = await createDecisionSharedPrefixAdapter({
      source: "https://example.com/models/triage/",
      encode,
      ort: makeFakeOrt(doc => (doc === 0 ? [3, 2, 0.5, 0, 0] : [0, -2, 0.1, 0, 0])),
      fetch: (async (url: string | URL | Request) => fetchStub(String(url))) as typeof fetch,
    })

    const result = await adapter.decide({
      state: "charged twice, refund please",
      questions: {
        department: {
          type: "choice",
          instructions: "Which team?",
          criteria: { billing: "invoices", technical: "bugs" },
        },
        refund: { type: "noul", instructions: "Wants refund?", criteria: { true: "asks", false: "no" } },
        urgency: { type: "score", instructions: "How urgent?", criteria: ["0", "1"] },
      },
    })

    expect(result.answers.department.choice).toBe("billing")
    expect(result.answers.refund.noul).toBeGreaterThan(0.9)
    expect(result.answers.urgency.type).toBe("score")
  })

  it("rejects path traversal in manifest model_file and subdir", async () => {
    await expect(createDecisionSharedPrefixAdapter({
      source: "https://example.com/models/triage/",
      encode,
      ort: makeFakeOrt(() => [0, 0, 0, 0, 0]),
      fetch: (async (url: string | URL | Request) =>
        fetchStub(String(url), { ...MANIFEST, model_file: "../../secret.onnx" })) as typeof fetch,
    })).rejects.toThrow(/Unsafe/)

    await expect(createDecisionSharedPrefixAdapter({
      source: "my-org/my-decision-model",
      subdir: "../../etc",
      encode,
      ort: makeFakeOrt(() => [0]),
      fetch: (async (url: string | URL | Request) => fetchStub(String(url))) as typeof fetch,
    })).rejects.toThrow(/Unsafe/)
  })
})
