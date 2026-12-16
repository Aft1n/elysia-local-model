import { afterEach, describe, expect, it } from "bun:test"
import { createGgufRunner, resolveGgufSource } from "../src/engines/gguf"
import { getModelStatus, resetModelStatuses } from "../src/model-status"

afterEach(() => {
  resetModelStatuses()
})

describe("GGUF server engine", () => {
  it("resolves local paths, URLs, and HF GGUF shorthands while blocking traversal", () => {
    expect(resolveGgufSource("./models/qwen.gguf")).toEqual({
      isRemote: false,
      location: "./models/qwen.gguf",
      assetName: "qwen.gguf",
    })
    expect(resolveGgufSource("Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-q4.gguf")).toEqual({
      isRemote: true,
      location: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-q4.gguf",
      assetName: "qwen2.5-0.5b-q4.gguf",
    })
    expect(resolveGgufSource("Qwen/Qwen2.5-0.5B-Instruct-GGUF@v1/qwen2.5-0.5b-q4.gguf")).toEqual({
      isRemote: true,
      location: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/v1/qwen2.5-0.5b-q4.gguf",
      assetName: "qwen2.5-0.5b-q4.gguf",
    })
    expect(() => resolveGgufSource("Qwen/Repo/../../etc/passwd")).toThrow(/Unsafe/)
  })

  it("runs server inference, streaming, status tracking, and disposal via node-llama-cpp", async () => {
    let disposedCtx = 0
    let disposedModel = 0

    const runner = await createGgufRunner({
      name: "localLlm",
      source: "./models/local.gguf",
      loadModule: async () => ({
        getLlama: async () => ({
          loadModel: async () => ({
            createContext: async () => ({
              getSequence: () => ({}),
              dispose: async () => { disposedCtx += 1 },
            }),
            dispose: async () => { disposedModel += 1 },
          }),
        }),
        LlamaChatSession: class {
          async prompt(_text: string, opts?: { onTextChunk?: (c: string) => void }) {
            if (opts?.onTextChunk) {
              opts.onTextChunk("One ")
              opts.onTextChunk("Two")
            }
            return "One Two"
          }
        },
      }),
    })

    expect(getModelStatus("localLlm")).toMatchObject({
      name: "localLlm",
      status: "ready",
      device: "native",
      progress: 100,
    })
    expect(await runner("hi")).toBe("One Two")

    const streamed: string[] = []
    for await (const chunk of runner.stream!("hi")) {
      if (chunk.token) streamed.push(chunk.token)
    }
    expect(streamed).toEqual(["One ", "Two"])

    await runner.dispose?.()
    expect(disposedCtx).toBe(1)
    expect(disposedModel).toBe(1)
  })
})
