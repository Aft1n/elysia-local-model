import { afterEach, describe, expect, it } from "bun:test"
import { createAsyncTokenQueue } from "../src/async-queue"
import { createTransformersProgressHandler, getModelStatus, resetModelStatuses } from "../src/model-status"
import { serializeWorkerResult, serializeWorkerTransferable } from "../src/serialize"
import { runPipelineStream } from "../src/stream-helper"
import type { LocalModelPipeline } from "../src/types"

afterEach(() => {
  resetModelStatuses()
})

describe("AsyncQueue & runPipelineStream", () => {
  it("streams items in FIFO order and honors AbortSignal", async () => {
    const queue = createAsyncTokenQueue<number>()
    for (let i = 0; i < 150; i += 1) queue.push(i)
    queue.close()

    const received: number[] = []
    for await (const item of queue) received.push(item)
    expect(received).toHaveLength(150)
    expect(received[0]).toBe(0)
    expect(received[149]).toBe(149)

    const ac = new AbortController()
    const abortedQueue = createAsyncTokenQueue<string>(ac.signal)
    ac.abort(new Error("stopped"))
    const iter = abortedQueue[Symbol.asyncIterator]()
    await expect(iter.next()).rejects.toThrow("stopped")
  })

  it("falls back to single-chunk text output when pipeline has no tokenizer", async () => {
    const pipeline: LocalModelPipeline = async () => [{ generated_text: "hello world" }]
    const tokens: string[] = []
    for await (const chunk of runPipelineStream(pipeline, "prompt")) {
      if (chunk.token) tokens.push(chunk.token)
    }
    expect(tokens).toEqual(["hello world"])
  })
})

describe("serializeWorkerResult & serializeWorkerTransferable", () => {
  it("converts typed arrays into plain arrays and handles circular refs", () => {
    expect(serializeWorkerResult(new Float32Array([1, 2, 3]))).toEqual([1, 2, 3])
    const cyclic: Record<string, unknown> = { ok: true }
    cyclic.self = cyclic
    expect(serializeWorkerResult(cyclic)).toEqual({ ok: true, self: "[Circular]" })
    expect(serializeWorkerResult(new BigInt64Array([1n, 2n]))).toEqual([1, 2])
    const buf = new Uint8Array([4, 5, 6]).buffer
    expect(serializeWorkerResult(new DataView(buf))).toEqual([4, 5, 6])
  })

  it("collects standalone ArrayBuffers for zero-copy transferable worker replies", () => {
    const slab = new Float32Array([10, 20, 30, 40]).buffer
    const subView = new Float32Array(slab, 4, 2) // [20, 30]
    const { value, transfer } = serializeWorkerTransferable({ data: subView, dims: [1, 2] })
    const out = value as { data: Float32Array; dims: number[] }
    expect(out.data instanceof Float32Array).toBe(true)
    expect(Array.from(out.data)).toEqual([20, 30])
    expect(transfer).toHaveLength(1)
    expect(transfer[0]).toBe(out.data.buffer as ArrayBuffer)
    expect(transfer[0]).not.toBe(slab)
  })
})

describe("model status progress aggregation", () => {
  it("aggregates multi-file progress bytes and marks ready", () => {
    const onProgress = createTransformersProgressHandler("embed")
    onProgress({ status: "progress", file: "model.onnx", loaded: 50, total: 100 })
    onProgress({ status: "progress", file: "tokenizer.json", loaded: 50, total: 100 })
    expect(getModelStatus("embed")).toMatchObject({
      name: "embed",
      status: "loading",
      progress: 50,
      loadedBytes: 100,
      totalBytes: 200,
    })

    onProgress({ status: "done", file: "model.onnx" })
    expect(getModelStatus("embed").progress).toBe(75)

    onProgress({ status: "ready" })
    expect(getModelStatus("embed").status).toBe("ready")
    expect(getModelStatus("embed").progress).toBe(100)
  })
})
