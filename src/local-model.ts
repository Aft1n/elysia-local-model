import { existsSync } from "node:fs"
import { dirname, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { createAsyncTokenQueue } from "./async-queue"
import { createTransformersProgressHandler, updateModelStatus } from "./model-status"
import { ConcurrencyLimiter, ServerModelPool } from "./server-limiter"
import { runPipelineStream } from "./stream-helper"
import type {
  LocalModelLimiterStats,
  LocalModelPipeline,
  LocalModelPipelineOptions,
  LocalModelPoolStats,
  LocalModelServerLimits,
  LocalModelStreamChunk,
  LocalModelStreamOptions,
  LocalModelTransferMode,
} from "./types"
import {
  applyLocalModelEnvironment,
  canUseServerWorkerForRuntime,
  ensurePreferredOnnxBackend,
  resolveModelDefinition,
  warnOnce,
  type ResolvedLocalModelConfig,
} from "./utils"

interface PipelineStore {
  modelCache: Map<string, Promise<LocalModelPipeline>>
  modelRefs: Map<Promise<LocalModelPipeline>, number>
  serverWorkerCache: Map<string, Promise<LocalModelPipeline>>
  serverWorkerRefs: Map<Promise<LocalModelPipeline>, number>
  limiters: Map<string, ConcurrencyLimiter>
  serverPool: ServerModelPool<LocalModelPipeline>
}

const pipelineStoreSymbol = Symbol.for("elysia-local-model:pipeline-store")

function getPipelineStore(): PipelineStore {
  const host = globalThis as Record<PropertyKey, unknown>
  if (!host[pipelineStoreSymbol]) {
    host[pipelineStoreSymbol] = {
      modelCache: new Map<string, Promise<LocalModelPipeline>>(),
      modelRefs: new Map<Promise<LocalModelPipeline>, number>(),
      serverWorkerCache: new Map<string, Promise<LocalModelPipeline>>(),
      serverWorkerRefs: new Map<Promise<LocalModelPipeline>, number>(),
      limiters: new Map<string, ConcurrencyLimiter>(),
      serverPool: new ServerModelPool<LocalModelPipeline>(),
    }
  }
  return host[pipelineStoreSymbol] as PipelineStore
}

const {
  modelCache,
  modelRefs,
  serverWorkerCache,
  serverWorkerRefs,
  limiters,
  serverPool,
} = getPipelineStore()

let nextServerRequestSeq = 0
const DEFAULT_SERVER_WORKER_TIMEOUT_MS = 120_000

type ServerWorkerMessage = {
  id: string
  requestId?: string
  ok?: boolean
  type: "run" | "stream-chunk" | "stream-end" | "dispose"
  result?: unknown
  token?: string
  error?: string
}

function cacheKey(name: string, task: string, model: string, cacheDir: string): string {
  return [name, task, model, cacheDir].join("::")
}

function getLimiter(key: string, limits?: LocalModelServerLimits): ConcurrencyLimiter | undefined {
  if (!limits?.maxConcurrency && !limits?.queueTimeoutMs) {
    return limiters.get(key)
  }
  const existing = limiters.get(key)
  if (existing) return existing
  const created = new ConcurrencyLimiter(limits.maxConcurrency, limits.queueTimeoutMs)
  limiters.set(key, created)
  return created
}

export function getLocalModelPoolStats(): LocalModelPoolStats {
  return serverPool.stats()
}

export function getLocalModelLimiterStats(): Record<string, LocalModelLimiterStats> {
  const out: Record<string, LocalModelLimiterStats> = {}
  for (const [key, limiter] of limiters) {
    out[key] = limiter.stats()
  }
  return out
}

export async function resetLocalModelCache(): Promise<void> {
  modelCache.clear()
  modelRefs.clear()
  serverWorkerCache.clear()
  serverWorkerRefs.clear()
  limiters.clear()
  await serverPool.reset()
}

export async function disposeLocalModel(name: string, config: ResolvedLocalModelConfig): Promise<void> {
  const def = resolveModelDefinition(name, config)
  const key = cacheKey(
    name,
    def.engine === "gguf" ? "gguf" : def.task,
    def.engine === "gguf" ? (def.source || def.model) : def.model,
    config.cacheDir,
  )

  const workerHandle = serverWorkerCache.get(key)
  if (workerHandle) {
    serverWorkerCache.delete(key)
    serverWorkerRefs.delete(workerHandle)
    serverPool.remove(key)
    await workerHandle.then(r => r.dispose?.(), () => {})
  }

  const modelHandle = modelCache.get(key)
  if (modelHandle) {
    modelCache.delete(key)
    modelRefs.delete(modelHandle)
    serverPool.remove(key)
    await modelHandle.then(r => r.dispose?.(), () => {})
  }
}

async function createPipelineRunner(
  name: string,
  task: string,
  model: string,
  options: Record<string, unknown>,
): Promise<LocalModelPipeline> {
  updateModelStatus(name, { status: "loading", device: "cpu", progress: 0, error: undefined })
  const progressHandler = createTransformersProgressHandler(name)
  const userProgress = typeof options.progress_callback === "function"
    ? (options.progress_callback as (event: unknown) => void)
    : undefined

  try {
    const { pipeline } = await import("@huggingface/transformers")
    const pipelineFactory = pipeline as unknown as (
      task: string,
      model: string,
      options?: Record<string, unknown>,
    ) => Promise<LocalModelPipeline>

    const loaded = await pipelineFactory(task, model, {
      ...options,
      progress_callback: (event: unknown) => {
        progressHandler(event as Parameters<typeof progressHandler>[0])
        userProgress?.(event)
      },
    })
    updateModelStatus(name, { status: "ready", device: "cpu", progress: 100, error: undefined })
    return loaded
  } catch (error) {
    updateModelStatus(name, {
      status: "error",
      error: error instanceof Error ? error.message : String(error),
    })
    throw error
  }
}

function resolveServerWorkerEntry(): string {
  const baseDir = dirname(fileURLToPath(import.meta.url))
  const jsEntry = resolve(baseDir, "./worker.js")
  if (existsSync(jsEntry)) return jsEntry

  const tsEntry = resolve(baseDir, "./worker.ts")
  if (existsSync(tsEntry)) return tsEntry

  throw new Error(
    "Server worker entry not found. Run `bun run build` so `dist/worker.js` exists, or pass `serverWorkerEntry` / disable `serverWorker`.",
  )
}

async function canUseServerWorkerRuntime(config: ResolvedLocalModelConfig): Promise<boolean> {
  if (!canUseServerWorkerForRuntime(config.runtime)) return false
  try {
    const mod = await import("node:worker_threads")
    return typeof mod.Worker === "function"
  } catch {
    return false
  }
}

function wrapRunnerWithGovernance(
  key: string,
  name: string,
  loaded: LocalModelPipeline,
  callOptions: LocalModelPipelineOptions,
  limits: LocalModelServerLimits | undefined,
  onDispose: () => Promise<void>,
): LocalModelPipeline {
  let disposed = false
  const limiter = getLimiter(key, limits)

  const executeRun = async (input: unknown, runtimeCallOptions?: Record<string, unknown>) =>
    loaded(input, {
      ...(callOptions as Record<string, unknown>),
      ...runtimeCallOptions,
    })

  const runWithLimits = async (...args: unknown[]) => {
    const input = args[0]
    const runtimeCallOptions = args[1] as Record<string, unknown> | undefined
    const signal = runtimeCallOptions?.signal as AbortSignal | undefined ?? callOptions.signal

    serverPool.beginRun(key)
    try {
      if (limiter) {
        return await limiter.run(() => executeRun(input, runtimeCallOptions), name, signal)
      }
      return await executeRun(input, runtimeCallOptions)
    } finally {
      serverPool.endRun(key, limits)
    }
  }

  const streamWithLimits = (input: unknown, streamOptions: LocalModelStreamOptions = {}) => {
    const mergedOptions: LocalModelStreamOptions = {
      ...(callOptions as Record<string, unknown>),
      ...streamOptions,
    }
    const queue = createAsyncTokenQueue<LocalModelStreamChunk>(mergedOptions.signal)
    if (mergedOptions.signal?.aborted) return queue

    void (async () => {
      serverPool.beginRun(key)
      try {
        const executeStream = async () => {
          const source = typeof loaded.stream === "function"
            ? loaded.stream(input, mergedOptions)
            : runPipelineStream(loaded, input, mergedOptions)
          for await (const chunk of source) {
            queue.push(chunk)
          }
          queue.close()
        }
        if (limiter) {
          await limiter.run(executeStream, name, mergedOptions.signal)
        } else {
          await executeStream()
        }
      } catch (error) {
        queue.fail(error)
      } finally {
        serverPool.endRun(key, limits)
      }
    })()

    return queue
  }

  return Object.assign(runWithLimits, {
    stream: streamWithLimits,
    dispose: async () => {
      if (disposed) return
      disposed = true
      await onDispose()
    },
  }) as LocalModelPipeline
}

function createServerWorkerRunner(
  name: string,
  task: string,
  model: string,
  options: Record<string, unknown>,
  cacheDir: string,
  config: ResolvedLocalModelConfig,
  callOptions: LocalModelPipelineOptions,
): Promise<LocalModelPipeline> {
  const key = cacheKey(name, task, model, cacheDir)
  let pending = serverWorkerCache.get(key)
  const timeoutMs = config.serverWorkerTimeoutMs ?? DEFAULT_SERVER_WORKER_TIMEOUT_MS

  if (!pending) {
    const workerPromise = (async () => {
      updateModelStatus(name, { status: "loading", device: "cpu", progress: 0, error: undefined })
      const workerEntry = config.serverWorkerEntry || resolveServerWorkerEntry()
      if (config.debug) {
        console.debug(`[elysia-local-model] using server worker for "${name}" (${task} -> ${model}) at ${workerEntry}`)
      }
      const { Worker } = await import("node:worker_threads")
      const worker = new Worker(workerEntry, {
        workerData: {
          id: key,
          task,
          model,
          options,
          cacheDir,
          allowRemoteModels: config.allowRemoteModels,
          allowLocalModels: config.allowLocalModels,
          debug: config.debug,
        },
      })

      const pendingRuns = new Map<
        string,
        {
          resolve: (value: unknown) => void
          reject: (reason?: unknown) => void
          timeout: ReturnType<typeof setTimeout>
        }
      >()
      const pendingStreams = new Map<
        string,
        {
          push: (chunk: LocalModelStreamChunk) => void
          close: () => void
          fail: (err: unknown) => void
        }
      >()

      const failPendingWork = (reason: string) => {
        const err = new Error(reason)
        for (const [, pendingRun] of pendingRuns) {
          clearTimeout(pendingRun.timeout)
          pendingRun.reject(err)
        }
        pendingRuns.clear()
        for (const [, stream] of pendingStreams) {
          stream.fail(err)
        }
        pendingStreams.clear()
      }

      const handleMessage = (message: ServerWorkerMessage) => {
        if (message.id !== key || !message.requestId) return

        if (message.type === "stream-chunk") {
          const stream = pendingStreams.get(message.requestId)
          if (stream && message.token) {
            stream.push({ token: message.token })
          }
          return
        }

        if (message.type === "stream-end") {
          const stream = pendingStreams.get(message.requestId)
          if (!stream) return
          pendingStreams.delete(message.requestId)
          if (message.ok) {
            stream.push({ token: "", done: true })
            stream.close()
          } else {
            stream.fail(new Error(message.error || "Server worker stream failed"))
          }
          return
        }

        if (message.type !== "run") return
        const pendingRun = pendingRuns.get(message.requestId)
        if (!pendingRun) return

        clearTimeout(pendingRun.timeout)
        pendingRuns.delete(message.requestId)

        if (message.ok) {
          pendingRun.resolve(message.result)
          return
        }

        pendingRun.reject(new Error(message.error || "Server worker model execution failed"))
      }

      worker.on("message", handleMessage)
      worker.once("error", (error) => {
        worker.off("message", handleMessage)
        serverWorkerCache.delete(key)
        serverPool.remove(key)
        const msg = error instanceof Error ? error.message : "Server worker crashed"
        updateModelStatus(name, { status: "error", error: msg })
        failPendingWork(msg)
      })
      worker.once("exit", (code) => {
        worker.off("message", handleMessage)
        serverWorkerCache.delete(key)
        serverPool.remove(key)
        if (code !== 0) {
          const msg = `Server worker exited with code ${code}`
          updateModelStatus(name, { status: "error", error: msg })
          failPendingWork(msg)
        }
      })

      const rawWorkerRunner = Object.assign(
        async (...args: unknown[]) =>
          new Promise((runResolve, runReject) => {
            const requestId = `${key}:${++nextServerRequestSeq}`
            const timeout = setTimeout(() => {
              pendingRuns.delete(requestId)
              runReject(new Error(`Server worker timed out for "${name}"`))
            }, timeoutMs)
            timeout.unref?.()

            pendingRuns.set(requestId, { resolve: runResolve, reject: runReject, timeout })
            const rawOpts = (args[1] as Record<string, unknown> | undefined) || {}
            const { transfer, signal: _signal, ...runOptions } = rawOpts as {
              transfer?: LocalModelTransferMode
              signal?: AbortSignal
            } & Record<string, unknown>
            worker.postMessage({
              type: "run",
              requestId,
              args: [args[0], runOptions],
              ...(transfer ? { transfer } : {}),
            })
          }),
        {
          stream: (input: unknown, streamOptions: LocalModelStreamOptions = {}) => {
            const { signal, ...rest } = streamOptions
            const requestId = `${key}:stream:${++nextServerRequestSeq}`
            const queue = createAsyncTokenQueue<LocalModelStreamChunk>(signal)
            if (signal?.aborted) return queue

            pendingStreams.set(requestId, queue)
            if (signal) {
              signal.addEventListener("abort", () => {
                pendingStreams.delete(requestId)
                try {
                  worker.postMessage({ type: "stream-abort", requestId })
                } catch {
                  // Ignore if worker already terminated.
                }
              }, { once: true })
            }
            worker.postMessage({ type: "stream", requestId, args: [input, rest] })
            return queue
          },
          dispose: async () => {
            failPendingWork("Server worker disposed")
            worker.off("message", handleMessage)
            serverWorkerCache.delete(key)
            serverPool.remove(key)
            try {
              worker.postMessage({ type: "dispose" })
            } catch {
              // Ignore if worker is already closed.
            }
            await worker.terminate()
          },
        },
      ) as LocalModelPipeline

      serverPool.register(key, rawWorkerRunner, async () => {
        serverWorkerRefs.delete(pending!)
        await rawWorkerRunner.dispose?.()
      }, config.serverLimits)

      updateModelStatus(name, { status: "ready", device: "cpu", progress: 100, error: undefined })
      return rawWorkerRunner
    })()

    pending = workerPromise.catch((error) => {
      if (serverWorkerCache.get(key) === pending) {
        serverWorkerCache.delete(key)
      }
      serverWorkerRefs.delete(pending!)
      serverPool.remove(key)
      updateModelStatus(name, {
        status: "error",
        error: error instanceof Error ? error.message : String(error),
      })
      throw error
    })

    serverWorkerCache.set(key, pending)
    serverWorkerRefs.set(pending, 1)
  } else {
    serverWorkerRefs.set(pending, (serverWorkerRefs.get(pending) ?? 0) + 1)
    serverPool.touch(key, config.serverLimits)
  }

  const handle = pending
  return handle.then(loaded =>
    wrapRunnerWithGovernance(key, name, loaded, callOptions, config.serverLimits, async () => {
      const holders = serverWorkerRefs.get(handle)
      if (holders === undefined) return
      if (holders > 1) {
        serverWorkerRefs.set(handle, holders - 1)
        return
      }
      serverWorkerRefs.delete(handle)
      if (serverWorkerCache.get(key) === handle) {
        serverWorkerCache.delete(key)
      }
      serverPool.remove(key)
      await loaded.dispose?.()
    }),
  )
}

/**
 * Load (and cache) the runner behind a configured model alias (`transformers`
 * or `gguf`). Returns a callable with `.stream()` and ref-counted `.dispose()`.
 */
export async function loadLocalModel(
  name: string,
  config: ResolvedLocalModelConfig,
  callOptions: LocalModelPipelineOptions = {},
): Promise<LocalModelPipeline> {
  const definition = resolveModelDefinition(name, config)
  const cacheDir = config.cacheDir

  if (definition.engine === "gguf") {
    const source = definition.source || definition.model
    const key = cacheKey(name, "gguf", source, cacheDir)
    let pending = modelCache.get(key)

    if (!pending) {
      pending = (async () => {
        const { createGgufRunner } = await import("./engines/gguf")
        const loaded = await createGgufRunner({
          name,
          source,
          cacheDir,
          integrity: definition.integrity,
          engineOptions: definition.engineOptions,
        })
        serverPool.register(key, loaded, async () => {
          modelRefs.delete(pending!)
          if (modelCache.get(key) === pending) modelCache.delete(key)
          await loaded.dispose?.()
        }, config.serverLimits)
        return loaded
      })().catch((error) => {
        if (modelCache.get(key) === pending) modelCache.delete(key)
        modelRefs.delete(pending!)
        serverPool.remove(key)
        throw error
      })
      modelCache.set(key, pending)
      modelRefs.set(pending, 1)
    } else {
      modelRefs.set(pending, (modelRefs.get(pending) ?? 0) + 1)
      serverPool.touch(key, config.serverLimits)
    }

    const handle = pending
    const loaded = await handle
    return wrapRunnerWithGovernance(key, name, loaded, callOptions, config.serverLimits, async () => {
      const holders = modelRefs.get(handle)
      if (holders === undefined) return
      if (holders > 1) {
        modelRefs.set(handle, holders - 1)
        return
      }
      modelRefs.delete(handle)
      if (modelCache.get(key) === handle) modelCache.delete(key)
      serverPool.remove(key)
      await loaded.dispose?.()
    })
  }

  await ensurePreferredOnnxBackend(config.runtime)

  if (config.serverWorker) {
    if (!(await canUseServerWorkerRuntime(config))) {
      warnOnce(
        `[elysia-local-model] serverWorker is enabled for ${config.runtime}, but worker threads are not available. Falling back to the main server thread.`,
      )
    } else {
      return createServerWorkerRunner(
        name,
        definition.task,
        definition.model,
        definition.options || {},
        cacheDir,
        config,
        callOptions,
      )
    }
  }

  await applyLocalModelEnvironment(config)

  const key = cacheKey(name, definition.task, definition.model, cacheDir)
  let pending = modelCache.get(key)

  if (!pending) {
    pending = createPipelineRunner(name, definition.task, definition.model, definition.options || {}).then((loaded) => {
      serverPool.register(key, loaded, async () => {
        modelRefs.delete(pending!)
        if (modelCache.get(key) === pending) modelCache.delete(key)
        await loaded.dispose?.()
      }, config.serverLimits)
      return loaded
    }).catch((error) => {
      if (modelCache.get(key) === pending) {
        modelCache.delete(key)
      }
      modelRefs.delete(pending!)
      serverPool.remove(key)
      throw error
    })
    modelCache.set(key, pending)
    modelRefs.set(pending, 1)
  } else {
    modelRefs.set(pending, (modelRefs.get(pending) ?? 0) + 1)
    serverPool.touch(key, config.serverLimits)
  }

  const handle = pending
  const loaded = await handle

  return wrapRunnerWithGovernance(key, name, loaded, callOptions, config.serverLimits, async () => {
    const holders = modelRefs.get(handle)
    if (holders === undefined) return
    if (holders > 1) {
      modelRefs.set(handle, holders - 1)
      return
    }
    modelRefs.delete(handle)
    if (modelCache.get(key) === handle) {
      modelCache.delete(key)
    }
    serverPool.remove(key)
    await loaded.dispose?.()
  })
}
