import { createAsyncTokenQueue } from "../async-queue"
import { ensureCachedRemoteFile } from "../decision/decision-cache"
import { DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS } from "../decision/decision-ort"
import { assertSafeRelativePath, hasUnsafePathSegment, isHttpUrl } from "../decision/decision-source"
import { updateModelStatus } from "../model-status"
import type { LocalModelRunner, LocalModelStreamChunk, LocalModelStreamOptions } from "../types"

export interface NodeLlamaContextLike {
  getSequence(): unknown
  dispose?(): Promise<void> | void
}

export interface NodeLlamaModelLike {
  createContext(options?: Record<string, unknown>): Promise<NodeLlamaContextLike>
  dispose?(): Promise<void> | void
}

export interface NodeLlamaSessionLike {
  prompt(text: string, options?: Record<string, unknown>): Promise<string>
}

export interface NodeLlamaModuleLike {
  getLlama(options?: Record<string, unknown>): Promise<{
    loadModel(options: { modelPath: string } & Record<string, unknown>): Promise<NodeLlamaModelLike>
  }>
  LlamaChatSession: new (options: { contextSequence: unknown }) => NodeLlamaSessionLike
}

export interface GgufEngineOptions {
  name?: string
  source: string
  cacheDir?: string
  integrity?: string
  fetch?: typeof fetch
  engineOptions?: Record<string, unknown>
  /** Optional loader hook (useful for custom builds or tests). */
  loadModule?: () => Promise<NodeLlamaModuleLike>
}

/**
 * Resolve a GGUF `source` into either a local filesystem path or a download URL.
 * Supports local paths (`./model.gguf`), `https://...`, or Hugging Face file
 * shorthands (`owner/repo/model.gguf` or `owner/repo@rev/model.gguf`).
 */
export function resolveGgufSource(source: string): { isRemote: boolean; location: string; assetName: string } {
  const trimmed = source.trim()
  if (!trimmed) {
    throw new Error("GGUF model source must be non-empty.")
  }

  if (isHttpUrl(trimmed)) {
    const assetName = trimmed.split("?")[0]?.split("/").pop() || "model.gguf"
    return { isRemote: true, location: trimmed, assetName }
  }

  // Local path forms stay local.
  if (/^[./\\~]/.test(trimmed) || trimmed.includes("\\")) {
    const assetName = trimmed.split(/[/\\]/).pop() || "model.gguf"
    return { isRemote: false, location: trimmed, assetName }
  }

  if (trimmed.includes("://")) {
    throw new Error(`Unsupported GGUF source protocol in "${source}".`)
  }

  const slashParts = trimmed.split("/")
  if (slashParts.length < 3) {
    throw new Error(
      `Invalid Hugging Face GGUF source "${source}". Expected "owner/repo/file.gguf" (or a local path / https:// URL).`,
    )
  }

  const owner = slashParts[0]!
  const repoAndRev = slashParts[1]!
  const filePath = slashParts.slice(2).join("/")
  const [repo, rev = "main"] = repoAndRev.split("@") as [string, string | undefined]

  if (
    hasUnsafePathSegment(owner)
    || hasUnsafePathSegment(repo)
    || hasUnsafePathSegment(rev)
    || hasUnsafePathSegment(filePath)
  ) {
    throw new Error(`Unsafe path segment in GGUF source "${source}".`)
  }

  const safeFile = assertSafeRelativePath(filePath, "GGUF file")
  const assetName = safeFile.split("/").pop() || "model.gguf"
  return {
    isRemote: true,
    location: `https://huggingface.co/${owner}/${repo}/resolve/${rev}/${safeFile}`,
    assetName,
  }
}

async function resolveServerGgufPath(options: GgufEngineOptions): Promise<string> {
  const resolved = resolveGgufSource(options.source)
  if (!resolved.isRemote) return resolved.location

  return ensureCachedRemoteFile({
    url: resolved.location,
    assetName: resolved.assetName,
    isPrimaryModel: true,
    cache: true,
    cacheDir: options.cacheDir?.trim() || "./.ai-models",
    namespace: "gguf-models",
    integrity: options.integrity,
    fetchImpl: options.fetch,
    timeoutMs: DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS,
    context: "GGUF model",
  })
}

async function importNodeLlama(): Promise<NodeLlamaModuleLike> {
  const pkg = "node-llama-cpp"
  try {
    return (await import(pkg)) as NodeLlamaModuleLike
  } catch (cause) {
    throw new Error(
      "Server GGUF models require the optional peer dependency `node-llama-cpp`. Install it to run `.gguf` models.",
      { cause },
    )
  }
}

/**
 * Create a server GGUF runner backed by `node-llama-cpp`.
 */
export async function createGgufRunner(
  options: GgufEngineOptions,
  callOptions: Record<string, unknown> = {},
): Promise<LocalModelRunner> {
  const statusKey = options.name || options.source
  updateModelStatus(statusKey, { status: "loading", device: "native", progress: 0, error: undefined })

  try {
    const llamaMod = await (options.loadModule ? options.loadModule() : importNodeLlama())
    const modelPath = await resolveServerGgufPath(options)
    const llama = await llamaMod.getLlama()
    const model = await llama.loadModel({
      modelPath,
      ...options.engineOptions,
    })
    const context = await model.createContext()
    const session = new llamaMod.LlamaChatSession({
      contextSequence: context.getSequence(),
    })

    updateModelStatus(statusKey, { status: "ready", device: "native", progress: 100, error: undefined })

    return Object.assign(
      async (...args: unknown[]) => {
        const prompt = String(args[0] ?? "")
        const runOpts = {
          ...callOptions,
          ...(args[1] as Record<string, unknown> | undefined),
        }
        return session.prompt(prompt, runOpts)
      },
      {
        stream: (input: unknown, streamOptions: LocalModelStreamOptions = {}) => {
          const { signal, ...rest } = { ...callOptions, ...streamOptions }
          const queue = createAsyncTokenQueue<LocalModelStreamChunk>(signal)
          if (signal?.aborted) return queue

          void (async () => {
            try {
              await session.prompt(String(input ?? ""), {
                ...rest,
                ...(signal ? { signal } : {}),
                onTextChunk: (token: string) => {
                  if (token) queue.push({ token })
                },
              })
              queue.push({ token: "", done: true })
              queue.close()
            } catch (error) {
              queue.fail(error)
            }
          })()

          return queue
        },
        dispose: async () => {
          await context.dispose?.()
          await model.dispose?.()
        },
      },
    ) as LocalModelRunner
  } catch (error) {
    updateModelStatus(statusKey, {
      status: "error",
      error: error instanceof Error ? error.message : String(error),
    })
    throw error
  }
}
