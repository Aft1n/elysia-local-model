import { LocalModelConfigError } from "./errors"
import type {
  DecisionModelLoadOptions,
  DecisionModelRegistry,
  LocalModelConfig,
  LocalModelDefinition,
  LocalModelModelRegistry,
  LocalModelPipelineLoadOptions,
  LocalModelPrewarmTargets,
  LocalModelRuntime,
  LocalModelServerLimits,
  LocalModelSupportedRuntime,
  LocalModelTask,
} from "./types"

export interface ResolvedLocalModelConfig {
  name: string
  runtime: LocalModelSupportedRuntime
  models: LocalModelModelRegistry
  decisionModels: DecisionModelRegistry
  cacheDir: string
  allowRemoteModels: boolean
  allowLocalModels: boolean
  defaultTask: LocalModelTask
  prewarm: LocalModelPrewarmTargets
  serverWorker: boolean
  serverWorkerEntry?: string
  serverWorkerTimeoutMs?: number
  serverLimits?: LocalModelServerLimits
  disposeOnStop: boolean
  healthRoute: boolean | string
  macros: boolean
  debug: boolean
}

const warnedMessages = new Set<string>()
let onnxBackendPromise: Promise<void> | null = null
let lastEnvFingerprint: string | null = null

export function warnOnce(message: string): void {
  if (warnedMessages.has(message)) return
  warnedMessages.add(message)
  console.warn(message)
}

function readEnvValue(name: string): string | undefined {
  const processValue = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env?.[name]
  if (typeof processValue === "string" && processValue.trim()) {
    return processValue.trim()
  }

  const deno = globalThis as { Deno?: { env?: { get?: (key: string) => string | undefined } } }
  try {
    const denoValue = deno.Deno?.env?.get?.(name)
    if (typeof denoValue === "string" && denoValue.trim()) {
      return denoValue.trim()
    }
  } catch {
    // Deno.env can throw when env permissions are restricted.
  }

  return undefined
}

export function detectLocalModelRuntime(runtime: LocalModelRuntime = "auto"): LocalModelSupportedRuntime {
  if (runtime !== "auto") {
    return runtime
  }

  const bun = globalThis as { Bun?: unknown; process?: { versions?: { bun?: string } } }
  if (bun.Bun || bun.process?.versions?.bun) {
    return "bun"
  }

  const deno = globalThis as { Deno?: { version?: { deno?: string } } }
  if (deno.Deno?.version?.deno) {
    return "deno"
  }

  return "node"
}

export function resolveCacheDir(cacheDir?: string): string {
  if (cacheDir?.trim()) return cacheDir.trim()
  return readEnvValue("ELYSIA_LOCAL_MODEL_CACHE_DIR") || "./.ai-models"
}

export function canUseServerWorkerForRuntime(runtime: LocalModelSupportedRuntime): boolean {
  return runtime === "node" || runtime === "bun" || runtime === "deno"
}

export function resolveLocalModelConfig(config?: LocalModelConfig): ResolvedLocalModelConfig {
  return {
    name: config?.name?.trim() || "elysia-local-model",
    runtime: detectLocalModelRuntime(config?.runtime ?? "auto"),
    allowRemoteModels: config?.allowRemoteModels ?? true,
    allowLocalModels: config?.allowLocalModels ?? true,
    cacheDir: resolveCacheDir(config?.cacheDir),
    defaultTask: config?.defaultTask ?? "feature-extraction",
    prewarm: config?.prewarm ?? config?.serverPrewarm ?? false,
    serverWorker: config?.serverWorker ?? false,
    serverWorkerEntry: config?.serverWorkerEntry,
    serverWorkerTimeoutMs: config?.serverWorkerTimeoutMs,
    serverLimits: config?.serverLimits,
    disposeOnStop: config?.disposeOnStop ?? true,
    healthRoute: config?.healthRoute ?? false,
    macros: config?.macros ?? true,
    debug: config?.debug ?? false,
    models: config?.models ?? {},
    decisionModels: config?.decisionModels ?? {},
  }
}

export function resolvePrewarmPlan(
  prewarm: LocalModelPrewarmTargets | undefined,
  models: Record<string, unknown>,
  decisionModels: Record<string, unknown>,
): { models: string[]; decisionModels: string[] } {
  if (!prewarm) return { models: [], decisionModels: [] }
  if (prewarm === true) {
    return {
      models: Object.keys(models),
      decisionModels: Object.keys(decisionModels),
    }
  }
  if (Array.isArray(prewarm)) {
    return { models: prewarm, decisionModels: [] }
  }
  return {
    models:
      prewarm.models === true
        ? Object.keys(models)
        : Array.isArray(prewarm.models)
          ? prewarm.models
          : [],
    decisionModels:
      prewarm.decisionModels === true
        ? Object.keys(decisionModels)
        : Array.isArray(prewarm.decisionModels)
          ? prewarm.decisionModels
          : [],
  }
}

/**
 * Apply Transformers.js environment settings lazily and skip redundant mutations
 * when the resolved values already match the previous configuration.
 */
export async function applyLocalModelEnvironment(
  config: Pick<ResolvedLocalModelConfig, "cacheDir" | "allowRemoteModels" | "allowLocalModels">,
): Promise<void> {
  const cacheDir = resolveCacheDir(config.cacheDir)
  const fingerprint = `${cacheDir}::${config.allowRemoteModels}::${config.allowLocalModels}`
  if (lastEnvFingerprint === fingerprint) return

  const { env } = await import("@huggingface/transformers")
  env.cacheDir = cacheDir
  env.localModelPath = cacheDir
  env.allowRemoteModels = config.allowRemoteModels
  env.allowLocalModels = config.allowLocalModels
  lastEnvFingerprint = fingerprint
}

/**
 * Registers native `onnxruntime-node` once so Transformers.js prefers it over
 * WASM, falling back cleanly if the native addon is unavailable.
 */
export async function ensurePreferredOnnxBackend(
  runtime: LocalModelSupportedRuntime = detectLocalModelRuntime(),
): Promise<void> {
  if (onnxBackendPromise) return onnxBackendPromise

  onnxBackendPromise = (async () => {
    try {
      const symbol = Symbol.for("onnxruntime")
      if (symbol in globalThis) return
      const ort = await import("onnxruntime-node")
      const backend = (ort as { default?: unknown }).default ?? ort
      ;(globalThis as Record<PropertyKey, unknown>)[symbol] = backend
    } catch {
      warnOnce(
        `[elysia-local-model] onnxruntime-node is not available in ${runtime}; falling back to the default Transformers.js backend.`,
      )
    }
  })()

  return onnxBackendPromise
}

export function resolveModelDefinition(
  name: string,
  config: ResolvedLocalModelConfig,
  loadOptions?: LocalModelPipelineLoadOptions,
): LocalModelDefinition & { task: string; model: string } {
  const registryEntry = config.models[name]

  if (!registryEntry) {
    throw new LocalModelConfigError(`Local model "${name}" is not defined in the elysia-local-model config.`)
  }

  return {
    ...registryEntry,
    task: registryEntry.task || config.defaultTask,
    model: registryEntry.model || registryEntry.source || name,
    options: {
      ...registryEntry.options,
      ...loadOptions,
    },
  }
}

export function resolveDecisionModelDefinition(
  name: string,
  config: ResolvedLocalModelConfig,
  overrides?: Partial<DecisionModelLoadOptions>,
): DecisionModelLoadOptions {
  const registryEntry = config.decisionModels[name]

  if (!registryEntry) {
    throw new LocalModelConfigError(`Decision model "${name}" is not defined in the elysia-local-model config.`)
  }

  if (!registryEntry.source || typeof registryEntry.source !== "string" || !registryEntry.source.trim()) {
    throw new LocalModelConfigError(`Decision model "${name}" must declare a non-empty "source" in the config.`)
  }

  return {
    ...registryEntry,
    ...overrides,
    source: overrides?.source || registryEntry.source,
  }
}
