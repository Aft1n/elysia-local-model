import type {
  DecisionDecideOptions,
  DecisionModelLoadOptions,
  DecisionQuestionMap,
  DecisionRequest,
  DecisionResult,
  LocalModelLimiterStats,
  LocalModelPoolStats,
  LocalModelServerLimits,
} from "./types"
import { createDecisionAdapter, type DecisionAdapterFactory } from "./decision/decision-adapter"
import {
  decisionSessionKey,
  getDecisionSession,
  releaseDecisionSession,
  resetDecisionSessions,
} from "./decision/decision-session"
import { ConcurrencyLimiter, ServerModelPool } from "./server-limiter"
import { resolveDecisionModelDefinition, type ResolvedLocalModelConfig } from "./utils"

export type { DecisionAdapterFactory }

interface DecisionPoolStore {
  decisionPool: ServerModelPool<unknown>
  decisionLimiters: Map<string, ConcurrencyLimiter>
}

const decisionPoolSymbol = Symbol.for("elysia-local-model:decision-pool")

function getDecisionPoolStore(): DecisionPoolStore {
  const host = globalThis as Record<PropertyKey, unknown>
  if (!host[decisionPoolSymbol]) {
    host[decisionPoolSymbol] = {
      decisionPool: new ServerModelPool<unknown>(),
      decisionLimiters: new Map<string, ConcurrencyLimiter>(),
    }
  }
  return host[decisionPoolSymbol] as DecisionPoolStore
}

const { decisionPool, decisionLimiters } = getDecisionPoolStore()

function getDecisionLimiter(key: string, limits?: LocalModelServerLimits): ConcurrencyLimiter | undefined {
  if (!limits?.maxConcurrency && !limits?.queueTimeoutMs) {
    return decisionLimiters.get(key)
  }
  let limiter = decisionLimiters.get(key)
  if (!limiter) {
    limiter = new ConcurrencyLimiter(limits.maxConcurrency, limits.queueTimeoutMs)
    decisionLimiters.set(key, limiter)
  }
  return limiter
}

export function getDecisionPoolStats(): LocalModelPoolStats {
  return decisionPool.stats()
}

export function getDecisionLimiterStats(): Record<string, LocalModelLimiterStats> {
  const out: Record<string, LocalModelLimiterStats> = {}
  for (const [key, limiter] of decisionLimiters) {
    out[key] = limiter.stats()
  }
  return out
}

export async function resetDecisionModelCache(): Promise<void> {
  decisionLimiters.clear()
  await decisionPool.reset()
  await resetDecisionSessions()
}

export interface DecisionModelOverrides {
  source?: string
  /** Custom runtime, replacing the configured adapter for this call. */
  adapter?: DecisionAdapterFactory
}

export interface ServerDecisionModel {
  readonly definition: DecisionModelLoadOptions
  decide<const TQuestions extends DecisionQuestionMap>(
    request: DecisionRequest<TQuestions>,
    options?: DecisionDecideOptions,
  ): Promise<DecisionResult<TQuestions>>
  dispose(): Promise<void>
}

/**
 * Load (and cache) the adapter behind a configured decision model alias.
 * Sessions are cached per resolved definition, so repeated calls share one
 * loaded ONNX session; `dispose()` releases it on the last holder.
 */
export async function getDecisionModel(
  name: string,
  config: ResolvedLocalModelConfig,
  overrides: DecisionModelOverrides = {},
): Promise<ServerDecisionModel> {
  const baseDefinition = resolveDecisionModelDefinition(
    name,
    config,
    overrides.source ? { source: overrides.source } : {},
  )
  const definition: DecisionModelLoadOptions = baseDefinition.cache && !baseDefinition.cacheDir
    ? { ...baseDefinition, cacheDir: config.cacheDir }
    : baseDefinition

  const key = decisionSessionKey(name, definition, overrides.adapter)
  const limits = config.serverLimits
  const session = getDecisionSession(key, () =>
    createDecisionAdapter(definition, overrides.adapter, { allowCustomSpecifier: true }).then((loaded) => {
      if (limits?.maxLoadedModels || limits?.idleTimeoutMs) {
        decisionPool.register(
          key,
          loaded,
          async () => {
            releaseDecisionSession(key, session)
            await loaded.dispose?.()
          },
          limits,
        )
      }
      return loaded
    }),
  )
  if (limits?.maxLoadedModels || limits?.idleTimeoutMs) {
    decisionPool.touch(key, limits)
  }

  const adapter = await session
  const limiter = getDecisionLimiter(key, limits)
  let disposed = false

  return {
    definition,
    decide: async <const TQuestions extends DecisionQuestionMap>(
      request: DecisionRequest<TQuestions>,
      decideOptions?: DecisionDecideOptions,
    ) => {
      decisionPool.beginRun(key)
      try {
        if (limiter) {
          return await limiter.run(
            () => adapter.decide(request, decideOptions),
            name,
            decideOptions?.signal,
          )
        }
        return await adapter.decide(request, decideOptions)
      } finally {
        decisionPool.endRun(key, limits)
      }
    },
    dispose: async () => {
      if (disposed) return
      disposed = true
      if (releaseDecisionSession(key, session)) {
        decisionPool.remove(key)
        await adapter.dispose?.()
      }
    },
  }
}
