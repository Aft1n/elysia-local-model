import { createHash } from "node:crypto"
import { Elysia, sse, status } from "elysia"
import {
  getDecisionLimiterStats,
  getDecisionModel,
  getDecisionPoolStats,
  resetDecisionModelCache,
  type DecisionModelOverrides,
  type ServerDecisionModel,
} from "./decision-model"
import { LocalModelQueueTimeoutError } from "./errors"
import {
  disposeLocalModel,
  getLocalModelLimiterStats,
  getLocalModelPoolStats,
  loadLocalModel,
  resetLocalModelCache,
} from "./local-model"
import { getAllModelStatuses, getModelStatus } from "./model-status"
import { runPipelineStream } from "./stream-helper"
import type {
  CallOptionsOfModel,
  DecisionAliasOf,
  DecisionDecideOptions,
  DecisionQuestionMap,
  DecisionRequest,
  DecisionResult,
  LocalModelConfig,
  LocalModelPrewarmTargets,
  LocalModelRuntimeStats,
  LocalModelSseOptions,
  LocalModelStatusSnapshot,
  LocalModelStreamChunk,
  LocalModelStreamOptions,
  ModelAliasOf,
  ResolvedModelForConfig,
} from "./types"
import { resolveLocalModelConfig, resolvePrewarmPlan } from "./utils"

export interface LocalModelApi<TConfig extends LocalModelConfig = LocalModelConfig> {
  /** Cached pipeline or GGUF runner behind a configured alias. */
  get<TName extends ModelAliasOf<TConfig>>(
    name: TName,
    callOptions?: CallOptionsOfModel<TConfig, TName>,
  ): Promise<ResolvedModelForConfig<TConfig, TName>>

  /** Load the alias's runner and execute one input through it. */
  run<TName extends ModelAliasOf<TConfig>>(
    name: TName,
    input: unknown,
    callOptions?: CallOptionsOfModel<TConfig, TName>,
  ): Promise<unknown>

  /** Stream tokens from a configured model alias (`TextStreamer` / GGUF stream). */
  stream<TName extends ModelAliasOf<TConfig>>(
    name: TName,
    input: unknown,
    options?: LocalModelStreamOptions,
  ): AsyncIterable<LocalModelStreamChunk>

  /** Stream tokens formatted as native Elysia `sse(...)` frames. */
  sse<TName extends ModelAliasOf<TConfig>>(
    name: TName,
    input: unknown,
    options?: LocalModelSseOptions,
  ): AsyncGenerator<ReturnType<typeof sse<{ event?: string; data: unknown }>>, void, unknown>

  /** Cached decision model adapter behind a configured `decisionModels` alias. */
  decision(
    name: DecisionAliasOf<TConfig>,
    overrides?: DecisionModelOverrides,
  ): Promise<ServerDecisionModel>

  /** One-shot typed decision evaluation using the cached session without premature disposal. */
  decide<const TQuestions extends DecisionQuestionMap>(
    name: DecisionAliasOf<TConfig>,
    request: DecisionRequest<TQuestions>,
    options?: DecisionDecideOptions & DecisionModelOverrides,
  ): Promise<DecisionResult<TQuestions>>

  /** Warm configured or explicitly listed models and decision models. */
  prewarm(targets?: LocalModelPrewarmTargets): Promise<void>

  /** Current load status snapshot for one alias, or all tracked aliases when omitted. */
  status(): Record<string, LocalModelStatusSnapshot>
  status(name: ModelAliasOf<TConfig>): LocalModelStatusSnapshot

  /** Live runtime, pool, and concurrency limiter metrics. */
  stats(): LocalModelRuntimeStats

  /** Dispose a specific model alias, or reset all cached pipelines and decision sessions. */
  dispose(name?: ModelAliasOf<TConfig>): Promise<void>
}

function buildPluginSeed(config: LocalModelConfig): string {
  const payload = {
    cacheDir: config.cacheDir,
    allowRemoteModels: config.allowRemoteModels,
    allowLocalModels: config.allowLocalModels,
    defaultTask: config.defaultTask,
    serverWorker: config.serverWorker,
    healthRoute: config.healthRoute,
    models: config.models,
    decisionModels: config.decisionModels
      ? Object.fromEntries(
          Object.entries(config.decisionModels).map(([k, v]) => [
            k,
            {
              source: v.source,
              revision: v.revision,
              subdir: v.subdir,
              cache: v.cache,
              cacheDir: v.cacheDir,
              integrity: v.integrity,
              adapter: v.adapter,
              tokenizer: v.tokenizer,
              outputMap: v.outputMap,
              maxTokens: v.maxTokens,
            },
          ]),
        )
      : undefined,
  }
  return createHash("sha256").update(JSON.stringify(payload)).digest("hex").slice(0, 16)
}

/**
 * Elysia v2 plugin for running local Hugging Face Transformers, ONNX Decision Models,
 * and GGUF models in-process or on worker threads with concurrency & memory governance.
 */
export const localModel = <const TConfig extends LocalModelConfig = LocalModelConfig>(
  config: TConfig = {} as TConfig,
) => {
  const resolved = resolveLocalModelConfig(config)
  const seed = buildPluginSeed(config)

  const api: LocalModelApi<TConfig> = {
    get: (name, callOptions) =>
      loadLocalModel(name, resolved, callOptions as Record<string, unknown>) as Promise<
        ResolvedModelForConfig<TConfig, typeof name>
      >,

    run: async (name, input, callOptions) => {
      const runner = await loadLocalModel(name, resolved, callOptions as Record<string, unknown>)
      return runner(input, callOptions as Record<string, unknown>)
    },

    stream: (name, input, options = {}) => {
      async function* iterate(): AsyncGenerator<LocalModelStreamChunk, void, unknown> {
        const runner = await loadLocalModel(name, resolved, options)
        const source = typeof runner.stream === "function"
          ? runner.stream(input, options)
          : runPipelineStream(runner, input, options)
        for await (const chunk of source) {
          yield chunk
        }
      }
      return iterate()
    },

    sse: async function* (name, input, options = {}) {
      const { event, doneEvent, includeDone = false, ...streamOptions } = options
      for await (const chunk of api.stream(name, input, streamOptions)) {
        if (chunk.done) {
          if (includeDone) {
            yield sse({
              ...(doneEvent ? { event: doneEvent } : {}),
              data: chunk,
            })
          }
          continue
        }
        if (chunk.token) {
          yield sse({
            ...(event ? { event } : {}),
            data: chunk.token,
          })
        }
      }
    },

    decision: (name, overrides) => getDecisionModel(name, resolved, overrides),

    decide: async <const TQuestions extends DecisionQuestionMap>(
      name: DecisionAliasOf<TConfig>,
      request: DecisionRequest<TQuestions>,
      options: DecisionDecideOptions & DecisionModelOverrides = {},
    ): Promise<DecisionResult<TQuestions>> => {
      const { signal, source, adapter } = options
      const model = await getDecisionModel(name, resolved, {
        ...(source ? { source } : {}),
        ...(adapter ? { adapter } : {}),
      })
      return model.decide(request, signal ? { signal } : undefined)
    },

    prewarm: async (targets?: LocalModelPrewarmTargets) => {
      const plan = resolvePrewarmPlan(
        targets ?? resolved.prewarm,
        resolved.models,
        resolved.decisionModels,
      )
      const tasks: Promise<unknown>[] = [
        ...plan.models.map(alias => loadLocalModel(alias, resolved)),
        ...plan.decisionModels.map(alias => getDecisionModel(alias, resolved)),
      ]
      if (tasks.length > 0) {
        await Promise.all(tasks)
      }
    },

    status: ((name?: string) => {
      if (typeof name === "string") {
        return getModelStatus(name)
      }
      return getAllModelStatuses()
    }) as LocalModelApi<TConfig>["status"],

    stats: () => ({
      runtime: resolved.runtime,
      serverWorker: resolved.serverWorker,
      pipelines: getLocalModelPoolStats(),
      decisions: getDecisionPoolStats(),
      limiters: {
        ...getLocalModelLimiterStats(),
        ...getDecisionLimiterStats(),
      },
    }),

    dispose: async (name?: ModelAliasOf<TConfig>) => {
      if (typeof name === "string") {
        await disposeLocalModel(name, resolved)
        return
      }
      await Promise.all([resetLocalModelCache(), resetDecisionModelCache()])
    },
  }

  const base = new Elysia({ name: resolved.name, seed })
    .decorate("localModel", api)
    .onError("plugin", LocalModelQueueTimeoutError, ({ error, set }) => {
      set.headers["retry-after"] = "1"
      return status(503, {
        title: "Service Unavailable",
        status: 503,
        detail: error.message,
      })
    })
    .onStart(async () => {
      await api.prewarm()
    })
    .onStop(async () => {
      if (resolved.disposeOnStop) {
        await api.dispose()
      }
    })

  const plugin = (resolved.macros
    ? base.macro({
        useModel: (name: ModelAliasOf<TConfig>) => ({
          seed: name,
          derive: async () => ({
            model: await api.get(name),
          }),
        }),
        useDecision: (name: DecisionAliasOf<TConfig>) => ({
          seed: name,
          derive: async () => ({
            decisionModel: await api.decision(name),
          }),
        }),
      })
    : base) as ReturnType<typeof base.macro<{
    useModel: (name: ModelAliasOf<TConfig>) => {
      seed: ModelAliasOf<TConfig>
      derive: () => Promise<{ model: ResolvedModelForConfig<TConfig, ModelAliasOf<TConfig>> }>
    }
    useDecision: (name: DecisionAliasOf<TConfig>) => {
      seed: DecisionAliasOf<TConfig>
      derive: () => Promise<{ decisionModel: ServerDecisionModel }>
    }
  }>>

  if (resolved.healthRoute) {
    const healthPath = typeof resolved.healthRoute === "string"
      ? resolved.healthRoute
      : "/_local-model/health"
    return plugin.get(healthPath, () => ({
      ok: true,
      ...api.stats(),
      models: api.status(),
    })) as unknown as typeof plugin
  }

  return plugin
}

export { defineLocalModelConfig } from "./config"
export { loadLocalModel, resetLocalModelCache, disposeLocalModel, getLocalModelPoolStats, getLocalModelLimiterStats } from "./local-model"
export { getDecisionModel, resetDecisionModelCache, getDecisionPoolStats, getDecisionLimiterStats } from "./decision-model"
export { resolveLocalModelConfig, resolveCacheDir, detectLocalModelRuntime, resolvePrewarmPlan } from "./utils"
export { getModelStatus, getAllModelStatuses, subscribeModelStatus, resetModelStatuses } from "./model-status"
export {
  LocalModelConfigError,
  LocalModelQueueTimeoutError,
  LocalModelIntegrityError,
  LocalModelAbortError,
} from "./errors"
export type { DecisionAdapterFactory, DecisionModelOverrides, ServerDecisionModel } from "./decision-model"
export type { ResolvedLocalModelConfig } from "./utils"
export type {
  CallOptionsOfModel,
  DecisionAliasOf,
  DecisionAnswer,
  DecisionAnswerBase,
  DecisionAnswerForQuestion,
  DecisionAnswers,
  DecisionAnswersFor,
  DecisionChoiceAnswer,
  DecisionChoiceQuestion,
  DecisionDecideOptions,
  DecisionModelAdapter,
  DecisionModelAdapterBase,
  DecisionModelDefinition,
  DecisionModelLoadOptions,
  DecisionModelRegistry,
  DecisionModelState,
  DecisionNoulAnswer,
  DecisionNoulQuestion,
  DecisionQuestion,
  DecisionQuestionMap,
  DecisionRequest,
  DecisionResult,
  DecisionScoreAnswer,
  DecisionScoreQuestion,
  DecisionUsage,
  LocalModelConfig,
  LocalModelDefinition,
  LocalModelDevice,
  LocalModelEngine,
  LocalModelKnownTask,
  LocalModelLimiterStats,
  LocalModelLoadPhase,
  LocalModelModelRegistry,
  LocalModelName,
  LocalModelPipeline,
  LocalModelPipelineLoadOptions,
  LocalModelPipelineOptions,
  LocalModelPoolStats,
  LocalModelPrewarmTargets,
  LocalModelResolvedModel,
  LocalModelRunner,
  LocalModelRuntime,
  LocalModelRuntimeStats,
  LocalModelServerLimits,
  LocalModelSseOptions,
  LocalModelStatusSnapshot,
  LocalModelStreamChunk,
  LocalModelStreamOptions,
  LocalModelSupportedRuntime,
  LocalModelTask,
  LocalModelTransferMode,
  ModelAliasOf,
  ResolvedModelForConfig,
  TaskOfModel,
} from "./types"
