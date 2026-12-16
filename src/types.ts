import type {
  AllTasks as TransformersAllTasks,
  PipelineType as TransformersPipelineType,
  PretrainedModelOptions,
} from "@huggingface/transformers"

// ---------------------------------------------------------------------------
// Runtimes, Engines, Streaming & Status
// ---------------------------------------------------------------------------

export type LocalModelSupportedRuntime = "node" | "bun" | "deno"
export type LocalModelRuntime = "auto" | LocalModelSupportedRuntime
export type LocalModelKnownTask = TransformersPipelineType
export type LocalModelTask = LocalModelKnownTask | (string & {})

export type LocalModelEngine = "transformers" | "gguf"
export type LocalModelLoadPhase = "idle" | "loading" | "ready" | "error"
export type LocalModelDevice = "cpu" | "wasm" | "native"
export type LocalModelTransferMode = "json" | "typed-array"

export interface LocalModelStreamChunk {
  token: string
  done?: boolean
}

export type LocalModelStreamOptions = Record<string, unknown> & {
  signal?: AbortSignal
}

export interface LocalModelSseOptions extends LocalModelStreamOptions {
  /** Custom SSE event name for token chunks (omitted by default for standard `data:` frames). */
  event?: string
  /** Custom SSE event name for the final done marker when `includeDone` is true. */
  doneEvent?: string
  /** Emit the terminal `done: true` chunk as an SSE frame (default `false`). */
  includeDone?: boolean
}

export interface LocalModelStatusSnapshot {
  name: string
  status: LocalModelLoadPhase
  progress: number
  loadedBytes: number
  totalBytes: number
  file?: string
  device?: LocalModelDevice
  dtype?: string
  error?: string
}

export interface LocalModelPoolStats {
  loaded: number
  activeRuns: number
  keys: string[]
}

export interface LocalModelLimiterStats {
  active: number
  queued: number
  maxConcurrency?: number
}

export interface LocalModelRuntimeStats {
  runtime: LocalModelSupportedRuntime
  serverWorker: boolean
  pipelines: LocalModelPoolStats
  decisions: LocalModelPoolStats
  limiters: Record<string, LocalModelLimiterStats>
}

type LocalModelCallable = (...args: unknown[]) => Promise<unknown>

export type LocalModelPipeline = LocalModelCallable & {
  dispose?: () => Promise<void> | void
  stream?: (input: unknown, options?: LocalModelStreamOptions) => AsyncIterable<LocalModelStreamChunk>
  tokenizer?: unknown
}

export type LocalModelRunner = LocalModelPipeline
export type LocalModelPipelineLoadOptions = PretrainedModelOptions

export type LocalModelPrewarmTargets =
  | boolean
  | string[]
  | {
      models?: boolean | string[]
      decisionModels?: boolean | string[]
    }

type LocalModelTaskCallOptionsMap = {
  "automatic-speech-recognition": NonNullable<Parameters<TransformersAllTasks["automatic-speech-recognition"]>[1]>
  asr: NonNullable<Parameters<TransformersAllTasks["asr"]>[1]>
  "feature-extraction": NonNullable<Parameters<TransformersAllTasks["feature-extraction"]>[1]>
  embeddings: NonNullable<Parameters<TransformersAllTasks["embeddings"]>[1]>
  "fill-mask": NonNullable<Parameters<TransformersAllTasks["fill-mask"]>[1]>
  "sentiment-analysis": NonNullable<Parameters<TransformersAllTasks["sentiment-analysis"]>[1]>
  summarization: NonNullable<Parameters<TransformersAllTasks["summarization"]>[1]>
  "text-classification": NonNullable<Parameters<TransformersAllTasks["text-classification"]>[1]>
  "text-generation": NonNullable<Parameters<TransformersAllTasks["text-generation"]>[1]>
  "text2text-generation": NonNullable<Parameters<TransformersAllTasks["text2text-generation"]>[1]>
  translation: NonNullable<Parameters<TransformersAllTasks["translation"]>[1]>
}

type LocalModelKnownPipeline<TTask extends LocalModelTask> =
  TTask extends LocalModelKnownTask
    ? TransformersAllTasks[TTask]
    : never

export type LocalModelPipelineOptions<TTask extends LocalModelTask = LocalModelTask> =
  (TTask extends keyof LocalModelTaskCallOptionsMap
    ? LocalModelTaskCallOptionsMap[TTask]
    : Record<string, unknown>) & {
    transfer?: LocalModelTransferMode
    signal?: AbortSignal
  }

export type LocalModelResolvedModel<TTask extends LocalModelTask = LocalModelTask> =
  ([LocalModelKnownPipeline<TTask>] extends [never]
    ? LocalModelRunner
    : LocalModelKnownPipeline<TTask> & LocalModelRunner) & {
    stream: (input: unknown, options?: LocalModelStreamOptions) => AsyncIterable<LocalModelStreamChunk>
    dispose: () => Promise<void>
  }

export interface LocalModelDefinition<TTask extends LocalModelTask = LocalModelTask> {
  /** Execution engine for this alias. Defaults to `"transformers"`. */
  engine?: LocalModelEngine
  task?: TTask
  model?: string
  /** Source path, URL, or Hugging Face file specifier for `gguf` models. */
  source?: string
  /** Optional SHA-256 integrity pin (`"sha256-<hex|base64>"`) for downloaded `gguf` weights. */
  integrity?: string
  /** Optional engine-specific initialization options (e.g. `node-llama-cpp` load options). */
  engineOptions?: Record<string, unknown>
  options?: LocalModelPipelineLoadOptions
}

export type LocalModelModelRegistry = Record<string, LocalModelDefinition>
export type LocalModelName = string

export interface LocalModelServerLimits {
  /** Maximum number of simultaneously loaded server models before LRU idle eviction kicks in. */
  maxLoadedModels?: number
  /** Idle timeout in ms before an unused server model is disposed to reclaim memory. */
  idleTimeoutMs?: number
  /** Maximum concurrent inferences allowed per model on the server. */
  maxConcurrency?: number
  /** Maximum time in ms a queued inference waits for a concurrency slot before failing. */
  queueTimeoutMs?: number
}

export interface LocalModelConfig<
  TModels extends LocalModelModelRegistry = LocalModelModelRegistry,
  TDecisionModels extends DecisionModelRegistry = DecisionModelRegistry,
> {
  /** Custom Elysia plugin name (default `"elysia-local-model"`). */
  name?: string
  /** Server JS runtime (`"auto"` detects `"bun"`, `"deno"`, or `"node"`). */
  runtime?: LocalModelRuntime
  /** Named model aliases: `alias -> { task, model, options }` or `{ engine: "gguf", source }`. */
  models?: TModels
  /** Named decision model definitions, keyed like `models`. */
  decisionModels?: TDecisionModels
  /** Where downloaded weights are cached (default `./.ai-models`). */
  cacheDir?: string
  allowRemoteModels?: boolean
  allowLocalModels?: boolean
  /** Pipeline task used when a model entry omits `task` (default `feature-extraction`). */
  defaultTask?: LocalModelTask
  /** Warm models/decisionModels on server start: `true`, list of aliases, or `{ models, decisionModels }`. */
  prewarm?: LocalModelPrewarmTargets
  /** Alias for `prewarm` for parity with `nuxt-local-model`. */
  serverPrewarm?: LocalModelPrewarmTargets
  /** Run Transformers.js inference in a `node:worker_threads` worker so routes stay responsive. */
  serverWorker?: boolean
  /** Custom server worker entry path (defaults to the bundled worker). */
  serverWorkerEntry?: string
  /** Per-request timeout in ms for server worker runs (default `120_000`). */
  serverWorkerTimeoutMs?: number
  /** Concurrency semaphore + LRU/idle-TTL memory limits. */
  serverLimits?: LocalModelServerLimits
  /** Automatically dispose cached pipelines and decision sessions on Elysia `onStop` (default `true`). */
  disposeOnStop?: boolean
  /**
   * Opt-in health/status endpoint (`true` mounts `GET /_local-model/health`, or pass a custom path).
   * Disabled (`false`) by default.
   */
  healthRoute?: boolean | string
  /** Register `useModel` and `useDecision` Elysia macros (default `true`). Set `false` if mounting multiple distinct plugin instances on one app. */
  macros?: boolean
  /** Enable verbose worker/runtime debug logging. */
  debug?: boolean
}

// ---------------------------------------------------------------------------
// Config-driven Type Inference Helpers
// ---------------------------------------------------------------------------

export type ModelAliasOf<TConfig extends LocalModelConfig> =
  TConfig["models"] extends Record<string, LocalModelDefinition>
    ? string extends keyof TConfig["models"]
      ? string
      : (keyof TConfig["models"] & string) | (string & {})
    : string

export type DecisionAliasOf<TConfig extends LocalModelConfig> =
  TConfig["decisionModels"] extends Record<string, DecisionModelDefinition>
    ? string extends keyof TConfig["decisionModels"]
      ? string
      : (keyof TConfig["decisionModels"] & string) | (string & {})
    : string

export type TaskOfModel<TConfig extends LocalModelConfig, TName extends string> =
  TConfig["models"] extends Record<string, LocalModelDefinition>
    ? TName extends keyof TConfig["models"]
      ? TConfig["models"][TName]["task"] extends LocalModelTask
        ? TConfig["models"][TName]["task"]
        : TConfig["defaultTask"] extends LocalModelTask
          ? TConfig["defaultTask"]
          : "feature-extraction"
      : LocalModelTask
    : LocalModelTask

export type ResolvedModelForConfig<TConfig extends LocalModelConfig, TName extends string> =
  TConfig["models"] extends Record<string, LocalModelDefinition>
    ? TName extends keyof TConfig["models"]
      ? TConfig["models"][TName]["engine"] extends "gguf"
        ? LocalModelRunner & {
            stream: (input: unknown, options?: LocalModelStreamOptions) => AsyncIterable<LocalModelStreamChunk>
            dispose: () => Promise<void>
          }
        : LocalModelResolvedModel<TaskOfModel<TConfig, TName>>
      : LocalModelRunner
    : LocalModelRunner

export type CallOptionsOfModel<TConfig extends LocalModelConfig, TName extends string> =
  TConfig["models"] extends Record<string, LocalModelDefinition>
    ? TName extends keyof TConfig["models"]
      ? LocalModelPipelineOptions<TaskOfModel<TConfig, TName>>
      : Record<string, unknown>
    : Record<string, unknown>

// ---------------------------------------------------------------------------
// Decision models (typed judgements, executed locally over ONNX)
// ---------------------------------------------------------------------------

export type DecisionModelState = string | Record<string, unknown> | unknown[]

export interface DecisionNoulQuestion {
  type: "noul"
  instructions: string
  /** Meanings for the two outcomes; defaults to generic Yes/No phrasing. */
  criteria?: { true?: string, false?: string, yes?: string, no?: string }
}

export interface DecisionChoiceQuestion {
  type: "choice"
  instructions: string
  criteria: Record<string, string>
}

export interface DecisionScoreQuestion {
  type: "score"
  instructions: string
  criteria: string[]
}

export type DecisionQuestion = DecisionNoulQuestion | DecisionChoiceQuestion | DecisionScoreQuestion
export type DecisionQuestionMap = Record<string, DecisionQuestion>

export interface DecisionAnswerBase {
  /** 0..1. Present for `choice` and `score`, where the answer is a distribution. */
  confidence?: number
  /** Per-option/per-level probabilities. */
  probabilities?: Record<string, number>
}

export interface DecisionNoulAnswer extends DecisionAnswerBase {
  type: "noul"
  noul: number
}

export interface DecisionChoiceAnswer<TChoice extends string = string> extends DecisionAnswerBase {
  type: "choice"
  choice: TChoice
  probabilities: Record<TChoice, number>
  confidence?: number
}

export interface DecisionScoreAnswer extends DecisionAnswerBase {
  type: "score"
  score: number
  probabilities: Record<string, number>
  confidence?: number
  /** String level index -> level label, mirroring the question's criteria. */
  legend?: Record<string, string>
}

export type DecisionAnswer = DecisionNoulAnswer | DecisionChoiceAnswer | DecisionScoreAnswer
export type DecisionAnswers = Record<string, DecisionAnswer>

/**
 * Narrow a single answer's TypeScript type directly from its question schema.
 * When `Q` is a concrete `choice` question, `choice` and `probabilities` keys
 * are narrowed to `keyof Q["criteria"] & string`.
 */
export type DecisionAnswerForQuestion<Q extends DecisionQuestion> =
  Q extends { type: "noul" }
    ? DecisionNoulAnswer
    : Q extends { type: "choice"; criteria: infer TCriteria extends Record<string, string> }
      ? string extends keyof TCriteria
        ? DecisionChoiceAnswer
        : DecisionChoiceAnswer<keyof TCriteria & string>
      : Q extends { type: "score" }
        ? DecisionScoreAnswer
        : DecisionAnswer

export type DecisionAnswersFor<TQuestions extends DecisionQuestionMap> =
  string extends keyof TQuestions
    ? DecisionAnswers
    : { [K in keyof TQuestions]: DecisionAnswerForQuestion<TQuestions[K]> }

export interface DecisionRequest<TQuestions extends DecisionQuestionMap = DecisionQuestionMap> {
  state: DecisionModelState
  questions: TQuestions
}

export interface DecisionUsage {
  stateTokens?: number
  truncated?: boolean
}

export interface DecisionResult<TQuestions extends DecisionQuestionMap = DecisionQuestionMap> {
  answers: DecisionAnswersFor<TQuestions>
  usage?: DecisionUsage
}

export interface DecisionDecideOptions {
  /** Abort a request that outlives its budget. */
  signal?: AbortSignal
}

export interface DecisionModelAdapterBase {
  decide(request: DecisionRequest, options?: DecisionDecideOptions): Promise<DecisionResult>
  dispose?(): Promise<void> | void
}

/**
 * A decision engine. Implement this over any local runtime (ONNX Runtime, a
 * vendored engine, a remote gateway) and register it in the plugin config.
 * The plugin ships default ONNX adapters, so users only implement this when
 * they want a different runtime.
 */
export interface DecisionModelAdapter {
  decide<const TQuestions extends DecisionQuestionMap>(
    request: DecisionRequest<TQuestions>,
    options?: DecisionDecideOptions,
  ): Promise<DecisionResult<TQuestions>>
  dispose?(): Promise<void> | void
}

export interface DecisionModelLoadOptions {
  /**
   * Where the model lives. Three forms: a local directory (or `.onnx` file),
   * a full `https://` URL (`.onnx` file or a shared-prefix manifest directory),
   * or a Hugging Face id such as `my-org/my-decision-model`
   * (optionally `id@revision`) resolved to `…/resolve/<revision>/`.
   */
  source: string
  /**
   * Hugging Face revision (branch, tag or commit) used when `source` is a
   * Hugging Face id. Defaults to `main`.
   */
  revision?: string
  /**
   * Export subdirectory inside the repo for bare HF ids with the
   * shared-prefix adapter (default `onnx/`).
   */
  subdir?: string
  /**
   * Persist downloaded remote assets to `cacheDir` on disk so restarts do not
   * re-download model weights.
   */
  cache?: boolean
  /**
   * Override the server directory used to persist cached decision model files.
   * Defaults to `localModel.cacheDir` when `cache: true`.
   */
  cacheDir?: string
  /**
   * Optional SHA-256 integrity pin(s), e.g. `"sha256-<hex-or-base64>"` for the
   * primary `.onnx` file or `{ "model.onnx": "sha256-...", "manifest.json": "sha256-..." }`.
   */
  integrity?: string | Record<string, string>
  /**
   * Fetch implementation used to download remote models. Defaults to
   * `globalThis.fetch`; injectable for tests and for hosts proxying weights.
   */
  fetch?: typeof fetch
  /**
   * Adapter factory path, resolved at runtime — or `"shared-prefix"` for the
   * bundled manifest-directory adapter. Defaults to the bundled ONNX adapter.
   */
  adapter?: string
  /**
   * Hugging Face id of the tokenizer matching this checkpoint, e.g.
   * `"Xenova/all-MiniLM-L6-v2"`. Defaults to that MiniLM tokenizer when unset.
   */
  tokenizer?: string
  /**
   * ONNX output name -> question id map.
   */
  outputMap?: Record<string, string>
  /** Token budget passed to the tokenizer as its truncation limit. */
  maxTokens?: number
  /** Passed through to the adapter untouched. */
  sessionOptions?: Record<string, unknown>
}

export type DecisionModelDefinition = DecisionModelLoadOptions
export type DecisionModelRegistry = Record<string, DecisionModelDefinition>
