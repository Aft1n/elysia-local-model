/**
 * Typed error classes for elysia-local-model so Elysia `onError` handlers and
 * callers can distinguish config, concurrency, integrity, and abort failures.
 */

export class LocalModelConfigError extends Error {
  readonly code = "LOCAL_MODEL_CONFIG_ERROR"

  constructor(message: string, options?: ErrorOptions) {
    super(message, options)
    this.name = "LocalModelConfigError"
  }
}

export class LocalModelQueueTimeoutError extends Error {
  readonly code = "LOCAL_MODEL_QUEUE_TIMEOUT"
  readonly modelName: string
  readonly timeoutMs: number

  constructor(modelName: string, timeoutMs: number, message?: string) {
    super(message ?? `Model "${modelName}" concurrency queue timed out after ${timeoutMs}ms.`)
    this.name = "LocalModelQueueTimeoutError"
    this.modelName = modelName
    this.timeoutMs = timeoutMs
  }
}

export class LocalModelIntegrityError extends Error {
  readonly code = "LOCAL_MODEL_INTEGRITY_ERROR"

  constructor(message: string, options?: ErrorOptions) {
    super(message, options)
    this.name = "LocalModelIntegrityError"
  }
}

export class LocalModelAbortError extends Error {
  readonly code = "ABORT_ERR"

  constructor(message = "The operation was aborted.", options?: ErrorOptions) {
    super(message, options)
    this.name = "AbortError"
  }
}
