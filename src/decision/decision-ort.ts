import { LocalModelAbortError } from "../errors"

/**
 * Shared ONNX Runtime loader, abort guard, bounded fetch, and session release
 * helpers used by all bundled decision adapters.
 */

export interface OrtTensor {
  data: ArrayLike<number> | number[]
  dims?: readonly number[]
  shape?: readonly number[]
}

export interface OrtSession {
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensor>>
}

export interface OrtLike {
  InferenceSession: {
    create(path: string | Uint8Array | ArrayBufferLike, options?: Record<string, unknown>): Promise<OrtSession>
  }
  Tensor: new (type: string, data: ArrayLike<number | bigint> | number[], dims?: number[]) => unknown
}

export const DEFAULT_TEXT_FETCH_TIMEOUT_MS = 30_000
export const DEFAULT_WEIGHTS_FETCH_TIMEOUT_MS = 120_000

/** Lazily load `onnxruntime-node` on the server. */
export async function loadOnnxRuntime(): Promise<OrtLike> {
  try {
    const ort = await import("onnxruntime-node")
    return ((ort as { default?: OrtLike }).default ?? ort) as OrtLike
  } catch (cause) {
    throw new Error(
      "Decision models need ONNX Runtime. Install `onnxruntime-node` to run them locally.",
      { cause },
    )
  }
}

/** ORT cannot interrupt a run, so aborts are checked at entry and exit. */
export function throwIfAborted(signal: AbortSignal | undefined): void {
  if (signal?.aborted) {
    throw signal.reason instanceof Error
      ? signal.reason
      : new LocalModelAbortError()
  }
}

/**
 * Release an ORT session cleanly across `onnxruntime-node` versions.
 */
export async function releaseOrtSession(session: OrtSession): Promise<void> {
  const releasable = session as OrtSession & {
    release?: () => Promise<void> | void
    close?: () => Promise<void> | void
    dispose?: () => Promise<void> | void
  }
  await (releasable.release ?? releasable.close ?? releasable.dispose)?.call(session)
}

/**
 * Fetch a remote model asset over `http:`/`https:` with a timeout when the
 * host supports `AbortSignal.timeout`.
 */
export async function fetchRemoteAsset(
  fetchImpl: typeof globalThis.fetch | undefined,
  url: string,
  timeoutMs: number,
  context: string,
): Promise<Response> {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    throw new Error(`${context}: invalid URL "${url}".`)
  }
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new Error(`${context}: disallowed URL protocol "${parsed.protocol}" for "${url}".`)
  }

  const impl = fetchImpl ?? globalThis.fetch
  if (typeof impl !== "function") {
    throw new Error(
      `${context}: no \`fetch\` available to download ${url}. `
      + "Pass one via the `fetch` option when running outside a platform that provides it.",
    )
  }

  const signal = typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function"
    ? AbortSignal.timeout(timeoutMs)
    : undefined

  return signal ? impl(url, { signal }) : impl(url)
}
