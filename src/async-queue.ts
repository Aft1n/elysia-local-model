import { LocalModelAbortError } from "./errors"

export interface AsyncQueue<T> extends AsyncIterable<T> {
  push(item: T): void
  close(): void
  fail(error: unknown): void
}

/**
 * Push-pull async iterable queue with O(1) amortized dequeue (head-pointer
 * indexing instead of `Array.shift()`) and zero external dependencies.
 */
export function createAsyncTokenQueue<T>(signal?: AbortSignal): AsyncQueue<T> {
  let buffer: T[] = []
  let bufferHead = 0
  let waiters: Array<{ resolve: (res: IteratorResult<T>) => void; reject: (err: unknown) => void }> = []
  let waiterHead = 0
  let closed = false
  let failure: unknown = null
  let hasFailure = false

  const abortError = () =>
    signal?.reason instanceof Error ? signal.reason : new LocalModelAbortError()

  const shiftWaiter = () => {
    if (waiterHead >= waiters.length) return undefined
    const waiter = waiters[waiterHead++]!
    if (waiterHead > 64 && waiterHead * 2 >= waiters.length) {
      waiters = waiters.slice(waiterHead)
      waiterHead = 0
    }
    return waiter
  }

  const shiftBuffer = () => {
    const item = buffer[bufferHead++]!
    if (bufferHead > 64 && bufferHead * 2 >= buffer.length) {
      buffer = buffer.slice(bufferHead)
      bufferHead = 0
    }
    return item
  }

  const fail = (error: unknown) => {
    if (closed || hasFailure) return
    hasFailure = true
    failure = error
    while (waiterHead < waiters.length) {
      shiftWaiter()!.reject(error)
    }
    waiters = []
    waiterHead = 0
  }

  const onAbort = () => fail(abortError())
  if (signal) {
    if (signal.aborted) {
      hasFailure = true
      failure = abortError()
    } else {
      signal.addEventListener("abort", onAbort, { once: true })
    }
  }

  const cleanup = () => {
    if (signal) signal.removeEventListener("abort", onAbort)
  }

  return {
    push(item: T) {
      if (closed || hasFailure) return
      const waiter = shiftWaiter()
      if (waiter) {
        waiter.resolve({ value: item, done: false })
        return
      }
      buffer.push(item)
    },
    close() {
      if (closed || hasFailure) return
      closed = true
      cleanup()
      while (waiterHead < waiters.length) {
        shiftWaiter()!.resolve({ value: undefined as unknown as T, done: true })
      }
      waiters = []
      waiterHead = 0
    },
    fail(error: unknown) {
      cleanup()
      fail(error)
    },
    [Symbol.asyncIterator](): AsyncIterator<T> {
      return {
        next(): Promise<IteratorResult<T>> {
          if (bufferHead < buffer.length) {
            return Promise.resolve({ value: shiftBuffer(), done: false })
          }
          if (hasFailure) {
            return Promise.reject(failure)
          }
          if (closed) {
            return Promise.resolve({ value: undefined as unknown as T, done: true })
          }
          return new Promise<IteratorResult<T>>((resolve, reject) => {
            waiters.push({ resolve, reject })
          })
        },
        return(): Promise<IteratorResult<T>> {
          closed = true
          cleanup()
          return Promise.resolve({ value: undefined as unknown as T, done: true })
        },
      }
    },
  }
}
