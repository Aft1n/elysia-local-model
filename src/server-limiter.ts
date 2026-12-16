import { LocalModelAbortError, LocalModelQueueTimeoutError } from "./errors"
import type { LocalModelLimiterStats, LocalModelPoolStats, LocalModelServerLimits } from "./types"

interface Waiter {
  resolve: () => void
  reject: (reason: Error) => void
  timer?: ReturnType<typeof setTimeout>
  cleanup?: () => void
  cancelled?: boolean
}

/**
 * O(1) amortized FIFO semaphore bounding concurrent inferences on a single
 * model so simultaneous requests do not thrash CPU threads or cause OOM spikes.
 */
export class ConcurrencyLimiter {
  private active = 0
  private queue: Waiter[] = []
  private head = 0
  private pendingCount = 0

  constructor(
    private readonly maxConcurrency?: number,
    private readonly queueTimeoutMs?: number,
  ) {}

  async run<T>(task: () => Promise<T>, label = "model", signal?: AbortSignal): Promise<T> {
    if (signal?.aborted) {
      throw signal.reason instanceof Error ? signal.reason : new LocalModelAbortError()
    }

    const limit = this.maxConcurrency
    if (!limit || limit <= 0) {
      this.active += 1
      try {
        return await task()
      } finally {
        this.active = Math.max(0, this.active - 1)
      }
    }

    if (this.active >= limit) {
      await this.acquire(label, signal)
    } else {
      this.active += 1
    }

    try {
      return await task()
    } finally {
      this.release()
    }
  }

  stats(): LocalModelLimiterStats {
    return {
      active: this.active,
      queued: this.pendingCount,
      ...(this.maxConcurrency && this.maxConcurrency > 0 ? { maxConcurrency: this.maxConcurrency } : {}),
    }
  }

  private compactIfNeeded(): void {
    if (this.head > 64 && this.head * 2 >= this.queue.length) {
      this.queue = this.queue.slice(this.head)
      this.head = 0
    } else if (this.head >= this.queue.length) {
      this.queue = []
      this.head = 0
    }
  }

  private acquire(label: string, signal?: AbortSignal): Promise<void> {
    return new Promise((resolve, reject) => {
      const waiter: Waiter = { resolve, reject }
      this.pendingCount += 1

      const removeWaiter = () => {
        if (waiter.cancelled) return false
        waiter.cancelled = true
        this.pendingCount = Math.max(0, this.pendingCount - 1)
        if (waiter.timer) clearTimeout(waiter.timer)
        waiter.cleanup?.()
        return true
      }

      if (this.queueTimeoutMs && this.queueTimeoutMs > 0) {
        const timeoutMs = this.queueTimeoutMs
        waiter.timer = setTimeout(() => {
          if (!removeWaiter()) return
          reject(new LocalModelQueueTimeoutError(label, timeoutMs))
        }, timeoutMs)
        waiter.timer.unref?.()
      }

      if (signal) {
        const onAbort = () => {
          if (!removeWaiter()) return
          reject(signal.reason instanceof Error ? signal.reason : new LocalModelAbortError())
        }
        signal.addEventListener("abort", onAbort, { once: true })
        waiter.cleanup = () => signal.removeEventListener("abort", onAbort)
      }

      this.queue.push(waiter)
    })
  }

  private release(): void {
    while (this.head < this.queue.length) {
      const next = this.queue[this.head++]!
      if (next.cancelled) continue
      this.pendingCount = Math.max(0, this.pendingCount - 1)
      if (next.timer) clearTimeout(next.timer)
      next.cleanup?.()
      this.compactIfNeeded()
      next.resolve()
      return
    }
    this.queue = []
    this.head = 0
    this.active = Math.max(0, this.active - 1)
  }
}

interface PoolEntry<T> {
  key: string
  value: T
  activeRuns: number
  idleTimer?: ReturnType<typeof setTimeout>
  dispose: () => Promise<void>
}

/**
 * Tracks loaded server runners with LRU + idle-TTL eviction so unused models
 * release memory automatically while active inferences are never disrupted.
 */
export class ServerModelPool<T> {
  private readonly entries = new Map<string, PoolEntry<T>>()

  register(
    key: string,
    value: T,
    dispose: () => Promise<void>,
    limits?: LocalModelServerLimits,
  ): void {
    const existing = this.entries.get(key)
    if (existing?.idleTimer) clearTimeout(existing.idleTimer)
    this.entries.delete(key)
    this.entries.set(key, {
      key,
      value,
      activeRuns: 0,
      dispose,
    })
    this.armIdleTimer(key, limits)
    this.evictExcess(limits, key)
  }

  touch(key: string, limits?: LocalModelServerLimits): void {
    const entry = this.entries.get(key)
    if (!entry) return
    this.entries.delete(key)
    this.entries.set(key, entry)
    if (entry.activeRuns === 0) {
      this.armIdleTimer(key, limits)
    }
  }

  beginRun(key: string): void {
    const entry = this.entries.get(key)
    if (!entry) return
    this.entries.delete(key)
    this.entries.set(key, entry)
    entry.activeRuns += 1
    if (entry.idleTimer) {
      clearTimeout(entry.idleTimer)
      entry.idleTimer = undefined
    }
  }

  endRun(key: string, limits?: LocalModelServerLimits): void {
    const entry = this.entries.get(key)
    if (!entry) return
    entry.activeRuns = Math.max(0, entry.activeRuns - 1)
    if (entry.activeRuns === 0) {
      this.armIdleTimer(key, limits)
      this.evictExcess(limits)
    }
  }

  remove(key: string): void {
    const entry = this.entries.get(key)
    if (!entry) return
    if (entry.idleTimer) clearTimeout(entry.idleTimer)
    this.entries.delete(key)
  }

  size(): number {
    return this.entries.size
  }

  stats(): LocalModelPoolStats {
    let activeRuns = 0
    const keys: string[] = []
    for (const [key, entry] of this.entries) {
      keys.push(key)
      activeRuns += entry.activeRuns
    }
    return {
      loaded: this.entries.size,
      activeRuns,
      keys,
    }
  }

  async reset(): Promise<void> {
    const snapshot = [...this.entries.values()]
    this.entries.clear()
    for (const entry of snapshot) {
      if (entry.idleTimer) clearTimeout(entry.idleTimer)
    }
    await Promise.all(
      snapshot.map(entry => Promise.resolve(entry.dispose()).catch(() => {})),
    )
  }

  private armIdleTimer(key: string, limits?: LocalModelServerLimits): void {
    const entry = this.entries.get(key)
    if (!entry) return
    if (entry.idleTimer) {
      clearTimeout(entry.idleTimer)
      entry.idleTimer = undefined
    }
    const ttl = limits?.idleTimeoutMs
    if (!ttl || ttl <= 0 || entry.activeRuns > 0) return

    entry.idleTimer = setTimeout(() => {
      const current = this.entries.get(key)
      if (!current || current.activeRuns > 0) return
      this.entries.delete(key)
      void Promise.resolve(current.dispose()).catch(() => {})
    }, ttl)
    entry.idleTimer.unref?.()
  }

  private evictExcess(limits?: LocalModelServerLimits, protectKey?: string): void {
    const max = limits?.maxLoadedModels
    if (!max || max <= 0 || this.entries.size <= max) return

    for (const [candidateKey, candidate] of this.entries) {
      if (this.entries.size <= max) break
      if (candidateKey === protectKey || candidate.activeRuns > 0) continue
      if (candidate.idleTimer) clearTimeout(candidate.idleTimer)
      this.entries.delete(candidateKey)
      void Promise.resolve(candidate.dispose()).catch(() => {})
    }
  }
}
