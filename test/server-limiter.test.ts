import { describe, expect, it } from "bun:test"
import { LocalModelQueueTimeoutError } from "../src/errors"
import { ConcurrencyLimiter, ServerModelPool } from "../src/server-limiter"

function deferred<T = void>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

describe("server concurrency limiter & LRU/TTL pool", () => {
  it("caps simultaneous runs at maxConcurrency in FIFO order", async () => {
    const limiter = new ConcurrencyLimiter(2)
    let active = 0
    let peak = 0
    const order: string[] = []
    const gates = [deferred(), deferred(), deferred()]

    const tasks = gates.map((gate, index) =>
      limiter.run(async () => {
        active += 1
        peak = Math.max(peak, active)
        order.push(`start-${index}`)
        await gate.promise
        order.push(`end-${index}`)
        active -= 1
        return index
      }, "embed"),
    )

    await Promise.resolve()
    expect(active).toBe(2)
    expect(peak).toBe(2)
    expect(limiter.stats()).toEqual({ active: 2, queued: 1, maxConcurrency: 2 })
    expect(order).toEqual(["start-0", "start-1"])

    gates[0]!.resolve()
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(order).toContain("start-2")

    gates[1]!.resolve()
    gates[2]!.resolve()
    expect(await Promise.all(tasks)).toEqual([0, 1, 2])
    expect(peak).toBe(2)
    expect(limiter.stats()).toEqual({ active: 0, queued: 0, maxConcurrency: 2 })
  })

  it("rejects queued callers with LocalModelQueueTimeoutError when queueTimeoutMs elapses", async () => {
    const limiter = new ConcurrencyLimiter(1, 25)
    const gate = deferred()
    const first = limiter.run(() => gate.promise, "slow")

    await expect(limiter.run(async () => "never", "slow")).rejects.toBeInstanceOf(LocalModelQueueTimeoutError)

    gate.resolve()
    await first
  })

  it("cancels queued waiters immediately when AbortSignal fires", async () => {
    const limiter = new ConcurrencyLimiter(1, 5_000)
    const gate = deferred()
    const first = limiter.run(() => gate.promise, "embed")

    const ac = new AbortController()
    let ranCancelled = false
    const second = limiter.run(
      async () => {
        ranCancelled = true
        return "should-not-run"
      },
      "embed",
      ac.signal,
    )

    expect(limiter.stats().queued).toBe(1)
    ac.abort(new Error("client disconnected"))
    await expect(second).rejects.toThrow("client disconnected")
    expect(limiter.stats().queued).toBe(0)

    gate.resolve()
    await first
    expect(ranCancelled).toBe(false)
  })

  it("evicts least-recently-used idle models while sparing active ones", async () => {
    const pool = new ServerModelPool<string>()
    let disposedA = 0
    let disposedB = 0
    let disposedC = 0
    const limits = { maxLoadedModels: 2 }

    pool.register("a", "model-a", async () => { disposedA += 1 }, limits)
    pool.register("b", "model-b", async () => { disposedB += 1 }, limits)

    pool.beginRun("a")
    pool.register("c", "model-c", async () => { disposedC += 1 }, limits)

    expect(disposedA).toBe(0)
    expect(disposedB).toBe(1)
    expect(disposedC).toBe(0)
    expect(pool.stats()).toEqual({ loaded: 2, activeRuns: 1, keys: ["a", "c"] })

    pool.endRun("a", limits)
    await pool.reset()
  })

  it("evicts idle models after idleTimeoutMs while sparing active runs", async () => {
    const pool = new ServerModelPool<string>()
    let disposed = 0
    const limits = { idleTimeoutMs: 30 }

    pool.register("a", "model-a", async () => { disposed += 1 }, limits)
    pool.beginRun("a")

    await new Promise(resolve => setTimeout(resolve, 45))
    expect(disposed).toBe(0)

    pool.endRun("a", limits)
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(disposed).toBe(1)
    expect(pool.size()).toBe(0)
  })
})
