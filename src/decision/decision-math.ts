/**
 * Pure numerical utilities shared by decision adapters. Kept in a standalone
 * zero-dependency module so tree-shaking drops unused adapters cleanly.
 */

/**
 * Map non-finite logits (NaN/±Inf from a bad head) to 0 — the neutral member of
 * a softmax — so probabilities, confidence and score stay finite.
 */
export function sanitizeLogits(values: number[]): number[] {
  const out = Array.from<number>({ length: values.length })
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i]!
    out[i] = Number.isFinite(v) ? v : 0
  }
  return out
}

/** Numerically stable softmax over logits (non-finite values treated as 0). */
export function softmax(values: number[]): number[] {
  const n = values.length
  if (n === 0) return []

  let max = -Infinity
  for (let i = 0; i < n; i += 1) {
    const raw = values[i]!
    const v = Number.isFinite(raw) ? raw : 0
    if (v > max) max = v
  }

  const out = Array.from<number>({ length: n })
  let total = 0
  for (let i = 0; i < n; i += 1) {
    const raw = values[i]!
    const v = Number.isFinite(raw) ? raw : 0
    const exp = Math.exp(v - max)
    out[i] = exp
    total += exp
  }

  if (total === 0) {
    const uniform = 1 / n
    for (let i = 0; i < n; i += 1) out[i] = uniform
    return out
  }

  const invTotal = 1 / total
  for (let i = 0; i < n; i += 1) {
    out[i] = out[i]! * invTotal
  }
  return out
}

/** Argmax over a flat vector. */
export function argmax(values: number[]): number {
  let best = 0
  let bestVal = values[0] ?? -Infinity
  for (let i = 1; i < values.length; i += 1) {
    const v = values[i] ?? -Infinity
    if (v > bestVal) {
      bestVal = v
      best = i
    }
  }
  return best
}

/**
 * Distribution concentration, `1 - H(p) / ln(N)`, where `H(p) = -Σ pᵢ ln pᵢ`.
 * Zero means uniform probabilities, values near 1 mean one candidate dominates.
 */
export function entropyConfidence(probabilities: number[]): number {
  const n = probabilities.length
  if (n < 2) return 1

  let entropy = 0
  for (let i = 0; i < n; i += 1) {
    const p = probabilities[i]!
    if (p > 0) entropy -= p * Math.log(p)
  }

  const maxEntropy = Math.log(n)
  if (maxEntropy === 0) return 1
  return Math.min(1, Math.max(0, 1 - entropy / maxEntropy))
}
