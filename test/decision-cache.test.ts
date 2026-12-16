import { createHash } from "node:crypto"
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { afterEach, describe, expect, it } from "bun:test"
import {
  ensureCachedRemoteFile,
  fetchCachedRemoteBytes,
  verifyFileSha256Integrity,
  verifySha256Integrity,
} from "../src/decision/decision-cache"
import { LocalModelIntegrityError } from "../src/errors"
import type { DecisionModelAdapter, DecisionQuestionMap, DecisionRequest, DecisionResult } from "../src/types"

const tempDirs: string[] = []

afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map(dir => rm(dir, { recursive: true, force: true })))
})

async function makeTempDir() {
  const dir = await mkdtemp(join(tmpdir(), "elm-cache-"))
  tempDirs.push(dir)
  return dir
}

function sha256Hex(bytes: Uint8Array): string {
  return `sha256-${createHash("sha256").update(bytes).digest("hex")}`
}

function sha256Base64(bytes: Uint8Array): string {
  return `sha256-${createHash("sha256").update(bytes).digest("base64")}`
}

describe("typed decision inference", () => {
  it("narrows choice, noul, and score answer types from the request questions", async () => {
    const stubAdapter: DecisionModelAdapter = {
      async decide<const TQuestions extends DecisionQuestionMap>(
        request: DecisionRequest<TQuestions>,
      ): Promise<DecisionResult<TQuestions>> {
        const answers: Record<string, unknown> = {}
        for (const [id, q] of Object.entries(request.questions)) {
          if (q.type === "choice") {
            const keys = Object.keys(q.criteria)
            answers[id] = {
              type: "choice",
              choice: keys[0]!,
              probabilities: Object.fromEntries(keys.map(k => [k, 1 / keys.length])),
              confidence: 0.5,
            }
          } else if (q.type === "score") {
            answers[id] = {
              type: "score",
              score: 1,
              probabilities: { "0": 0.5, "1": 0.5 },
            }
          } else {
            answers[id] = { type: "noul", noul: 0.9 }
          }
        }
        return { answers: answers as DecisionResult<TQuestions>["answers"] }
      },
    }

    const result = await stubAdapter.decide({
      state: "refund duplicate charge",
      questions: {
        department: {
          type: "choice",
          instructions: "Which team?",
          criteria: {
            billing: "invoices",
            technical: "bugs",
            other: "rest",
          },
        },
        wants_refund: {
          type: "noul",
          instructions: "Refund?",
        },
        urgency: {
          type: "score",
          instructions: "How urgent?",
          criteria: ["low", "high"],
        },
      },
    })

    const deptChoice: "billing" | "technical" | "other" = result.answers.department.choice
    const deptProbs: Record<"billing" | "technical" | "other", number> = result.answers.department.probabilities
    const refundScore: number = result.answers.wants_refund.noul
    const urgencyScore: number = result.answers.urgency.score

    expect(deptChoice).toBe("billing")
    expect(deptProbs.billing).toBeCloseTo(1 / 3)
    expect(refundScore).toBe(0.9)
    expect(urgencyScore).toBe(1)
  })
})

describe("decision cache & streaming SHA-256 integrity verification", () => {
  it("accepts both hex and base64 SHA-256 pins and rejects mismatches", async () => {
    const payload = new TextEncoder().encode("onnx-model-bytes")
    await expect(verifySha256Integrity(payload, sha256Hex(payload), "model.onnx")).resolves.toBeUndefined()
    await expect(verifySha256Integrity(payload, sha256Base64(payload), "model.onnx")).resolves.toBeUndefined()
    await expect(verifySha256Integrity(payload, `sha256-${"0".repeat(64)}`, "model.onnx"))
      .rejects.toBeInstanceOf(LocalModelIntegrityError)
    await expect(verifySha256Integrity(payload, "md5-abc", "model.onnx"))
      .rejects.toThrow(/Invalid integrity pin/)
  })

  it("streams remote bytes to disk cache and reuses path without re-fetching", async () => {
    const cacheDir = await makeTempDir()
    const payload = new Uint8Array([10, 20, 30, 40])
    let fetchCount = 0
    const fetchImpl = (async () => {
      fetchCount += 1
      return new Response(payload, { status: 200 })
    }) as unknown as typeof fetch

    const cachedPath = await ensureCachedRemoteFile({
      url: "https://example.com/models/triage/model.onnx",
      assetName: "model.onnx",
      isPrimaryModel: true,
      cache: true,
      cacheDir,
      integrity: sha256Hex(payload),
      fetchImpl,
      timeoutMs: 5000,
      context: "Test model",
    })
    expect(fetchCount).toBe(1)
    expect(Array.from(await readFile(cachedPath))).toEqual([10, 20, 30, 40])

    await expect(verifyFileSha256Integrity(cachedPath, sha256Hex(payload))).resolves.toBeUndefined()

    const second = await fetchCachedRemoteBytes({
      url: "https://example.com/models/triage/model.onnx",
      assetName: "model.onnx",
      isPrimaryModel: true,
      cache: true,
      cacheDir,
      integrity: sha256Hex(payload),
      fetchImpl,
      timeoutMs: 5000,
      context: "Test model",
    })
    expect(Array.from(second)).toEqual([10, 20, 30, 40])
    expect(fetchCount).toBe(1)

    // Corrupt cached file on disk -> verify self-healing re-fetch
    await writeFile(cachedPath, new Uint8Array([99, 99]))
    const healed = await ensureCachedRemoteFile({
      url: "https://example.com/models/triage/model.onnx",
      assetName: "model.onnx",
      isPrimaryModel: true,
      cache: true,
      cacheDir,
      integrity: sha256Hex(payload),
      fetchImpl,
      timeoutMs: 5000,
      context: "Test model",
    })
    expect(fetchCount).toBe(2)
    expect(Array.from(await readFile(healed))).toEqual([10, 20, 30, 40])
  })

  it("does not write to disk cache when integrity verification fails", async () => {
    const cacheDir = await makeTempDir()
    const badBytes = new Uint8Array([1, 2, 3])
    const goodBytes = new Uint8Array([4, 5, 6])
    let call = 0
    const fetchImpl = (async () => {
      call += 1
      return new Response(call === 1 ? badBytes : goodBytes, { status: 200 })
    }) as unknown as typeof fetch

    await expect(
      fetchCachedRemoteBytes({
        url: "https://example.com/models/triage/model.onnx",
        assetName: "model.onnx",
        isPrimaryModel: true,
        cache: true,
        cacheDir,
        integrity: sha256Hex(goodBytes),
        fetchImpl,
        timeoutMs: 5000,
        context: "Test model",
      }),
    ).rejects.toThrow(/SHA-256 integrity mismatch/)

    const recovered = await fetchCachedRemoteBytes({
      url: "https://example.com/models/triage/model.onnx",
      assetName: "model.onnx",
      isPrimaryModel: true,
      cache: true,
      cacheDir,
      integrity: sha256Hex(goodBytes),
      fetchImpl,
      timeoutMs: 5000,
      context: "Test model",
    })
    expect(Array.from(recovered)).toEqual([4, 5, 6])
    expect(call).toBe(2)
  })
})
