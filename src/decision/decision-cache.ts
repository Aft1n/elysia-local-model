import { createHash } from "node:crypto"
import { createReadStream, createWriteStream } from "node:fs"
import { access, mkdir, readFile, rename, unlink, writeFile } from "node:fs/promises"
import { dirname, resolve, sep } from "node:path"
import { LocalModelIntegrityError } from "../errors"
import { fetchRemoteAsset } from "./decision-ort"
import { assertSafeRelativePath } from "./decision-source"

const SHA256_PREFIX = "sha256-"

/**
 * Resolve which integrity pin applies to a given asset filename.
 * String integrity pins apply only to the primary model file (`.onnx` / `.gguf`).
 */
export function resolveIntegrityPin(
  integrity: string | Record<string, string> | undefined,
  assetName: string,
  isPrimaryModel: boolean,
): string | undefined {
  if (!integrity) return undefined
  if (typeof integrity === "string") {
    return isPrimaryModel ? integrity : undefined
  }
  return integrity[assetName]
}

function parseSha256Pin(expected: string, label: string): { trimmed: string; spec: string } {
  const trimmed = expected.trim()
  if (!trimmed.toLowerCase().startsWith(SHA256_PREFIX)) {
    throw new LocalModelIntegrityError(
      `Invalid integrity pin for ${label}: expected "sha256-<hex|base64>", received "${expected}".`,
    )
  }
  const spec = trimmed.slice(SHA256_PREFIX.length)
  if (!spec) {
    throw new LocalModelIntegrityError(`Invalid integrity pin for ${label}: empty SHA-256 digest.`)
  }
  return { trimmed, spec }
}

function assertHashMatches(digest: Buffer, expected: string, label: string): void {
  const { trimmed, spec } = parseSha256Pin(expected, label)
  const actualHex = digest.toString("hex")
  const actualBase64 = digest.toString("base64")
  const matchesHex = /^[0-9a-f]{64}$/i.test(spec) && spec.toLowerCase() === actualHex
  const matchesBase64 = spec === actualBase64

  if (!matchesHex && !matchesBase64) {
    throw new LocalModelIntegrityError(
      `SHA-256 integrity mismatch for ${label}: expected ${trimmed}, got sha256-${actualHex}.`,
    )
  }
}

/**
 * Verify SHA-256 digest of `bytes` against `"sha256-<hex>"` or `"sha256-<base64>"`.
 */
export async function verifySha256Integrity(
  bytes: Uint8Array,
  expected: string,
  label: string,
): Promise<void> {
  parseSha256Pin(expected, label)
  const digest = createHash("sha256").update(bytes).digest()
  assertHashMatches(digest, expected, label)
}

/**
 * Stream-hash a local file in O(1) JS memory and verify its SHA-256 pin.
 */
export async function verifyFileSha256Integrity(
  filePath: string,
  expected: string,
  label = filePath,
): Promise<void> {
  parseSha256Pin(expected, label)
  const digest = await new Promise<Buffer>((resolveHash, rejectHash) => {
    const hash = createHash("sha256")
    const stream = createReadStream(filePath)
    stream.on("data", chunk => hash.update(chunk))
    stream.on("error", rejectHash)
    stream.on("end", () => resolveHash(hash.digest()))
  })
  assertHashMatches(digest, expected, label)
}

function hashCacheKey(input: string): string {
  return createHash("sha256").update(input).digest("hex").slice(0, 24)
}

export function resolveDiskCachePath(
  cacheDir: string,
  url: string,
  assetName: string,
  namespace = "decision-models",
): string {
  const keyHash = hashCacheKey(url)
  const safeAsset = assertSafeRelativePath(assetName, "cached asset").replace(/\//g, "_")
  const root = resolve(cacheDir, namespace, keyHash)
  const target = resolve(root, safeAsset)
  if (!target.startsWith(`${root}${sep}`)) {
    throw new Error(`Cached asset "${assetName}" escapes cache directory.`)
  }
  return target
}

async function fileExists(path: string): Promise<boolean> {
  try {
    await access(path)
    return true
  } catch {
    return false
  }
}

export interface CachedRemoteAssetOptions {
  url: string
  assetName: string
  isPrimaryModel: boolean
  cache?: boolean
  cacheDir?: string
  namespace?: string
  integrity?: string | Record<string, string>
  fetchImpl?: typeof globalThis.fetch
  timeoutMs: number
  context: string
}

/**
 * Ensure a remote asset is downloaded, verified (streaming SHA-256), and
 * stored atomically in `cacheDir`, returning the verified local file path.
 * Native runtimes (`onnxruntime-node`, `node-llama-cpp`) can open this path
 * directly (via mmap / C++ I/O) without copying weights into JS heap memory.
 */
export async function ensureCachedRemoteFile(options: CachedRemoteAssetOptions): Promise<string> {
  const pin = resolveIntegrityPin(options.integrity, options.assetName, options.isPrimaryModel)
  const cacheDir = options.cacheDir?.trim() || "./.ai-models"
  const diskPath = resolveDiskCachePath(cacheDir, options.url, options.assetName, options.namespace)

  if (await fileExists(diskPath)) {
    if (!pin) return diskPath
    try {
      await verifyFileSha256Integrity(diskPath, pin, options.url)
      return diskPath
    } catch {
      await unlink(diskPath).catch(() => {})
    }
  }

  if (pin) parseSha256Pin(pin, options.url)

  const response = await fetchRemoteAsset(options.fetchImpl, options.url, options.timeoutMs, options.context)
  if (!response.ok) {
    throw new Error(`${options.context}: could not fetch ${options.url} (HTTP ${response.status}).`)
  }

  await mkdir(dirname(diskPath), { recursive: true })
  const tmpPath = `${diskPath}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`

  try {
    if (response.body) {
      const hash = pin ? createHash("sha256") : null
      const writer = createWriteStream(tmpPath)
      const reader = response.body.getReader()
      try {
        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          if (!value || value.byteLength === 0) continue
          if (hash) hash.update(value)
          if (!writer.write(value)) {
            await new Promise<void>((resolveDrain, rejectDrain) => {
              writer.once("drain", resolveDrain)
              writer.once("error", rejectDrain)
            })
          }
        }
        await new Promise<void>((resolveEnd, rejectEnd) => {
          writer.once("error", rejectEnd)
          writer.end(() => resolveEnd())
        })
      } catch (err) {
        writer.destroy()
        throw err
      } finally {
        reader.releaseLock()
      }
      if (hash && pin) {
        assertHashMatches(hash.digest(), pin, options.url)
      }
    } else {
      const bytes = new Uint8Array(await response.arrayBuffer())
      if (pin) await verifySha256Integrity(bytes, pin, options.url)
      await writeFile(tmpPath, bytes)
    }

    await rename(tmpPath, diskPath)
    return diskPath
  } catch (error) {
    await unlink(tmpPath).catch(() => {})
    throw error
  }
}

/**
 * Fetch a remote binary asset with optional disk persistence and SHA-256
 * integrity verification (verified before caching and on cache hits).
 */
export async function fetchCachedRemoteBytes(options: CachedRemoteAssetOptions): Promise<Uint8Array> {
  if (options.cache) {
    const cachedPath = await ensureCachedRemoteFile(options)
    const buf = await readFile(cachedPath)
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)
  }

  const pin = resolveIntegrityPin(options.integrity, options.assetName, options.isPrimaryModel)
  if (pin) parseSha256Pin(pin, options.url)

  const response = await fetchRemoteAsset(options.fetchImpl, options.url, options.timeoutMs, options.context)
  if (!response.ok) {
    throw new Error(`${options.context}: could not fetch ${options.url} (HTTP ${response.status}).`)
  }
  const bytes = new Uint8Array(await response.arrayBuffer())
  if (pin) {
    await verifySha256Integrity(bytes, pin, options.url)
  }
  return bytes
}

export async function fetchCachedRemoteText(options: CachedRemoteAssetOptions): Promise<string> {
  const bytes = await fetchCachedRemoteBytes(options)
  return new TextDecoder().decode(bytes)
}
