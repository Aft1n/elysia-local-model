# elysia-local-model [![npm version][npm-version-src]][npm-version-href]

An [Elysia](https://elysiajs.com) v2 plugin for running local AI models in-process or on worker threads — supporting **Hugging Face Transformers.js** pipelines, typed **ONNX Decision Models**, and optional **GGUF** (`node-llama-cpp`) inference. Server-side sibling of [nuxt-local-model](https://github.com/Aft1n/nuxt-local-model).

## Features

- **Transformers.js v4 & native ONNX Runtime** (`onnxruntime-node`) with graceful fallback
- **Typed Decision Models** (`noul`, `choice`, `score`) with auto-narrowed TypeScript answers, disk caching, and streaming SHA-256 integrity pinning
- **Optional GGUF engine** (`engine: "gguf"`) via peer `node-llama-cpp`
- **Server Worker Threads** (`serverWorker: true`) with zero-copy `TypedArray` transfers (`transfer: "typed-array"`)
- **Native Elysia v2 integration**:
  - Zero-codegen alias & task TypeScript inference
  - `localModel.sse()` for native Server-Sent Events token streaming
  - `localModel.decide()` for one-shot narrowed decision queries
  - Route-level `useModel` and `useDecision` Elysia macros
  - Ready-to-use TypeBox schemas (`elysia-local-model/schemas`)
  - Automatic `onStart` prewarming, `onStop` disposal, and `503 Service Unavailable` mapping for concurrency queue timeouts
  - Opt-in `healthRoute` (`/_local-model/health`) and live `status()` / `stats()` inspection
- **Production server governance** via `serverLimits` (per-model FIFO `maxConcurrency` semaphore with `queueTimeoutMs`, LRU `maxLoadedModels`, and `idleTimeoutMs` eviction)
- **Modular subpath exports** and `"sideEffects": false` for minimal footprint

## Install

```bash
bun add elysia-local-model
```

Optional peers as needed:

```bash
# Required for shared-prefix decision models
bun add @huggingface/tokenizers

# Optional for GGUF models
bun add node-llama-cpp
```

## Quick Start

```ts
import { Elysia, t } from "elysia"
import { localModel } from "elysia-local-model"

const app = new Elysia()
  .use(localModel({
    cacheDir: "./.ai-models",
    serverWorker: true,
    serverLimits: {
      maxLoadedModels: 2,
      idleTimeoutMs: 5 * 60_000,
      maxConcurrency: 2,
      queueTimeoutMs: 15_000,
    },
    models: {
      embedding: {
        task: "feature-extraction",
        model: "Xenova/all-MiniLM-L6-v2",
        options: { dtype: "q8" },
      },
      chat: {
        task: "text-generation",
        model: "HuggingFaceTB/SmolLM2-135M-Instruct",
        options: { dtype: "q4" },
      },
    },
    prewarm: ["embedding"],
  }))
  .get("/embed", async ({ localModel }) => {
    return localModel.run("embedding", "hello world", {
      pooling: "mean",
      normalize: true,
      transfer: "typed-array",
    })
  })
  .get("/stream", ({ localModel, query, request }) =>
    localModel.sse("chat", query.q ?? "Hello!", {
      signal: request.signal,
      event: "token",
    }),
  )
  .post("/macro", {
    useModel: "embedding",
    body: t.Object({ text: t.String() }),
  }, ({ model, body }) => model(body.text))
  .listen(3000)
```

## Decorated `localModel` API

| Method | Description |
| --- | --- |
| `get(name, callOptions?)` | Cached runner for the alias with `.stream()` and ref-counted `.dispose()`. |
| `run(name, input, callOptions?)` | Load the alias's runner and execute one input through it. |
| `stream(name, input, options?)` | Async iterable of `{ token, done? }` chunks (uses `TextStreamer` when available). |
| `sse(name, input, options?)` | Async generator yielding native Elysia `sse(...)` frames (supports `signal`, `event`, `includeDone`). |
| `decision(name, overrides?)` | Cached decision model adapter (`ServerDecisionModel`). |
| `decide(name, request, options?)` | One-shot typed decision call returning auto-narrowed `answers`. |
| `prewarm(targets?)` | Warm configured or explicitly specified `models` / `decisionModels`. |
| `status(name?)` | Status snapshot (`idle` / `loading` / `ready` / `error`, byte progress) for one or all aliases. |
| `stats()` | Live runtime, pipeline pool, decision pool, and concurrency limiter metrics. |
| `dispose(name?)` | Dispose one alias or reset all cached pipelines and decision sessions. |

## Config

| Option | Default | Description |
| --- | --- | --- |
| `name` | `"elysia-local-model"` | Elysia plugin name (paired with deterministic config `seed` for deduplication). |
| `runtime` | `"auto"` | Server runtime (`"auto"`, `"bun"`, `"deno"`, `"node"`). |
| `models` | `{}` | Named pipeline (`transformers`) or `gguf` aliases. |
| `decisionModels` | `{}` | Named ONNX decision model definitions. |
| `cacheDir` | `./.ai-models` | Disk cache folder for weights. Also `ELYSIA_LOCAL_MODEL_CACHE_DIR`. |
| `allowRemoteModels` | `true` | Allow fetching models from the Hugging Face Hub. |
| `allowLocalModels` | `true` | Allow loading model files from disk. |
| `defaultTask` | `"feature-extraction"` | Pipeline task used when an alias omits `task`. |
| `prewarm` / `serverPrewarm` | `false` | `true`, alias list, or `{ models, decisionModels }` warmed on Elysia `onStart`. |
| `serverWorker` | `false` | Run Transformers.js inference inside `node:worker_threads` workers. |
| `serverWorkerEntry` | — | Custom server worker entrypoint path. |
| `serverWorkerTimeoutMs` | `120_000` | Per-request timeout for worker runs. |
| `serverLimits` | — | `{ maxLoadedModels, idleTimeoutMs, maxConcurrency, queueTimeoutMs }`. |
| `disposeOnStop` | `true` | Dispose all loaded models cleanly on Elysia `onStop`. |
| `healthRoute` | `false` | Set `true` for `GET /_local-model/health` or pass a custom path string. |
| `macros` | `true` | Register `useModel` and `useDecision` route macros. |
| `debug` | `false` | Enable verbose worker debug logs. |

## Decision Models

Typed local judgements (`noul`, `choice`, `score`) executed over ONNX — matching `nuxt-local-model`'s wire format, caching, and SHA-256 integrity pinning:

```ts
import { Elysia } from "elysia"
import { localModel } from "elysia-local-model"
import { DecisionRequestSchema, DecisionResultSchema } from "elysia-local-model/schemas"

const app = new Elysia()
  .use(localModel({
    cacheDir: "./.ai-models",
    decisionModels: {
      bekko: {
        source: "hotchpotch/bekko-system-one-v0-17m",
        subdir: "onnx_browser",
        adapter: "shared-prefix",
        cache: true,
        integrity: {
          "model.onnx": "sha256-...",
        },
      },
    },
  }))
  .post("/triage", {
    body: DecisionRequestSchema,
    response: DecisionResultSchema,
  }, async ({ localModel, body, request }) => {
    return localModel.decide("bekko", body, { signal: request.signal })
  })
```

Remote weights with `cache: true` stream directly to disk while computing SHA-256 hashes incrementally in constant memory, then pass the verified local file path to ONNX Runtime without duplicating large weights in the JS heap.

## GGUF Models

Configure `engine: "gguf"` with a local `.gguf` file, `https://` URL, or `owner/repo/file.gguf` Hugging Face shorthand (requires optional peer `node-llama-cpp`):

```ts
localModel({
  models: {
    localLlm: {
      engine: "gguf",
      source: "Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf",
      integrity: "sha256-...",
    },
  },
})
```

## Modular Subpath Exports

- `elysia-local-model` — Elysia plugin + full API
- `elysia-local-model/config` — zero-dependency `defineLocalModelConfig` and TypeScript types
- `elysia-local-model/transformers` — standalone pipeline loader (`loadLocalModel`, `resetLocalModelCache`)
- `elysia-local-model/decision` — standalone decision session loader (`getDecisionModel`, `resetDecisionModelCache`)
- `elysia-local-model/decision/onnx` — single-graph ONNX decision adapter
- `elysia-local-model/decision/shared-prefix` — manifest-directory shared-prefix adapter
- `elysia-local-model/decision/validate` — zero-dependency request/question validator
- `elysia-local-model/engines/gguf` — standalone `node-llama-cpp` GGUF runner
- `elysia-local-model/limits` — standalone `ConcurrencyLimiter` and `ServerModelPool`
- `elysia-local-model/schemas` — Elysia TypeBox schemas (`DecisionRequestSchema`, `DecisionResultSchema`, etc.)
- `elysia-local-model/worker` — server worker thread entrypoint

## License

MIT

[npm-version-src]: https://img.shields.io/npm/v/elysia-local-model?style=flat-square
[npm-version-href]: https://www.npmjs.com/package/elysia-local-model
