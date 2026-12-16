# Changelog


## v0.2.0

[compare changes](https://github.com/Aft1n/elysia-local-model/compare/v0.1.1...v0.2.0)

### 🚀 Enhancements

- Port `nuxt-local-model` v0.3.0 features, streaming, governance, GGUF, and Elysia v2 APIs ([5f213e1](https://github.com/Aft1n/elysia-local-model/commit/5f213e1))
  - Modular subpath exports with `"sideEffects": false` and lazy runtime imports
  - Server concurrency/memory governance (`serverLimits`: FIFO `ConcurrencyLimiter`, LRU/idle-TTL `ServerModelPool`)
  - Token streaming (`.stream()`), native Elysia `sse()` streaming, and `serverWorker` threads with zero-copy `TypedArray` transfers
  - Decision model disk caching, streaming SHA-256 integrity pinning, and auto-narrowed TypeScript answers
  - Optional GGUF engine (`node-llama-cpp`) and multi-file progress status tracking
  - Elysia v2 `useModel`/`useDecision` macros, `DecisionRequestSchema` / `DecisionResultSchema`, `503` queue-timeout error handling, `onStart`/`onStop` lifecycle hooks, and opt-in `healthRoute`

### ❤️ Contributors

- Aft1n <aftinhb@gmail.com>

## v0.1.1


### 🚀 Enhancements

- Run local Transformers.js models and decision models in Elysia v2 ([cd693ac](https://github.com/Aft1n/elysia-local-model/commit/cd693ac))

### 🏡 Chore

- Npm release pipeline and CI ([d3ae8bb](https://github.com/Aft1n/elysia-local-model/commit/d3ae8bb))

### ❤️ Contributors

- Aft1n <aftinhb@gmail.com>

