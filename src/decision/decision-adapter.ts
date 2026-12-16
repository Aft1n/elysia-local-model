import type { DecisionModelAdapter, DecisionModelAdapterBase, DecisionModelLoadOptions } from "../types"

export type DecisionAdapterFactory = (
  options: DecisionModelLoadOptions,
) => Promise<DecisionModelAdapter | DecisionModelAdapterBase> | DecisionModelAdapter | DecisionModelAdapterBase

const DEFAULT_TOKENIZER = "Xenova/all-MiniLM-L6-v2"
const DISALLOWED_ADAPTER_SCHEMES = /^(?:https?|data|blob|javascript):/i

function resolveFactory(loaded: unknown): DecisionAdapterFactory | undefined {
  if (typeof loaded === "function") return loaded as DecisionAdapterFactory
  if (loaded && typeof loaded === "object" && "default" in loaded) {
    const fallback = (loaded as { default?: unknown }).default
    if (typeof fallback === "function") return fallback as DecisionAdapterFactory
  }
  return undefined
}

async function createTextEncoder(tokenizer?: string, maxTokens?: number) {
  const { AutoTokenizer } = await import("@huggingface/transformers")
  // Loaded once per adapter instance: a tokenizer is a multi-megabyte vocab.
  const instance = await AutoTokenizer.from_pretrained(tokenizer ?? DEFAULT_TOKENIZER)
  return async (text: string) => {
    const encoded = await instance(text, {
      padding: true,
      truncation: true,
      ...(maxTokens === undefined ? {} : { max_length: maxTokens }),
    })
    return encoded as unknown as {
      input_ids: unknown
      attention_mask?: unknown
      token_type_ids?: unknown
    }
  }
}

/**
 * Resolve a configured decision model adapter specifier to a factory.
 *
 * - `"shared-prefix"` loads the bundled manifest-directory adapter lazily.
 * - `undefined` loads the bundled single-graph ONNX adapter lazily.
 * - Custom specifiers are dynamically imported on the server, rejecting remote/data/blob URL schemes.
 */
export async function resolveDecisionAdapter(
  specifier: string | undefined,
  options: { allowCustomSpecifier: boolean } = { allowCustomSpecifier: true },
): Promise<DecisionAdapterFactory> {
  if (specifier?.toLowerCase() === "shared-prefix") {
    const { createDecisionSharedPrefixAdapter } = await import("./decision-shared-prefix")
    return loadOptions => createDecisionSharedPrefixAdapter(loadOptions)
  }

  if (!specifier) {
    const { createDecisionOnnxAdapter } = await import("./decision-onnx")
    return async loadOptions =>
      createDecisionOnnxAdapter({
        ...loadOptions,
        encode: await createTextEncoder(loadOptions.tokenizer, loadOptions.maxTokens),
      })
  }

  if (!options.allowCustomSpecifier) {
    throw new Error(
      `Decision model adapter "${specifier}" cannot be loaded dynamically in this context. `
      + "Pass a factory function via `adapter` override instead.",
    )
  }

  if (DISALLOWED_ADAPTER_SCHEMES.test(specifier.trim())) {
    throw new Error(
      `Decision model adapter "${specifier}" uses a disallowed URL scheme. `
      + "Use a local file path, package name, or bundled preset.",
    )
  }

  const loaded = await import(specifier)
  const factory = resolveFactory(loaded)
  if (!factory) {
    throw new Error(
      `Decision model adapter "${specifier}" must export a factory function returning a DecisionModelAdapter.`,
    )
  }
  return factory
}

export async function createDecisionAdapter(
  definition: DecisionModelLoadOptions,
  override: DecisionAdapterFactory | undefined,
  options: { allowCustomSpecifier: boolean } = { allowCustomSpecifier: true },
): Promise<DecisionModelAdapter> {
  const factory = override ?? (await resolveDecisionAdapter(definition.adapter, options))
  return (await factory(definition)) as DecisionModelAdapter
}
