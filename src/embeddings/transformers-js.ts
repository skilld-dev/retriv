import type { EmbeddingConfig, EmbeddingProvider, ResolvedEmbedding } from '../types'
import { rm } from 'node:fs/promises'
import { env, pipeline } from '@huggingface/transformers'
import { getModelDimensions, getModelMaxTokens, resolveModelForPreset } from './model-info'

export interface TransformersProgressInfo {
  status: 'initiate' | 'download' | 'progress' | 'done' | 'ready'
  name: string
  file: string
  progress?: number
  loaded?: number
  total?: number
}

/** Execution device supported by Transformers.js */
export type TransformersDevice
  = | 'auto'
    | 'cpu'
    | 'gpu'
    | 'wasm'
    | 'webgpu'
    | 'cuda'
    | 'dml'
    | 'coreml'
    | 'webnn'
    | 'webnn-npu'
    | 'webnn-gpu'
    | 'webnn-cpu'

/** Quantization level supported by Transformers.js */
export type TransformersDtype
  = | 'auto'
    | 'fp32'
    | 'fp16'
    | 'q8'
    | 'int8'
    | 'uint8'
    | 'q4'
    | 'bnb4'
    | 'q4f16'
    | 'q2'
    | 'q2f16'
    | 'q1'
    | 'q1f16'

export interface TransformersEmbeddingOptions {
  /** Model name (e.g., 'bge-base-en-v1.5' or 'Xenova/bge-base-en-v1.5') */
  model?: string
  /** Embedding dimensions (auto-detected for known models) */
  dimensions?: number
  /**
   * Execution device or per-file device map.
   * Transformers.js selects the device when this option is omitted.
   */
  device?: TransformersDevice | Record<string, TransformersDevice>
  /**
   * Data type or per-file data type map. Defaults to `'fp32'`.
   */
  dtype?: TransformersDtype | Record<string, TransformersDtype>
  /** Called with model download progress (initiate → download → progress → done → ready) */
  onProgress?: (info: TransformersProgressInfo) => void
}

/**
 * Clear corrupted model cache, returns true if cleared and retry should be attempted
 */
async function clearCorruptedCache(error: unknown, model: string): Promise<boolean> {
  const isProtobufError = error instanceof Error
    && (error.message?.includes('Protobuf parsing failed') || String(error.cause)?.includes('Protobuf parsing failed'))

  if (!isProtobufError || !env.cacheDir)
    return false

  const modelPath = `${env.cacheDir}/${model}`
  await rm(modelPath, { recursive: true, force: true }).catch(() => {})
  console.warn(`[retriv] Cleared corrupted model cache for ${model}, retrying...`)
  return true
}

/**
 * Transformers.js embedding provider (local, in-browser compatible)
 *
 * @example
 * ```ts
 * import { transformersJs } from 'retriv/embeddings/transformers-js'
 * import { sqliteVec } from 'retriv/db/sqlite-vec'
 *
 * // Auto-resolves model name and dimensions for known models
 * const db = await sqliteVec({
 *   path: 'vectors.db',
 *   embeddings: transformersJs({ model: 'bge-base-en-v1.5' }),
 * })
 *
 * // Run inference with WebGPU
 * const fast = await sqliteVec({
 *   path: 'vectors.db',
 *   embeddings: transformersJs({ model: 'bge-base-en-v1.5', device: 'webgpu' }),
 * })
 * ```
 */
export function transformersJs(options: TransformersEmbeddingOptions = {}): EmbeddingConfig {
  const baseModel = options.model ?? 'bge-small-en-v1.5'
  const model = resolveModelForPreset(baseModel, 'transformers.js')
  let cached: ResolvedEmbedding | null = null

  return {
    async resolve() {
      if (cached)
        return cached

      const pipelineOpts: Record<string, unknown> = { dtype: options.dtype ?? 'fp32' }
      if (options.device !== undefined)
        pipelineOpts.device = options.device
      if (options.onProgress)
        pipelineOpts.progress_callback = options.onProgress

      const extractor = await pipeline('feature-extraction', model, pipelineOpts)
        .catch(async (err) => {
          if (await clearCorruptedCache(err, model))
            return pipeline('feature-extraction', model, pipelineOpts)
          throw err
        })

      let dimensions = options.dimensions ?? getModelDimensions(model)
      if (!dimensions) {
        const probe = await extractor(['dimension probe'], { pooling: 'mean', normalize: true })
        dimensions = (probe.data as Float32Array).length
      }
      if (!dimensions)
        throw new Error(`Could not determine dimensions for model ${model}. Please specify the dimensions option.`)

      const embedder: EmbeddingProvider = async (texts) => {
        const output = await extractor(texts, { pooling: 'mean', normalize: true })
        const data = output.data as Float32Array
        if (data.length !== texts.length * dimensions)
          throw new Error(`[transformers-js] ${model} returned ${data.length / texts.length} dimensions per text, expected ${dimensions}. Fix or drop the dimensions option.`)
        const results: Float32Array[] = Array.from({ length: texts.length })
        for (let i = 0; i < texts.length; i++)
          results[i] = data.slice(i * dimensions, (i + 1) * dimensions)
        return results
      }

      cached = { embedder, dimensions, maxTokens: getModelMaxTokens(model) }
      return cached
    },
  }
}
