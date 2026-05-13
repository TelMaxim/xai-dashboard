import axios, { AxiosError } from 'axios'

const client = axios.create({ baseURL: '/api' })

export interface FeatureImportance {
  feature: string
  importance: number
}

export interface AgreementMetrics {
  spearman_correlation: number
  top_k_overlap: number
  k: number
}

export interface FeatureDetail {
  feature: string
  value: number
  p5: number
  p95: number
}

export interface TabularResult {
  prediction: number
  predicted_class: string
  probabilities: Record<string, number>
  shap_features: FeatureImportance[]
  lime_features: FeatureImportance[]
  agreement: AgreementMetrics
  verdict: string
  expected_value: number
  feature_details: FeatureDetail[]
}

export interface ImageResult {
  original_image: string
  overlay_image: string
  predicted_class: string
  class_index: number
  confidence: number
  method: string
  layer: string
}

export interface CascadeStep {
  label: string
  cosine_similarity: number
  spearman_correlation: number
  top5_overlap: number
}

export interface MethodSanity {
  parameter_randomization: CascadeStep[]
  data_randomization: CascadeStep
}

export interface SanityResult {
  prediction: number
  predicted_class: string
  shap: MethodSanity
  lime: MethodSanity
}

export interface MethodStability {
  lipschitz_estimate: number
  mean_cosine_similarity: number
  cv_mean: number
  cv_per_feature: number[]
}

export interface StabilityResult {
  prediction: number
  predicted_class: string
  n_features: number
  feature_names: string[]
  n_repeats: number
  n_perturbations: number
  shap: MethodStability
  lime: MethodStability
}

export interface FaithfulnessCurve {
  baseline: string
  insertion_auc: number
  deletion_auc: number
  insertion_curve: number[]
  deletion_curve: number[]
  steps: number[]
}

export interface FaithfulnessResult {
  prediction: number
  predicted_class: string
  n_features: number
  shap_baselines: FaithfulnessCurve[]
  lime_baselines: FaithfulnessCurve[]
}

export interface InsertionDeletionPoint {
  fraction: number
  probability: number
}

export interface ImageFaithfulnessResult {
  insertion_curve: InsertionDeletionPoint[]
  deletion_curve: InsertionDeletionPoint[]
  insertion_auc: number
  deletion_auc: number
  baseline: string
  method: string
  predicted_class: string
  class_index: number
}

export interface ImageSanityResult {
  method: string
  target_layer: string
  stages: string[]
  ssim: number[]
  pearson: number[]
  spearman: number[]
  heatmaps_base64: string[]
  seed: number
}

export interface GlobalSHAPResult {
  feature_names: string[]
  shap_matrix: number[][]      // (n_samples, n_features) — матрица SHAP
  feature_matrix: number[][]   // сырые значения для цветовой кодировки beeswarm
  expected_value: number
  n_samples: number
  predicted_class: string
  prediction: number
}

export interface PredictProbaResult {
  prediction: number
  predicted_class: string
  probabilities: Record<string, number>
}

export interface TaskSubmit {
  task_id: string
  status: string
}

export type TaskState = 'PENDING' | 'STARTED' | 'PROGRESS' | 'SUCCESS' | 'FAILURE'

export interface TaskStatus {
  task_id: string
  status: TaskState
  stage?: string
  result?: TabularResult | ImageResult | GlobalSHAPResult | ImageFaithfulnessResult | ImageSanityResult
  error?: string
}

// ── Асинхронная отправка задач (Celery) ──────────────────────────────────────

export async function submitTabular(file?: File): Promise<TaskSubmit> {
  if (file) {
    const form = new FormData()
    form.append('file', file)
    const { data } = await client.post<TaskSubmit>('/tabular/analyze', form)
    return data
  }
  const { data } = await client.post<TaskSubmit>('/tabular/analyze')
  return data
}

export async function submitSanityChecks(file?: File): Promise<TaskSubmit> {
  if (file) {
    const form = new FormData()
    form.append('file', file)
    const { data } = await client.post<TaskSubmit>('/tabular/sanity-checks', form)
    return data
  }
  const { data } = await client.post<TaskSubmit>('/tabular/sanity-checks')
  return data
}

export async function submitStability(file?: File): Promise<TaskSubmit> {
  if (file) {
    const form = new FormData()
    form.append('file', file)
    const { data } = await client.post<TaskSubmit>('/tabular/stability', form)
    return data
  }
  const { data } = await client.post<TaskSubmit>('/tabular/stability')
  return data
}

export async function submitFaithfulness(file?: File): Promise<TaskSubmit> {
  if (file) {
    const form = new FormData()
    form.append('file', file)
    const { data } = await client.post<TaskSubmit>('/tabular/faithfulness', form)
    return data
  }
  const { data } = await client.post<TaskSubmit>('/tabular/faithfulness')
  return data
}

export async function submitGlobalSHAP(predClass: number = 0, nSamples: number = 100): Promise<TaskSubmit> {
  const { data } = await client.post<TaskSubmit>(
    `/tabular/global-shap?pred_class=${predClass}&n_samples=${nSamples}`,
  )
  return data
}

export async function submitImage(
  file: File,
  method: string = 'gradcam',
  layer: string = 'layer4',
): Promise<TaskSubmit> {
  const form = new FormData()
  form.append('file', file)
  const { data } = await client.post<TaskSubmit>(
    `/image/analyze?method=${method}&layer=${layer}`,
    form,
  )
  return data
}

export async function submitImageFaithfulness(
  file: File,
  method: string = 'gradcam',
  layer: string = 'layer4',
  baseline: string = 'zero',
  nSteps: number = 50,
): Promise<TaskSubmit> {
  const form = new FormData()
  form.append('file', file)
  const { data } = await client.post<TaskSubmit>(
    `/image/faithfulness?method=${method}&layer=${layer}&baseline=${baseline}&n_steps=${nSteps}`,
    form,
  )
  return data
}

export async function submitImageSanity(
  file: File,
  method: string = 'gradcam',
  targetLayer: string = 'layer4',
): Promise<TaskSubmit> {
  const form = new FormData()
  form.append('file', file)
  const { data } = await client.post<TaskSubmit>(
    `/image/sanity?method=${method}&target_layer=${targetLayer}`,
    form,
  )
  return data
}

export async function pollTask(taskId: string): Promise<TaskStatus> {
  const { data } = await client.get<TaskStatus>(`/tasks/${taskId}`)
  return data
}

// ── Синхронные запросы (?sync=true) ──────────────────────────────────────────

export async function analyzeTabular(file?: File): Promise<TabularResult> {
  if (file) {
    const form = new FormData()
    form.append('file', file)
    const { data } = await client.post<TabularResult>('/tabular/analyze?sync=true', form)
    return data
  }
  const { data } = await client.post<TabularResult>('/tabular/analyze?sync=true')
  return data
}

export async function analyzeImage(
  file: File,
  method: string = 'gradcam',
  layer: string = 'layer4',
): Promise<ImageResult> {
  const form = new FormData()
  form.append('file', file)
  const { data } = await client.post<ImageResult>(
    `/image/analyze?sync=true&method=${method}&layer=${layer}`,
    form,
  )
  return data
}

export async function predictProba(features: Record<string, number>): Promise<PredictProbaResult> {
  const { data } = await client.post<PredictProbaResult>('/tabular/predict-proba', { features })
  return data
}

export function extractError(err: unknown): string {
  if (err instanceof AxiosError) {
    const detail = err.response?.data?.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) return detail.map((d) => d.msg).join(', ')
    return err.message
  }
  return String(err)
}
