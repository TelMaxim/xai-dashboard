import { useEffect, useRef, useState } from 'react'
import Plot from 'react-plotly.js'
import { extractError, pollTask, submitImage, submitImageFaithfulness, submitImageSanity } from '../services/api'
import type { ImageFaithfulnessResult, ImageResult, ImageSanityResult, TaskState } from '../services/api'

type CAMMethod = 'gradcam' | 'gradcam_pp' | 'guided_bp'
type LayerChoice = 'layer1' | 'layer2' | 'layer3' | 'layer4'

function Spinner() {
  return (
    <svg
      className="animate-spin h-4 w-4 text-white inline mr-2"
      xmlns="http://www.w3.org/2000/svg"
      fill="none"
      viewBox="0 0 24 24"
    >
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
    </svg>
  )
}

const STAGE_LABELS: Record<TaskState, string> = {
  PENDING: 'Queued…',
  STARTED: 'Starting…',
  PROGRESS: '',
  SUCCESS: 'Done',
  FAILURE: 'Failed',
}

const METHOD_LABELS: Record<CAMMethod, string> = {
  gradcam: 'Grad-CAM',
  gradcam_pp: 'Grad-CAM++',
  guided_bp: 'Guided Backprop',
}

const LAYERS: LayerChoice[] = ['layer1', 'layer2', 'layer3', 'layer4']

export default function ImageTab() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [result, setResult] = useState<ImageResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [taskState, setTaskState] = useState<TaskState | null>(null)
  const [stage, setStage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [taskId, setTaskId] = useState<string | null>(null)
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null)

  // ── CAM controls ────────────────────────────────────────────────────────────
  const [camMethod, setCamMethod] = useState<CAMMethod>('gradcam')
  const [camLayer, setCamLayer] = useState<LayerChoice>('layer4')
  const [opacity, setOpacity] = useState(0.6)

  // ── Faithfulness state ───────────────────────────────────────────────────────
  const [faithBaseline, setFaithBaseline] = useState<'zero' | 'mean' | 'gaussian_blur'>('zero')
  const [faithResult, setFaithResult] = useState<ImageFaithfulnessResult | null>(null)
  const [faithLoading, setFaithLoading] = useState(false)
  const [faithError, setFaithError] = useState<string | null>(null)
  const [faithTaskId, setFaithTaskId] = useState<string | null>(null)
  const faithPollRef = useRef<ReturnType<typeof setInterval> | null>(null)

  // ── Sanity state ─────────────────────────────────────────────────────────────
  const [sanityResult, setSanityResult] = useState<ImageSanityResult | null>(null)
  const [sanityLoading, setSanityLoading] = useState(false)
  const [sanityStage, setSanityStage] = useState<string | null>(null)
  const [sanityError, setSanityError] = useState<string | null>(null)
  const [sanityTaskId, setSanityTaskId] = useState<string | null>(null)
  const sanityPollRef = useRef<ReturnType<typeof setInterval> | null>(null)

  // ── Polling loop ────────────────────────────────────────────────────────────
  useEffect(() => {
    if (!taskId) return

    pollRef.current = setInterval(async () => {
      try {
        const status = await pollTask(taskId)
        setTaskState(status.status)

        if (status.status === 'PROGRESS') {
          setStage(status.stage ?? null)
        } else if (status.status === 'SUCCESS') {
          clearInterval(pollRef.current!)
          setResult(status.result as ImageResult)
          setTaskId(null)
          setStage(null)
          setTaskState(null)
          setLoading(false)
        } else if (status.status === 'FAILURE') {
          clearInterval(pollRef.current!)
          setError(status.error ?? 'Analysis failed')
          setTaskId(null)
          setStage(null)
          setTaskState(null)
          setLoading(false)
        }
      } catch (err) {
        clearInterval(pollRef.current!)
        setError(extractError(err))
        setTaskId(null)
        setStage(null)
        setTaskState(null)
        setLoading(false)
      }
    }, 1500)

    return () => {
      if (pollRef.current) clearInterval(pollRef.current)
    }
  }, [taskId])

  // ── Faithfulness polling ──────────────────────────────────────────────────
  useEffect(() => {
    if (!faithTaskId) return

    faithPollRef.current = setInterval(async () => {
      try {
        const status = await pollTask(faithTaskId)
        if (status.status === 'SUCCESS') {
          clearInterval(faithPollRef.current!)
          setFaithResult(status.result as ImageFaithfulnessResult)
          setFaithTaskId(null)
          setFaithLoading(false)
        } else if (status.status === 'FAILURE') {
          clearInterval(faithPollRef.current!)
          setFaithError(status.error ?? 'Faithfulness computation failed')
          setFaithTaskId(null)
          setFaithLoading(false)
        }
      } catch (err) {
        clearInterval(faithPollRef.current!)
        setFaithError(extractError(err))
        setFaithTaskId(null)
        setFaithLoading(false)
      }
    }, 2000)

    return () => {
      if (faithPollRef.current) clearInterval(faithPollRef.current)
    }
  }, [faithTaskId])

  async function runFaithfulness() {
    if (!file) return
    setFaithLoading(true)
    setFaithError(null)
    setFaithResult(null)
    try {
      const submit = await submitImageFaithfulness(file, camMethod, camLayer, faithBaseline, 50)
      setFaithTaskId(submit.task_id)
    } catch (err) {
      setFaithError(extractError(err))
      setFaithLoading(false)
    }
  }

  // ── Sanity polling ────────────────────────────────────────────────────────
  useEffect(() => {
    if (!sanityTaskId) return

    sanityPollRef.current = setInterval(async () => {
      try {
        const status = await pollTask(sanityTaskId)
        if (status.status === 'PROGRESS') {
          setSanityStage(status.stage ?? null)
        } else if (status.status === 'SUCCESS') {
          clearInterval(sanityPollRef.current!)
          setSanityResult(status.result as ImageSanityResult)
          setSanityTaskId(null)
          setSanityStage(null)
          setSanityLoading(false)
        } else if (status.status === 'FAILURE') {
          clearInterval(sanityPollRef.current!)
          setSanityError(status.error ?? 'Sanity check failed')
          setSanityTaskId(null)
          setSanityStage(null)
          setSanityLoading(false)
        }
      } catch (err) {
        clearInterval(sanityPollRef.current!)
        setSanityError(extractError(err))
        setSanityTaskId(null)
        setSanityStage(null)
        setSanityLoading(false)
      }
    }, 2000)

    return () => {
      if (sanityPollRef.current) clearInterval(sanityPollRef.current)
    }
  }, [sanityTaskId])

  async function runSanity() {
    if (!file) return
    setSanityLoading(true)
    setSanityError(null)
    setSanityResult(null)
    setSanityStage(null)
    try {
      const submit = await submitImageSanity(file, camMethod, camLayer)
      setSanityTaskId(submit.task_id)
    } catch (err) {
      setSanityError(extractError(err))
      setSanityLoading(false)
    }
  }

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]
    if (!f) return
    setFile(f)
    if (preview) URL.revokeObjectURL(preview)
    setPreview(URL.createObjectURL(f))
    setResult(null)
    setError(null)
    setFaithResult(null)
    setFaithError(null)
    setSanityResult(null)
    setSanityError(null)
  }

  async function run() {
    if (!file) return
    setLoading(true)
    setError(null)
    setResult(null)
    setStage(null)
    setTaskState('PENDING')
    try {
      const submit = await submitImage(file, camMethod, camLayer)
      setTaskId(submit.task_id)
    } catch (err) {
      setError(extractError(err))
      setLoading(false)
      setTaskState(null)
    }
  }

  const stageLabel =
    taskState === 'PROGRESS' && stage
      ? stage
      : taskState
        ? STAGE_LABELS[taskState]
        : 'Analyzing…'

  return (
    <div className="space-y-5">
      {/* ── Upload + CAM controls ──────────────────────────────────── */}
      <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-4">
        <h2 className="text-base font-semibold text-gray-800">Upload Image</h2>

        {/* File picker + analyze button */}
        <div className="flex flex-wrap gap-3 items-center">
          <input
            type="file"
            accept="image/jpeg,image/png,.jpg,.jpeg,.png"
            onChange={handleFileChange}
            className="text-sm text-gray-600 file:mr-3 file:py-2 file:px-4 file:rounded-lg file:border-0
                       file:text-sm file:bg-blue-50 file:text-blue-700 hover:file:bg-blue-100 cursor-pointer"
          />
          <button
            disabled={!file || loading}
            onClick={run}
            className="px-4 py-2 bg-blue-600 text-white text-sm font-medium rounded-lg
                       disabled:opacity-40 hover:bg-blue-700 transition-colors"
          >
            {loading ? (
              <>
                <Spinner />
                {stageLabel}
              </>
            ) : (
              'Analyze Image'
            )}
          </button>
        </div>

        {/* CAM method selector */}
        <div className="flex flex-wrap gap-6 items-start">
          <div>
            <p className="text-xs font-medium text-gray-500 mb-1.5">Method</p>
            <div className="flex rounded-lg border border-gray-200 overflow-hidden">
              {(['gradcam', 'gradcam_pp', 'guided_bp'] as CAMMethod[]).map((m) => (
                <button
                  key={m}
                  onClick={() => setCamMethod(m)}
                  className={`px-3 py-1.5 text-sm font-medium transition-colors ${
                    camMethod === m ? 'bg-blue-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'
                  }`}
                >
                  {METHOD_LABELS[m]}
                </button>
              ))}
            </div>
          </div>

          <div
            className={camMethod === 'guided_bp' ? 'opacity-40 pointer-events-none' : ''}
            title={camMethod === 'guided_bp' ? 'Guided Backprop does not use a target layer — it produces a pixel-level gradient map' : undefined}
          >
            <p className="text-xs font-medium text-gray-500 mb-1.5">Target layer</p>
            <div className="flex rounded-lg border border-gray-200 overflow-hidden">
              {LAYERS.map((l) => (
                <button
                  key={l}
                  onClick={() => setCamLayer(l)}
                  className={`px-3 py-1.5 text-sm font-medium transition-colors ${
                    camLayer === l ? 'bg-blue-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'
                  }`}
                >
                  {l}
                </button>
              ))}
            </div>
          </div>
        </div>

        <p className="text-xs text-gray-400">
          Accepts JPEG and PNG. Classified with ResNet18 trained on ImageNet&nbsp;(1000 classes).
          Grad-CAM++ sharpens attribution on smaller objects; earlier layers highlight textures.
        </p>
      </div>

      {/* ── Error ──────────────────────────────────────────────────── */}
      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700">
          <span className="font-semibold">Error: </span>
          {error}
        </div>
      )}

      {/* ── Preview (before analysis) ──────────────────────────────── */}
      {preview && !result && !loading && (
        <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
          <h2 className="text-base font-semibold text-gray-800 mb-3">Preview</h2>
          <img
            src={preview}
            alt="preview"
            className="max-h-64 rounded-lg object-contain border border-gray-100"
          />
        </div>
      )}

      {/* ── Progress card ──────────────────────────────────────────── */}
      {loading && (
        <div className="bg-white rounded-xl border border-gray-200 p-10 shadow-sm">
          <div className="flex flex-col items-center gap-3 text-gray-400">
            <svg
              className="animate-spin h-8 w-8 text-blue-500"
              xmlns="http://www.w3.org/2000/svg"
              fill="none"
              viewBox="0 0 24 24"
            >
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
            <span className="text-sm">{stageLabel}</span>
          </div>
        </div>
      )}

      {/* ── Results ────────────────────────────────────────────────── */}
      {result && (
        <>
          {/* Prediction card */}
          <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
            <h2 className="text-base font-semibold text-gray-800 mb-4">Prediction</h2>
            <div className="flex flex-wrap gap-8">
              <div>
                <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Class</p>
                <p className="text-2xl font-bold text-gray-800 mt-1">{result.predicted_class}</p>
              </div>
              <div>
                <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Confidence</p>
                <p className="text-2xl font-bold text-blue-600 mt-1">
                  {(result.confidence * 100).toFixed(1)}%
                </p>
              </div>
              <div>
                <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">ImageNet index</p>
                <p className="text-2xl font-bold text-gray-400 mt-1">#{result.class_index}</p>
              </div>
              <div>
                <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Method</p>
                <p className="text-2xl font-bold text-gray-800 mt-1">
                  {METHOD_LABELS[result.method as CAMMethod] ?? result.method}
                </p>
              </div>
              <div>
                <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Layer</p>
                <p className="text-2xl font-bold text-gray-800 mt-1">{result.layer}</p>
              </div>
            </div>
          </div>

          {/* Visualization card */}
          <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-base font-semibold text-gray-800">
                {METHOD_LABELS[result.method as CAMMethod] ?? result.method} Visualization
              </h2>
              {/* Opacity slider */}
              <div className="flex items-center gap-3 min-w-[220px]">
                <label className="text-xs text-gray-500 whitespace-nowrap">
                  Overlay opacity
                </label>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={opacity}
                  onChange={(e) => setOpacity(parseFloat(e.target.value))}
                  className="flex-1 h-1.5 rounded-lg appearance-none bg-gray-200 accent-blue-500 cursor-pointer"
                />
                <span className="text-xs text-gray-500 tabular-nums w-8 text-right">
                  {Math.round(opacity * 100)}%
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
              <div>
                <p className="text-sm font-medium text-gray-500 mb-2">Original (224×224)</p>
                <img
                  src={`data:image/png;base64,${result.original_image}`}
                  alt="original"
                  className="w-full rounded-lg border border-gray-100"
                />
              </div>
              <div>
                <p className="text-sm font-medium text-gray-500 mb-2">
                  {METHOD_LABELS[result.method as CAMMethod] ?? result.method} Overlay
                </p>
                {/* Layered composite: original below, heatmap overlay on top with opacity */}
                <div className="relative w-full rounded-lg overflow-hidden border border-gray-100">
                  <img
                    src={`data:image/png;base64,${result.original_image}`}
                    alt="original base"
                    className="w-full block"
                  />
                  <img
                    src={`data:image/png;base64,${result.overlay_image}`}
                    alt="cam overlay"
                    className="absolute inset-0 w-full h-full object-cover"
                    style={{ opacity }}
                  />
                </div>
              </div>
            </div>

            <p className="text-xs text-gray-400">
              Red regions are most influential for the prediction.
              Target layer: <code className="font-mono">{result.layer}[-1]</code> of ResNet18.
              Use the opacity slider to blend the heatmap with the original.
            </p>
          </div>

          {/* Faithfulness card */}
          <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-4">
            <h2 className="text-base font-semibold text-gray-800">Insertion / Deletion Faithfulness</h2>
            <p className="text-xs text-gray-400">
              Pixels are revealed (insertion) or masked (deletion) in order of attribution importance.
              A faithful explanation has high insertion AUC and low deletion AUC.
            </p>

            {/* Controls */}
            <div className="flex flex-wrap gap-4 items-center">
              <div>
                <p className="text-xs font-medium text-gray-500 mb-1.5">Baseline</p>
                <div className="flex rounded-lg border border-gray-200 overflow-hidden">
                  {(['zero', 'mean', 'gaussian_blur'] as const).map((b) => (
                    <button
                      key={b}
                      onClick={() => setFaithBaseline(b)}
                      className={`px-3 py-1.5 text-sm font-medium transition-colors ${
                        faithBaseline === b ? 'bg-blue-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'
                      }`}
                    >
                      {b === 'zero' ? 'Black' : b === 'mean' ? 'ImageNet mean' : 'Blur'}
                    </button>
                  ))}
                </div>
              </div>
              <button
                disabled={faithLoading}
                onClick={runFaithfulness}
                className="px-4 py-2 bg-indigo-600 text-white text-sm font-medium rounded-lg
                           disabled:opacity-40 hover:bg-indigo-700 transition-colors self-end"
              >
                {faithLoading ? (
                  <>
                    <Spinner />
                    Computing…
                  </>
                ) : (
                  'Run Faithfulness'
                )}
              </button>
            </div>

            {faithError && (
              <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700">
                <span className="font-semibold">Error: </span>{faithError}
              </div>
            )}

            {faithResult && (
              <>
                {/* AUC summary */}
                <div className="flex flex-wrap gap-8">
                  <div>
                    <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Insertion AUC</p>
                    <p className="text-2xl font-bold text-green-600 mt-1">{faithResult.insertion_auc.toFixed(4)}</p>
                  </div>
                  <div>
                    <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Deletion AUC</p>
                    <p className="text-2xl font-bold text-red-500 mt-1">{faithResult.deletion_auc.toFixed(4)}</p>
                  </div>
                  <div>
                    <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Baseline</p>
                    <p className="text-2xl font-bold text-gray-800 mt-1">{faithResult.baseline}</p>
                  </div>
                </div>

                {/* Plotly chart */}
                <Plot
                  data={[
                    {
                      x: faithResult.insertion_curve.map((p) => p.fraction),
                      y: faithResult.insertion_curve.map((p) => p.probability),
                      type: 'scatter',
                      mode: 'lines',
                      name: `Insertion (AUC=${faithResult.insertion_auc.toFixed(3)})`,
                      line: { color: '#16a34a', width: 2 },
                    },
                    {
                      x: faithResult.deletion_curve.map((p) => p.fraction),
                      y: faithResult.deletion_curve.map((p) => p.probability),
                      type: 'scatter',
                      mode: 'lines',
                      name: `Deletion (AUC=${faithResult.deletion_auc.toFixed(3)})`,
                      line: { color: '#ef4444', width: 2 },
                    },
                  ]}
                  layout={{
                    height: 320,
                    margin: { t: 10, r: 20, b: 50, l: 55 },
                    xaxis: { title: 'Fraction of pixels', range: [0, 1], tickformat: '.0%' },
                    yaxis: { title: 'P(predicted class)', range: [0, 1] },
                    legend: { orientation: 'h', y: -0.2 },
                    paper_bgcolor: 'white',
                    plot_bgcolor: '#f9fafb',
                    font: { size: 12 },
                  }}
                  config={{ displayModeBar: false }}
                  style={{ width: '100%' }}
                />
              </>
            )}
          </div>

          {/* Sanity card */}
          <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-4">
            <h2 className="text-base font-semibold text-gray-800">Image Sanity Check</h2>
            <p className="text-xs text-gray-400">
              Cascading parameter randomization (Adebayo et al. 2018). Weights are randomized
              from output to input; a faithful method's heatmap should degrade as randomization progresses.
            </p>

            <div className="flex items-center gap-4">
              <button
                disabled={sanityLoading}
                onClick={runSanity}
                className="px-4 py-2 bg-purple-600 text-white text-sm font-medium rounded-lg
                           disabled:opacity-40 hover:bg-purple-700 transition-colors"
              >
                {sanityLoading ? (
                  <>
                    <Spinner />
                    {sanityStage ?? 'Running…'}
                  </>
                ) : (
                  'Run Sanity Check'
                )}
              </button>
              {sanityLoading && sanityStage && (
                <span className="text-xs text-gray-500 italic">{sanityStage}</span>
              )}
            </div>

            {sanityError && (
              <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700">
                <span className="font-semibold">Error: </span>{sanityError}
              </div>
            )}

            {sanityResult && (() => {
              const ssim5 = sanityResult.ssim[5] ?? 0
              const s = ssim5.toFixed(3)
              const verdict =
                ssim5 < 0.3
                  ? { icon: '✓', text: `Method is model-dependent — SSIM dropped from 1.0 to ${s} after full randomization, confirming the heatmap reflects the trained weights of ResNet18.`, cls: 'text-green-700 bg-green-50 border-green-200' }
                  : ssim5 <= 0.6
                  ? { icon: '⚠', text: `Method shows partial model dependence — SSIM only dropped to ${s} after full randomization. Some saliency may come from input structure alone.`, cls: 'text-yellow-700 bg-yellow-50 border-yellow-200' }
                  : { icon: '✗', text: `Method may NOT fully depend on learned weights — SSIM remains at ${s} after full randomization. This matches the phenomenon described by Adebayo et al. 2018 for Guided Backprop and similar methods.`, cls: 'text-red-700 bg-red-50 border-red-200' }

              const xLabels = ['Original', 'fc', 'fc+L4', 'fc+L4+L3', 'fc+L4+3+2', 'All']
              const xs = sanityResult.stages.map((_, i) => i)
              const yMin = Math.min(
                -0.05,
                ...sanityResult.pearson,
                ...sanityResult.spearman,
              )

              return (
                <>
                  {/* Thumbnail strip */}
                  <div className="flex flex-wrap gap-3">
                    {sanityResult.heatmaps_base64.map((b64, i) => (
                      <div key={i} className="flex flex-col items-center gap-1">
                        <img
                          src={`data:image/png;base64,${b64}`}
                          alt={sanityResult.stages[i]}
                          className="w-24 h-24 object-cover rounded border border-gray-200"
                        />
                        <span className="text-xs text-gray-500 text-center max-w-[96px] leading-tight">
                          {sanityResult.stages[i]}
                        </span>
                        <span className="text-xs font-mono text-gray-400">
                          {sanityResult.ssim[i].toFixed(3)}
                        </span>
                      </div>
                    ))}
                  </div>

                  {/* Line chart */}
                  <Plot
                    data={[
                      {
                        x: xs,
                        y: sanityResult.ssim,
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'SSIM',
                        line: { color: '#2563eb', dash: 'solid', width: 2 },
                      },
                      {
                        x: xs,
                        y: sanityResult.pearson,
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'Pearson',
                        line: { color: '#ea580c', dash: 'dash', width: 2 },
                      },
                      {
                        x: xs,
                        y: sanityResult.spearman,
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'Spearman',
                        line: { color: '#16a34a', dash: 'dot', width: 2 },
                      },
                    ]}
                    layout={{
                      height: 300,
                      margin: { t: 10, r: 20, b: 70, l: 55 },
                      xaxis: {
                        tickmode: 'array',
                        tickvals: xs,
                        ticktext: xLabels,
                        title: 'Randomization stage',
                      },
                      yaxis: {
                        title: 'Similarity to original',
                        range: [yMin, 1.05],
                      },
                      legend: { orientation: 'h', y: -0.35 },
                      paper_bgcolor: 'white',
                      plot_bgcolor: '#f9fafb',
                      font: { size: 12 },
                    }}
                    config={{ displayModeBar: false }}
                    style={{ width: '100%' }}
                  />

                  {/* Verdict */}
                  <div className={`rounded-lg border px-4 py-3 text-sm ${verdict.cls}`}>
                    <span className="font-semibold mr-1">{verdict.icon}</span>
                    {verdict.text}
                  </div>

                  {/* Citation */}
                  <p className="text-xs text-gray-400 italic">
                    Reference: Adebayo et al. 2018 "Sanity Checks for Saliency Maps" (NeurIPS 2018).
                    Parameter randomization test (cascading). Data randomization variant out of scope
                    for ImageNet-scale models.
                  </p>
                </>
              )
            })()}
          </div>
        </>
      )}
    </div>
  )
}
