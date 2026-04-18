import Plot from 'react-plotly.js'
import { useState } from 'react'
import type { MethodStability, StabilityResult } from '../services/api'

interface Props {
  result: StabilityResult
}

type XAIMethod = 'shap' | 'lime'

// ── Threshold helpers ─────────────────────────────────────────────────────────

function cvColor(v: number) {
  if (v < 0.1) return 'text-green-700'
  if (v < 0.3) return 'text-yellow-600'
  return 'text-red-600'
}

function lipColor(v: number) {
  if (v < 1.0) return 'text-green-700'
  if (v < 3.0) return 'text-yellow-600'
  return 'text-red-600'
}

function cosColor(v: number) {
  if (v > 0.9) return 'text-green-700'
  if (v > 0.7) return 'text-yellow-600'
  return 'text-red-600'
}

function cvLabel(v: number) {
  if (v < 0.1) return 'Stable'
  if (v < 0.3) return 'Moderate'
  return 'Unstable'
}

function lipLabel(v: number) {
  if (v < 1.0) return 'Stable'
  if (v < 3.0) return 'Moderate'
  return 'Unstable'
}

function cosLabel(v: number) {
  if (v > 0.9) return 'Stable'
  if (v > 0.7) return 'Moderate'
  return 'Unstable'
}

// ── Sub-components ────────────────────────────────────────────────────────────

function MetricBox({
  label,
  value,
  unit,
  valueClass,
  badge,
}: {
  label: string
  value: string
  unit?: string
  valueClass: string
  badge: string
}) {
  return (
    <div className="bg-gray-50 rounded-lg p-4">
      <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">{label}</p>
      <p className={`text-2xl font-bold mt-1 ${valueClass}`}>
        {value}
        {unit && <span className="text-sm font-normal text-gray-400 ml-1">{unit}</span>}
      </p>
      <p className="text-xs text-gray-500 mt-1">{badge}</p>
    </div>
  )
}

function CvChart({
  metrics,
  featureNames,
}: {
  metrics: MethodStability
  featureNames: string[]
}) {
  const MAX = 15
  // Sort by CV descending, take top MAX
  const indexed = metrics.cv_per_feature.map((v, i) => ({ v, name: featureNames[i] }))
  indexed.sort((a, b) => b.v - a.v)
  const top = indexed.slice(0, MAX).reverse()

  const colors = top.map(({ v }) =>
    v < 0.1 ? '#16a34a' : v < 0.3 ? '#d97706' : '#dc2626',
  )

  return (
    <Plot
      data={[
        {
          type: 'bar' as const,
          orientation: 'h' as const,
          x: top.map((d) => d.v),
          y: top.map((d) => d.name),
          marker: { color: colors },
          hovertemplate: '<b>%{y}</b><br>CV: %{x:.4f}<extra></extra>',
        },
      ]}
      layout={{
        margin: { l: 10, r: 30, t: 10, b: 40 },
        height: 380,
        xaxis: {
          title: 'Coefficient of Variation',
          zeroline: true,
          zerolinecolor: '#d1d5db',
          gridcolor: '#f3f4f6',
        },
        yaxis: { automargin: true, tickfont: { size: 11 } },
        plot_bgcolor: '#f9fafb',
        paper_bgcolor: '#ffffff',
      }}
      config={{ responsive: true, displayModeBar: false }}
      style={{ width: '100%' }}
    />
  )
}

// ── Main component ────────────────────────────────────────────────────────────

export default function StabilityCard({ result }: Props) {
  const [xaiMethod, setXaiMethod] = useState<XAIMethod>('shap')
  const metrics = xaiMethod === 'shap' ? result.shap : result.lime

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-gray-800">Stability Analysis</h2>
          <p className="text-xs text-gray-400 mt-0.5">
            {result.n_repeats} repeats · {result.n_perturbations} perturbations ·
            σ = 10 % of feature std
          </p>
        </div>
        <div className="flex rounded-lg border border-gray-200 overflow-hidden">
          {(['shap', 'lime'] as XAIMethod[]).map((m) => (
            <button
              key={m}
              onClick={() => setXaiMethod(m)}
              className={`px-3 py-1.5 text-sm font-medium transition-colors ${
                xaiMethod === m ? 'bg-blue-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'
              }`}
            >
              {m.toUpperCase()}
            </button>
          ))}
        </div>
      </div>

      {/* Summary metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <MetricBox
          label="Mean CV"
          value={metrics.cv_mean.toFixed(4)}
          valueClass={cvColor(metrics.cv_mean)}
          badge={cvLabel(metrics.cv_mean)}
        />
        <MetricBox
          label="Lipschitz estimate"
          value={metrics.lipschitz_estimate.toFixed(4)}
          valueClass={lipColor(metrics.lipschitz_estimate)}
          badge={lipLabel(metrics.lipschitz_estimate)}
        />
        <MetricBox
          label="Mean cosine similarity"
          value={metrics.mean_cosine_similarity.toFixed(4)}
          valueClass={cosColor(metrics.mean_cosine_similarity)}
          badge={cosLabel(metrics.mean_cosine_similarity)}
        />
      </div>

      {/* CV per feature chart */}
      <div>
        <p className="text-xs font-medium text-gray-500 uppercase tracking-wider mb-2">
          CV per feature — top 15 most variable ({xaiMethod.toUpperCase()})
        </p>
        <CvChart metrics={metrics} featureNames={result.feature_names} />
      </div>

      {/* Legend */}
      <div className="flex flex-wrap gap-4 text-xs text-gray-500">
        <span className="flex items-center gap-1">
          <span className="inline-block w-3 h-3 rounded-sm bg-green-600" />
          Stable (CV &lt; 0.1 · L̂ &lt; 1 · cos &gt; 0.9)
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-3 h-3 rounded-sm bg-yellow-500" />
          Moderate
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-3 h-3 rounded-sm bg-red-600" />
          Unstable
        </span>
      </div>

      <p className="text-xs text-gray-400">
        <span className="font-medium">CV:</span> variance across {result.n_repeats} repeated runs (lower = more reproducible).&nbsp;
        <span className="font-medium">Lipschitz L̂:</span> max explanation shift per unit input shift across {result.n_perturbations} perturbations.&nbsp;
        <span className="font-medium">Cosine:</span> directional agreement with the original explanation under perturbation.
      </p>
    </div>
  )
}
