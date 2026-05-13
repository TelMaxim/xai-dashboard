import Plot from 'react-plotly.js'
import { useState } from 'react'
import type { MethodStability, StabilityResult } from '../services/api'

interface Props {
  result: StabilityResult
}

type XAIMethod = 'shap' | 'lime'

// ── Вспомогательные функции порогов ──────────────────────────────────────────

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
  if (v < 0.1) return 'Стабильно'
  if (v < 0.3) return 'Умеренно'
  return 'Нестабильно'
}

function lipLabel(v: number) {
  if (v < 1.0) return 'Стабильно'
  if (v < 3.0) return 'Умеренно'
  return 'Нестабильно'
}

function cosLabel(v: number) {
  if (v > 0.9) return 'Стабильно'
  if (v > 0.7) return 'Умеренно'
  return 'Нестабильно'
}

// ── Подкомпоненты ─────────────────────────────────────────────────────────────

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
  // Сортируем по убыванию CV, берём топ MAX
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
          title: 'Коэффициент вариации',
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

// ── Основной компонент ────────────────────────────────────────────────────────

export default function StabilityCard({ result }: Props) {
  const [xaiMethod, setXaiMethod] = useState<XAIMethod>('shap')
  const metrics = xaiMethod === 'shap' ? result.shap : result.lime

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-gray-800">Анализ устойчивости (Stability)</h2>
          <p className="text-xs text-gray-400 mt-0.5">
            {result.n_repeats} повторений · {result.n_perturbations} возмущений ·
            σ = 10% от std признака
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

      {/* Сводные метрики */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <MetricBox
          label="Среднее CV"
          value={metrics.cv_mean.toFixed(4)}
          valueClass={cvColor(metrics.cv_mean)}
          badge={cvLabel(metrics.cv_mean)}
        />
        <MetricBox
          label="Оценка Липшица"
          value={metrics.lipschitz_estimate.toFixed(4)}
          valueClass={lipColor(metrics.lipschitz_estimate)}
          badge={lipLabel(metrics.lipschitz_estimate)}
        />
        <MetricBox
          label="Среднее косинусное сходство"
          value={metrics.mean_cosine_similarity.toFixed(4)}
          valueClass={cosColor(metrics.mean_cosine_similarity)}
          badge={cosLabel(metrics.mean_cosine_similarity)}
        />
      </div>

      {/* График CV по признакам */}
      <div>
        <p className="text-xs font-medium text-gray-500 uppercase tracking-wider mb-2">
          CV по признакам — топ 15 наиболее нестабильных ({xaiMethod.toUpperCase()})
        </p>
        <CvChart metrics={metrics} featureNames={result.feature_names} />
      </div>

      {/* Легенда */}
      <div className="flex flex-wrap gap-4 text-xs text-gray-500">
        <span className="flex items-center gap-1">
          <span className="inline-block w-3 h-3 rounded-sm bg-green-600" />
          Стабильно (CV &lt; 0.1 · L̂ &lt; 1 · cos &gt; 0.9)
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-3 h-3 rounded-sm bg-yellow-500" />
          Умеренно
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-3 h-3 rounded-sm bg-red-600" />
          Нестабильно
        </span>
      </div>

      <p className="text-xs text-gray-400">
        <span className="font-medium">CV:</span> дисперсия по {result.n_repeats} повторным запускам (ниже = лучше).&nbsp;
        <span className="font-medium">Оценка Липшица L̂:</span> максимальный сдвиг объяснения на единицу сдвига входа по {result.n_perturbations} возмущениям.&nbsp;
        <span className="font-medium">Косинус:</span> направленное совпадение с исходным объяснением при возмущениях.
      </p>
    </div>
  )
}
