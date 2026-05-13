import Plot from 'react-plotly.js'
import type { FaithfulnessCurve, FaithfulnessResult } from '../services/api'
import { useState } from 'react'

interface Props {
  result: FaithfulnessResult
}

type XAIMethod = 'shap' | 'lime'
type CurveType = 'insertion' | 'deletion'

const BASELINE_COLORS: Record<string, string> = {
  zero: '#3b82f6',
  mean: '#f59e0b',
  gaussian: '#10b981',
  median: '#8b5cf6',
}

const BASELINE_LABELS: Record<string, string> = {
  zero: 'Нулевой',
  mean: 'Среднее',
  gaussian: 'Гауссовый',
  median: 'Медиана',
}

function AucTable({ curves, curveType }: { curves: FaithfulnessCurve[]; curveType: CurveType }) {
  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="border-b border-gray-200">
          <th className="text-left py-2 pr-4 text-xs font-semibold text-gray-500 uppercase tracking-wider">
            Стратегия
          </th>
          <th className="text-right py-2 text-xs font-semibold text-gray-500 uppercase tracking-wider">
            Insertion AUC
          </th>
          <th className="text-right py-2 pl-4 text-xs font-semibold text-gray-500 uppercase tracking-wider">
            Deletion AUC
          </th>
        </tr>
      </thead>
      <tbody>
        {curves.map((c) => (
          <tr key={c.baseline} className="border-b border-gray-100 last:border-0">
            <td className="py-2 pr-4 flex items-center gap-2">
              <span
                className="inline-block w-3 h-3 rounded-full flex-shrink-0"
                style={{ backgroundColor: BASELINE_COLORS[c.baseline] }}
              />
              {BASELINE_LABELS[c.baseline]}
            </td>
            <td
              className={`py-2 text-right font-mono font-medium ${
                curveType === 'insertion' ? 'text-blue-700' : 'text-gray-400'
              }`}
            >
              {c.insertion_auc.toFixed(4)}
            </td>
            <td
              className={`py-2 pl-4 text-right font-mono font-medium ${
                curveType === 'deletion' ? 'text-orange-600' : 'text-gray-400'
              }`}
            >
              {c.deletion_auc.toFixed(4)}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export default function FaithfulnessCard({ result }: Props) {
  const [xaiMethod, setXaiMethod] = useState<XAIMethod>('shap')
  const [curveType, setCurveType] = useState<CurveType>('insertion')

  const curves = xaiMethod === 'shap' ? result.shap_baselines : result.lime_baselines

  const traces = curves.map((c) => ({
    type: 'scatter' as const,
    mode: 'lines' as const,
    name: BASELINE_LABELS[c.baseline],
    x: c.steps,
    y: curveType === 'insertion' ? c.insertion_curve : c.deletion_curve,
    line: {
      color: BASELINE_COLORS[c.baseline],
      width: 2,
      dash: curveType === 'deletion' ? ('dash' as const) : ('solid' as const),
    },
    hovertemplate: `<b>${BASELINE_LABELS[c.baseline]}</b><br>Признаки: %{x:.0%}<br>P(${result.predicted_class}): %{y:.3f}<extra></extra>`,
  }))

  const yAxisTitle = curveType === 'insertion' ? 'P(предсказанный класс) — insertion' : 'P(предсказанный класс) — deletion'

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-semibold text-gray-800">Кривые достоверности (Faithfulness)</h2>
        <div className="flex gap-2">
          {/* Переключатель метода XAI */}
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
          {/* Переключатель типа кривой */}
          <div className="flex rounded-lg border border-gray-200 overflow-hidden">
            {(['insertion', 'deletion'] as CurveType[]).map((ct) => (
              <button
                key={ct}
                onClick={() => setCurveType(ct)}
                className={`px-3 py-1.5 text-sm font-medium transition-colors capitalize ${
                  curveType === ct ? 'bg-indigo-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'
                }`}
              >
                {ct}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* График */}
      <Plot
        data={traces}
        layout={{
          margin: { l: 55, r: 20, t: 20, b: 50 },
          height: 320,
          xaxis: {
            title: 'Доля раскрытых признаков',
            tickformat: '.0%',
            range: [0, 1],
            gridcolor: '#f3f4f6',
          },
          yaxis: {
            title: yAxisTitle,
            range: [0, 1],
            gridcolor: '#f3f4f6',
          },
          legend: { orientation: 'h', y: -0.2 },
          plot_bgcolor: '#f9fafb',
          paper_bgcolor: '#ffffff',
          hovermode: 'x unified',
        }}
        config={{ responsive: true, displayModeBar: false }}
        style={{ width: '100%' }}
      />

      {/* Таблица AUC */}
      <div>
        <p className="text-xs font-medium text-gray-500 uppercase tracking-wider mb-3">
          Сводка AUC — {xaiMethod.toUpperCase()}
        </p>
        <AucTable curves={curves} curveType={curveType} />
      </div>

      <p className="text-xs text-gray-400">
        <span className="font-medium">Insertion:</span> более высокий AUC → признаки достаточны для предсказания.&nbsp;
        <span className="font-medium">Deletion:</span> более низкий AUC → признаки необходимы для предсказания.
        Базовые стратегии заменяют замаскированные признаки нулём, средним/медианой обучающей выборки или гауссовским шумом.
      </p>
    </div>
  )
}
