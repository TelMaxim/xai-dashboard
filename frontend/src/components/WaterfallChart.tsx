import Plot from 'react-plotly.js'
import type { TabularResult } from '../services/api'

interface Props {
  result: TabularResult
  topK?: number
}

export default function WaterfallChart({ result, topK = 10 }: Props) {
  const { shap_features, expected_value, probabilities, predicted_class } = result

  // Берём топ-K по абсолютной важности (бэкенд уже сортирует), разворачиваем для отображения top-at-top
  const top = shap_features.slice(0, topK).reverse()

  const predProb = probabilities[predicted_class] ?? 0

  // Столбцы waterfall: начало от expected_value, добавляем каждый вклад SHAP
  const measures: string[] = top.map(() => 'relative')
  measures.push('total')

  const xValues = top.map((f) => f.importance)
  xValues.push(predProb)

  const textValues = top.map((f) => (f.importance >= 0 ? `+${f.importance.toFixed(4)}` : f.importance.toFixed(4)))
  textValues.push(`${predProb.toFixed(4)}`)

  const yLabels = top.map((f) => f.feature)
  yLabels.push(`P(${predicted_class})`)

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-gray-800">SHAP Waterfall</h2>
        <span className="text-sm text-gray-500">
          База E[f(x)] = <span className="font-medium text-gray-700">{expected_value.toFixed(4)}</span>
          {' → '}P({predicted_class}) = <span className="font-medium text-gray-700">{predProb.toFixed(4)}</span>
        </span>
      </div>

      <p className="text-xs text-gray-400">
        Топ-{topK} признаков SHAP по абсолютному значению. Каждый столбец — вклад относительно базового ожидаемого значения.
        Синий = увеличивает вероятность предсказания; красный = уменьшает.
      </p>

      <Plot
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        data={[
          {
            type: 'waterfall',
            orientation: 'h',
            measure: measures,
            base: expected_value,
            x: xValues,
            y: yLabels,
            text: textValues,
            textposition: 'outside',
            connector: { line: { color: '#d1d5db', width: 1 } },
            increasing: { marker: { color: '#3b82f6' } },
            decreasing: { marker: { color: '#ef4444' } },
            totals: { marker: { color: '#6b7280' } },
            hovertemplate: '<b>%{y}</b><br>delta = %{x:.4f}<extra></extra>',
          } as any,
        ]}
        layout={{
          margin: { l: 200, r: 80, t: 10, b: 40 },
          height: Math.max(300, top.length * 32 + 80),
          xaxis: {
            title: 'Вклад в вероятность',
            range: [0, 1.05],
            gridcolor: '#f3f4f6',
          },
          yaxis: {
            tickfont: { size: 11 },
            autorange: true,
          },
          plot_bgcolor: '#f9fafb',
          paper_bgcolor: '#ffffff',
          showlegend: false,
        }}
        config={{ responsive: true, displayModeBar: false }}
        style={{ width: '100%' }}
      />
    </div>
  )
}
