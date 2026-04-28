import Plot from 'react-plotly.js'
import type { GlobalSHAPResult } from '../services/api'

interface Props {
  result: GlobalSHAPResult
}

export default function GlobalSHAPCard({ result }: Props) {
  const { feature_names, shap_matrix, feature_matrix, expected_value, n_samples, predicted_class } = result
  const n = feature_names.length

  // Среднее абсолютное значение SHAP для каждого признака → ранжировать признаки сверху вниз
  const meanAbs = feature_names.map((_, fi) =>
    shap_matrix.reduce((sum, row) => sum + Math.abs(row[fi]), 0) / shap_matrix.length,
  )
  const order = meanAbs
    .map((v, i) => ({ v, i }))
    .sort((a, b) => a.v - b.v)   // по возрастанию, чтобы самый важный признак был вверху графика
    .map((x) => x.i)

  // LCG PRNG для детерминированного jitter по каждому признаку
  const rng = (seed: number) => {
    let s = seed
    return () => {
      s = (s * 1664525 + 1013904223) & 0xffffffff
      return ((s >>> 0) / 0xffffffff) - 0.5
    }
  }

  // Нормализовать исходные значения для каждого признака к диапазону [0, 1] для цветового отображения
  const featureMin = feature_names.map((_, fi) => Math.min(...feature_matrix.map((r) => r[fi])))
  const featureMax = feature_names.map((_, fi) => Math.max(...feature_matrix.map((r) => r[fi])))

  // Сформировать один scatter-трейс, объединяя все выборки × признаки.
  // Подход с несколькими трейсами приводил к тому, что Plotly отображал видимо только последние несколько трейсов;
  // один трейc со всеми точками позволяет избежать этой проблемы рендеринга.
  const allX: number[] = []
  const allY: number[] = []
  const allColors: number[] = []
  const allCustom: number[] = []
  const allText: string[] = []

  order.forEach((fi, pos) => {
    const rand = rng(fi)
    const featureRange = featureMax[fi] - featureMin[fi] || 1
    shap_matrix.forEach((row, si) => {
      const shapVal = row[fi]
      if (!Number.isFinite(shapVal)) return
      allX.push(shapVal)
      allY.push(pos + rand() * 0.4)
      allColors.push((feature_matrix[si][fi] - featureMin[fi]) / featureRange)
      allCustom.push(feature_matrix[si][fi])
      allText.push(feature_names[fi])
    })
  })

  const traces = [
    {
      type: 'scatter' as const,
      mode: 'markers' as const,
      x: allX,
      y: allY,
      text: allText,
      marker: {
        size: 5,
        opacity: 0.7,
        color: allColors,
        colorscale: [
          [0, '#3b82f6'],
          [0.5, '#e5e7eb'],
          [1, '#ef4444'],
        ] as [number, string][],
        showscale: true,
        colorbar: { title: 'Значение признака', thickness: 12, len: 0.6, x: 1.02 },
      },
      hovertemplate: '<b>%{text}</b><br>SHAP: %{x:.4f}<br>Value: %{customdata:.4f}<extra></extra>',
      customdata: allCustom,
      showlegend: false,
    },
  ]

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-gray-800">Global SHAP Beeswarm</h2>
        <div className="flex gap-3 text-sm text-gray-500">
          <span>{n_samples} образцов</span>
          <span>·</span>
          <span>Класс: <span className="font-medium text-gray-700">{predicted_class}</span></span>
          <span>·</span>
          <span>E[f(x)] = <span className="font-medium text-gray-700">{expected_value.toFixed(4)}</span></span>
        </div>
      </div>

      <p className="text-xs text-gray-400">
        Каждая точка — один образец. Ось X = значение SHAP (влияние на предсказание).
        Цвет кодирует значение признака (синий = низкое, красный = высокое).
        Признаки ранжированы по среднему |SHAP|.
      </p>

      <Plot
        data={traces}
        layout={{
          margin: { l: 200, r: 80, t: 10, b: 50 },
          height: Math.max(350, n * 22 + 80),
          xaxis: {
            title: 'Значение SHAP (влияние на выход модели)',
            zeroline: true,
            zerolinecolor: '#6b7280',
            zerolinewidth: 1.5,
            gridcolor: '#f3f4f6',
          },
          yaxis: {
            tickvals: order.map((_, pos) => pos),        // числовые позиции 0…n-1
            ticktext: order.map((fi) => feature_names[fi]), // очищенное имя признака для каждой позиции
            tickfont: { size: 11 },
            gridcolor: '#f3f4f6',
            range: [-0.5, order.length - 0.5],
          },
          plot_bgcolor: '#f9fafb',
          paper_bgcolor: '#ffffff',
          hovermode: 'closest',
          showlegend: false,
        }}
        config={{ responsive: true, displayModeBar: false }}
        style={{ width: '100%' }}
      />
    </div>
  )
}
