import Plot from 'react-plotly.js'
import type { FeatureImportance } from '../services/api'

const MAX_FEATURES = 15

interface Props {
  features: FeatureImportance[]
  title: string
}

export default function FeatureChart({ features, title }: Props) {
  // Берём топ-N по абсолютной важности (бэкенд уже сортирует), разворачиваем для отображения важнейших вверху
  const displayed = features.slice(0, MAX_FEATURES).reverse()

  const colors = displayed.map((f) => (f.importance >= 0 ? '#22c55e' : '#ef4444'))

  return (
    <Plot
      data={[
        {
          type: 'bar' as const,
          orientation: 'h' as const,
          x: displayed.map((f) => f.importance),
          y: displayed.map((f) => f.feature),
          marker: { color: colors },
          hovertemplate: '<b>%{y}</b><br>Важность: %{x:.4f}<extra></extra>',
        },
      ]}
      layout={{
        title: { text: title, font: { size: 13 } },
        margin: { l: 10, r: 30, t: 40, b: 40 },
        height: 460,
        yaxis: { automargin: true, tickfont: { size: 11 } },
        xaxis: { title: 'Важность', zeroline: true, zerolinecolor: '#d1d5db' },
        plot_bgcolor: '#f9fafb',
        paper_bgcolor: '#ffffff',
      }}
      config={{ responsive: true, displayModeBar: false }}
      style={{ width: '100%' }}
    />
  )
}
