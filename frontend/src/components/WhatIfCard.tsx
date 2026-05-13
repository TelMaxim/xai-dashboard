import { useCallback, useEffect, useRef, useState } from 'react'
import type { TabularResult } from '../services/api'
import { extractError, predictProba } from '../services/api'

interface Props {
  result: TabularResult
}

const TOP_K = 10
const DEBOUNCE_MS = 400

const CLASS_NAMES = ['malignant', 'benign']

function classColor(cls: string) {
  return cls === 'benign' ? 'text-green-600' : 'text-red-600'
}

export default function WhatIfCard({ result }: Props) {
  const { shap_features, feature_details, probabilities, predicted_class } = result

  // Берём топ-K признаков по |SHAP| и задаём начальные значения слайдеров
  const topFeatures = shap_features.slice(0, TOP_K).map((f) => {
    const detail = feature_details.find((d) => d.feature === f.feature)!
    return { feature: f.feature, importance: f.importance, detail }
  })

  const initialValues = Object.fromEntries(topFeatures.map((f) => [f.feature, f.detail.value]))
  const [values, setValues] = useState<Record<string, number>>(initialValues)

  // Формируем полный набор признаков: начинаем с исходных значений, перекрываем значениями слайдеров
  const allFeatures = Object.fromEntries(feature_details.map((d) => [d.feature, d.value]))

  const [prediction, setPrediction] = useState<{ cls: string; probs: Record<string, number> } | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const fetchPrediction = useCallback(
    async (featureValues: Record<string, number>) => {
      setLoading(true)
      setError(null)
      try {
        const merged = { ...allFeatures, ...featureValues }
        const res = await predictProba(merged)
        setPrediction({ cls: res.predicted_class, probs: res.probabilities })
      } catch (err) {
        setError(extractError(err))
      } finally {
        setLoading(false)
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  )

  // Дебаунсируем изменения слайдеров
  useEffect(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current)
    debounceRef.current = setTimeout(() => fetchPrediction(values), DEBOUNCE_MS)
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current)
    }
  }, [values, fetchPrediction])

  const handleSlider = (feature: string, raw: string) => {
    setValues((prev) => ({ ...prev, [feature]: parseFloat(raw) }))
  }

  const handleReset = () => setValues(initialValues)

  const displayProbs = prediction?.probs ?? probabilities
  const displayCls = prediction?.cls ?? predicted_class

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-gray-800">Анализ «Что если»</h2>
        <button
          onClick={handleReset}
          className="text-xs px-3 py-1.5 rounded-lg border border-gray-200 text-gray-600 hover:bg-gray-50 transition-colors"
        >
          Сбросить
        </button>
      </div>

      <p className="text-xs text-gray-400">
        Измените топ-{TOP_K} признаков SHAP. Предсказание обновляется автоматически.
        Диапазон слайдера — 5-й и 95-й перцентили обучающего распределения.
      </p>

      {/* Живое предсказание */}
      <div className={`rounded-lg px-4 py-3 text-sm border flex items-center justify-between gap-3 ${
        loading ? 'bg-gray-50 border-gray-200 text-gray-500' : 'bg-gray-50 border-gray-200'
      }`}>
        <div>
          <span className="text-gray-500 mr-2">Предсказание:</span>
          <span className={`font-semibold ${classColor(displayCls)}`}>{displayCls}</span>
        </div>
        <div className="flex gap-4">
          {CLASS_NAMES.map((cls) => (
            <div key={cls} className="text-center">
              <p className="text-xs text-gray-400">{cls}</p>
              <p className={`text-sm font-medium ${classColor(cls)}`}>
                {((displayProbs[cls] ?? 0) * 100).toFixed(1)}%
              </p>
            </div>
          ))}
        </div>
        {loading && (
          <div className="w-4 h-4 border-2 border-blue-400 border-t-transparent rounded-full animate-spin" />
        )}
      </div>

      {error && (
        <p className="text-xs text-red-500">{error}</p>
      )}

      {/* Слайдеры */}
      <div className="space-y-4">
        {topFeatures.map(({ feature, detail }) => {
          const val = values[feature]
          const pct = detail.p95 > detail.p5
            ? ((val - detail.p5) / (detail.p95 - detail.p5)) * 100
            : 50
          return (
            <div key={feature}>
              <div className="flex justify-between mb-1">
                <label className="text-xs font-medium text-gray-700 truncate max-w-[60%]">{feature}</label>
                <span className="text-xs text-gray-500 tabular-nums">{val.toFixed(4)}</span>
              </div>
              <input
                type="range"
                min={detail.p5}
                max={detail.p95}
                step={(detail.p95 - detail.p5) / 200}
                value={val}
                onChange={(e) => handleSlider(feature, e.target.value)}
                className="w-full h-1.5 rounded-lg appearance-none bg-gray-200 accent-blue-500 cursor-pointer"
              />
              <div className="flex justify-between text-[10px] text-gray-400 mt-0.5">
                <span>p5: {detail.p5.toFixed(3)}</span>
                <span className="text-blue-500">{pct.toFixed(0)}%</span>
                <span>p95: {detail.p95.toFixed(3)}</span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
