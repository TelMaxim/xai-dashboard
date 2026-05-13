import { useEffect, useRef, useState } from 'react'
import {
  extractError,
  pollTask,
  submitFaithfulness,
  submitGlobalSHAP,
  submitSanityChecks,
  submitStability,
  submitTabular,
} from '../services/api'
import type {
  FaithfulnessResult,
  GlobalSHAPResult,
  SanityResult,
  StabilityResult,
  TabularResult,
  TaskState,
} from '../services/api'
import FeatureChart from './FeatureChart'
import FaithfulnessCard from './FaithfulnessCard'
import GlobalSHAPCard from './GlobalSHAPCard'
import SanityCard from './SanityCard'
import StabilityCard from './StabilityCard'
import WaterfallChart from './WaterfallChart'
import WhatIfCard from './WhatIfCard'

type Method = 'shap' | 'lime'
type LoadMode = 'csv' | 'default' | null

function Spinner({ color = 'text-white' }: { color?: string }) {
  return (
    <svg
      className={`animate-spin h-4 w-4 ${color} inline mr-2`}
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
  PENDING: 'В очереди…',
  STARTED: 'Запуск…',
  PROGRESS: '',
  SUCCESS: 'Готово',
  FAILURE: 'Ошибка',
}

function usePollTask<T>(
  taskId: string | null,
  onSuccess: (result: T) => void,
  onFailure: (msg: string) => void,
  onProgress?: (stage: string | null) => void,
) {
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null)

  useEffect(() => {
    if (!taskId) return

    pollRef.current = setInterval(async () => {
      try {
        const status = await pollTask(taskId)
        if (status.status === 'PROGRESS') {
          onProgress?.(status.stage ?? null)
        } else if (status.status === 'SUCCESS') {
          clearInterval(pollRef.current!)
          onSuccess(status.result as T)
        } else if (status.status === 'FAILURE') {
          clearInterval(pollRef.current!)
          onFailure(status.error ?? 'Задача завершилась с ошибкой')
        }
      } catch (err) {
        clearInterval(pollRef.current!)
        onFailure(extractError(err))
      }
    }, 1500)

    return () => { if (pollRef.current) clearInterval(pollRef.current) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [taskId])
}

export default function TabularTab() {
  const [file, setFile] = useState<File | null>(null)

  // ── Основной анализ ──────────────────────────────────────────────────────────
  const [result, setResult] = useState<TabularResult | null>(null)
  const [loadMode, setLoadMode] = useState<LoadMode>(null)
  const [taskState, setTaskState] = useState<TaskState | null>(null)
  const [stage, setStage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [method, setMethod] = useState<Method>('shap')
  const [taskId, setTaskId] = useState<string | null>(null)

  usePollTask<TabularResult>(
    taskId,
    (r) => { setResult(r); setTaskId(null); setStage(null); setTaskState(null); setLoadMode(null) },
    (msg) => { setError(msg); setTaskId(null); setStage(null); setTaskState(null); setLoadMode(null) },
    (s) => setStage(s),
  )

  // ── Глобальный SHAP ──────────────────────────────────────────────────────────
  const [globalSHAPResult, setGlobalSHAPResult] = useState<GlobalSHAPResult | null>(null)
  const [globalSHAPLoading, setGlobalSHAPLoading] = useState(false)
  const [globalSHAPStage, setGlobalSHAPStage] = useState<string | null>(null)
  const [globalSHAPError, setGlobalSHAPError] = useState<string | null>(null)
  const [globalSHAPTaskId, setGlobalSHAPTaskId] = useState<string | null>(null)

  usePollTask<GlobalSHAPResult>(
    globalSHAPTaskId,
    (r) => { setGlobalSHAPResult(r); setGlobalSHAPTaskId(null); setGlobalSHAPStage(null); setGlobalSHAPLoading(false) },
    (msg) => { setGlobalSHAPError(msg); setGlobalSHAPTaskId(null); setGlobalSHAPStage(null); setGlobalSHAPLoading(false) },
    (s) => setGlobalSHAPStage(s),
  )

  // ── Проверка адекватности ────────────────────────────────────────────────────
  const [sanityResult, setSanityResult] = useState<SanityResult | null>(null)
  const [sanityLoading, setSanityLoading] = useState(false)
  const [sanityStage, setSanityStage] = useState<string | null>(null)
  const [sanityError, setSanityError] = useState<string | null>(null)
  const [sanityTaskId, setSanityTaskId] = useState<string | null>(null)

  usePollTask<SanityResult>(
    sanityTaskId,
    (r) => { setSanityResult(r); setSanityTaskId(null); setSanityStage(null); setSanityLoading(false) },
    (msg) => { setSanityError(msg); setSanityTaskId(null); setSanityStage(null); setSanityLoading(false) },
    (s) => setSanityStage(s),
  )

  // ── Анализ устойчивости ──────────────────────────────────────────────────────
  const [stabResult, setStabResult] = useState<StabilityResult | null>(null)
  const [stabLoading, setStabLoading] = useState(false)
  const [stabStage, setStabStage] = useState<string | null>(null)
  const [stabError, setStabError] = useState<string | null>(null)
  const [stabTaskId, setStabTaskId] = useState<string | null>(null)

  usePollTask<StabilityResult>(
    stabTaskId,
    (r) => { setStabResult(r); setStabTaskId(null); setStabStage(null); setStabLoading(false) },
    (msg) => { setStabError(msg); setStabTaskId(null); setStabStage(null); setStabLoading(false) },
    (s) => setStabStage(s),
  )

  // ── Анализ достоверности (faithfulness) ──────────────────────────────────────────
  const [faithResult, setFaithResult] = useState<FaithfulnessResult | null>(null)
  const [faithLoading, setFaithLoading] = useState(false)
  const [faithStage, setFaithStage] = useState<string | null>(null)
  const [faithError, setFaithError] = useState<string | null>(null)
  const [faithTaskId, setFaithTaskId] = useState<string | null>(null)

  usePollTask<FaithfulnessResult>(
    faithTaskId,
    (r) => { setFaithResult(r); setFaithTaskId(null); setFaithStage(null); setFaithLoading(false) },
    (msg) => { setFaithError(msg); setFaithTaskId(null); setFaithStage(null); setFaithLoading(false) },
    (s) => setFaithStage(s),
  )

  const loading = loadMode !== null

  // ── Обработчики запуска ──────────────────────────────────────────────────────

  async function run(withFile: boolean) {
    setLoadMode(withFile ? 'csv' : 'default')
    setError(null)
    setResult(null)
    setStage(null)
    setTaskState('PENDING')
    try {
      const submit = await submitTabular(withFile && file ? file : undefined)
      setTaskId(submit.task_id)
    } catch (err) {
      setError(extractError(err))
      setLoadMode(null)
      setTaskState(null)
    }
  }

  async function runGlobalSHAP() {
    setGlobalSHAPLoading(true)
    setGlobalSHAPError(null)
    setGlobalSHAPResult(null)
    setGlobalSHAPStage('В очереди…')
    try {
      const predClass = result?.prediction ?? 0
      const submit = await submitGlobalSHAP(predClass)
      setGlobalSHAPTaskId(submit.task_id)
    } catch (err) {
      setGlobalSHAPError(extractError(err))
      setGlobalSHAPLoading(false)
      setGlobalSHAPStage(null)
    }
  }

  async function runSanity() {
    setSanityLoading(true)
    setSanityError(null)
    setSanityResult(null)
    setSanityStage('В очереди…')
    try {
      const submit = await submitSanityChecks(file ?? undefined)
      setSanityTaskId(submit.task_id)
    } catch (err) {
      setSanityError(extractError(err))
      setSanityLoading(false)
      setSanityStage(null)
    }
  }

  async function runStability() {
    setStabLoading(true)
    setStabError(null)
    setStabResult(null)
    setStabStage('В очереди…')
    try {
      const submit = await submitStability(file ?? undefined)
      setStabTaskId(submit.task_id)
    } catch (err) {
      setStabError(extractError(err))
      setStabLoading(false)
      setStabStage(null)
    }
  }

  async function runFaithfulness() {
    setFaithLoading(true)
    setFaithError(null)
    setFaithResult(null)
    setFaithStage('В очереди…')
    try {
      const submit = await submitFaithfulness(file ?? undefined)
      setFaithTaskId(submit.task_id)
    } catch (err) {
      setFaithError(extractError(err))
      setFaithLoading(false)
      setFaithStage(null)
    }
  }

  const stageLabel =
    taskState === 'PROGRESS' && stage
      ? stage
      : taskState
        ? STAGE_LABELS[taskState]
        : 'Анализ…'

  const features = result ? (method === 'shap' ? result.shap_features : result.lime_features) : []

  const verdictStyle =
    result?.verdict.startsWith('High')
      ? 'bg-green-50 text-green-800 border-green-200'
      : result?.verdict.startsWith('Moderate')
        ? 'bg-yellow-50 text-yellow-800 border-yellow-200'
        : 'bg-red-50 text-red-800 border-red-200'

  return (
    <div className="space-y-5">
      {/* ── Загрузка файла ──────────────────────────────────────────── */}
      <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
        <h2 className="text-base font-semibold text-gray-800 mb-4">Входные данные</h2>
        <div className="flex flex-wrap gap-3 items-center">
          <input
            type="file"
            accept=".csv"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="text-sm text-gray-600 file:mr-3 file:py-2 file:px-4 file:rounded-lg file:border-0
                       file:text-sm file:bg-blue-50 file:text-blue-700 hover:file:bg-blue-100 cursor-pointer"
          />
          <button
            disabled={!file || loading}
            onClick={() => run(true)}
            className="px-4 py-2 bg-blue-600 text-white text-sm font-medium rounded-lg
                       disabled:opacity-40 hover:bg-blue-700 transition-colors"
          >
            {loadMode === 'csv' ? <><Spinner />{stageLabel}</> : 'Анализировать CSV'}
          </button>
          <button
            disabled={loading}
            onClick={() => run(false)}
            className="px-4 py-2 bg-gray-100 text-gray-700 text-sm font-medium rounded-lg
                       disabled:opacity-40 hover:bg-gray-200 transition-colors"
          >
            {loadMode === 'default' ? <><Spinner color="text-gray-500" />{stageLabel}</> : 'Использовать пример'}
          </button>
        </div>
        <p className="text-xs text-gray-400 mt-3">
          CSV должен содержать все 30 столбцов признаков датасета breast&nbsp;cancer. Оставьте
          пустым, чтобы запустить встроенный пример из датасета.
        </p>
      </div>

      {/* ── Ошибка ──────────────────────────────────────────────────── */}
      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700">
          <span className="font-semibold">Ошибка: </span>
          {error}
        </div>
      )}

      {/* ── Индикатор загрузки ───────────────────────────────────────── */}
      {loading && (
        <div className="bg-white rounded-xl border border-gray-200 p-8 shadow-sm">
          <div className="flex flex-col items-center gap-4 text-gray-500">
            <svg
              className="animate-spin h-8 w-8 text-blue-500"
              xmlns="http://www.w3.org/2000/svg"
              fill="none"
              viewBox="0 0 24 24"
            >
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
            <div className="text-center">
              <p className="text-sm font-medium text-gray-700">{stageLabel}</p>
              <p className="text-xs text-gray-400 mt-1">Анализ SHAP + LIME занимает 20–60 с</p>
            </div>
          </div>
        </div>
      )}

      {/* ── Результаты ──────────────────────────────────────────────── */}
      {result && (
        <>
          {/* Карточка предсказания */}
          <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
            <h2 className="text-base font-semibold text-gray-800 mb-4">Предсказание</h2>
            <div className="flex flex-wrap gap-8">
              <div>
                <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Класс</p>
                <p
                  className={`text-3xl font-bold mt-1 capitalize ${
                    result.predicted_class === 'benign' ? 'text-green-600' : 'text-red-600'
                  }`}
                >
                  {result.predicted_class}
                </p>
              </div>
              {Object.entries(result.probabilities).map(([cls, prob]) => (
                <div key={cls}>
                  <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">{cls}</p>
                  <p className="text-3xl font-bold mt-1 text-gray-800">{(prob * 100).toFixed(1)}%</p>
                </div>
              ))}
            </div>
          </div>

          {/* График важности признаков */}
          <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-base font-semibold text-gray-800">Важность признаков</h2>
              <div className="flex rounded-lg border border-gray-200 overflow-hidden">
                {(['shap', 'lime'] as Method[]).map((m) => (
                  <button
                    key={m}
                    onClick={() => setMethod(m)}
                    className={`px-4 py-1.5 text-sm font-medium transition-colors ${
                      method === m ? 'bg-blue-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'
                    }`}
                  >
                    {m.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>
            <FeatureChart
              features={features}
              title={method === 'shap' ? 'Значения SHAP — топ 15' : 'Веса LIME — топ 15'}
            />
          </div>

          {/* SHAP Waterfall */}
          <WaterfallChart result={result} />

          {/* Анализ «Что если» */}
          <WhatIfCard result={result} />

          {/* Метрики согласованности */}
          <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
            <h2 className="text-base font-semibold text-gray-800 mb-4">Согласованность SHAP и LIME</h2>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 mb-4">
              <div className="bg-gray-50 rounded-lg p-4">
                <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Спирман ρ</p>
                <p className="text-2xl font-bold text-gray-800 mt-1">
                  {result.agreement.spearman_correlation.toFixed(3)}
                </p>
              </div>
              <div className="bg-gray-50 rounded-lg p-4">
                <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">
                  Top-{result.agreement.k} перекрытие
                </p>
                <p className="text-2xl font-bold text-gray-800 mt-1">
                  {(result.agreement.top_k_overlap * 100).toFixed(0)}%
                </p>
              </div>
              <div className="bg-gray-50 rounded-lg p-4 col-span-2 sm:col-span-1">
                <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">k</p>
                <p className="text-2xl font-bold text-gray-800 mt-1">{result.agreement.k}</p>
              </div>
            </div>
            <div className={`border rounded-lg px-4 py-3 text-sm font-semibold ${verdictStyle}`}>
              {result.verdict}
            </div>
          </div>
        </>
      )}

      {/* ── Global SHAP ─────────────────────────────────────────────── */}
      <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h2 className="text-base font-semibold text-gray-800">Global SHAP Beeswarm</h2>
            <p className="text-xs text-gray-400 mt-0.5">
              GradientExplainer по 100 фоновым образцам — влияние признаков на уровне всей выборки
            </p>
          </div>
          <button
            disabled={globalSHAPLoading}
            onClick={runGlobalSHAP}
            className="px-4 py-2 bg-teal-600 text-white text-sm font-medium rounded-lg
                       disabled:opacity-40 hover:bg-teal-700 transition-colors whitespace-nowrap"
          >
            {globalSHAPLoading ? (
              <span className="flex items-center gap-2">
                <svg className="animate-spin h-4 w-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                </svg>
                {globalSHAPStage ?? 'Выполняется…'}
              </span>
            ) : (
              'Запустить Global SHAP'
            )}
          </button>
        </div>
        {globalSHAPError && (
          <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700 mt-3">
            <span className="font-semibold">Ошибка: </span>{globalSHAPError}
          </div>
        )}
      </div>

      {globalSHAPResult && <GlobalSHAPCard result={globalSHAPResult} />}

      {/* ── Проверка адекватности ────────────────────────────────────── */}
      <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h2 className="text-base font-semibold text-gray-800">Проверка адекватности (Sanity Checks)</h2>
            <p className="text-xs text-gray-400 mt-0.5">
              Рандомизация параметров · рандомизация данных (Adebayo et al. 2018)
            </p>
          </div>
          <button
            disabled={sanityLoading}
            onClick={runSanity}
            className="px-4 py-2 bg-rose-600 text-white text-sm font-medium rounded-lg
                       disabled:opacity-40 hover:bg-rose-700 transition-colors whitespace-nowrap"
          >
            {sanityLoading ? (
              <span className="flex items-center gap-2">
                <svg className="animate-spin h-4 w-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                </svg>
                {sanityStage ?? 'Выполняется…'}
              </span>
            ) : (
              'Запустить проверку'
            )}
          </button>
        </div>
        {sanityError && (
          <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700 mt-3">
            <span className="font-semibold">Ошибка: </span>{sanityError}
          </div>
        )}
      </div>

      {sanityResult && <SanityCard result={sanityResult} />}

      {/* ── Анализ устойчивости ─────────────────────────────────────── */}
      <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h2 className="text-base font-semibold text-gray-800">Анализ устойчивости (Stability)</h2>
            <p className="text-xs text-gray-400 mt-0.5">
              CV · оценка Липшица · косинусное сходство (Alvarez-Melis &amp; Jaakkola 2018)
            </p>
          </div>
          <button
            disabled={stabLoading}
            onClick={runStability}
            className="px-4 py-2 bg-purple-600 text-white text-sm font-medium rounded-lg
                       disabled:opacity-40 hover:bg-purple-700 transition-colors whitespace-nowrap"
          >
            {stabLoading ? (
              <span className="flex items-center gap-2">
                <svg className="animate-spin h-4 w-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                </svg>
                {stabStage ?? 'Выполняется…'}
              </span>
            ) : (
              'Анализировать устойчивость'
            )}
          </button>
        </div>
        {stabError && (
          <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700 mt-3">
            <span className="font-semibold">Ошибка: </span>{stabError}
          </div>
        )}
      </div>

      {stabResult && <StabilityCard result={stabResult} />}

      {/* ── Анализ достоверности (faithfulness) ──────────────────────────── */}
      <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h2 className="text-base font-semibold text-gray-800">Анализ достоверности (Faithfulness)</h2>
            <p className="text-xs text-gray-400 mt-0.5">
              Кривые insertion/deletion по 4 базовым стратегиям (Petsiuk et al. 2018)
            </p>
          </div>
          <button
            disabled={faithLoading}
            onClick={runFaithfulness}
            className="px-4 py-2 bg-indigo-600 text-white text-sm font-medium rounded-lg
                       disabled:opacity-40 hover:bg-indigo-700 transition-colors whitespace-nowrap"
          >
            {faithLoading ? (
              <span className="flex items-center gap-2">
                <svg className="animate-spin h-4 w-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                </svg>
                {faithStage ?? 'Выполняется…'}
              </span>
            ) : (
              'Запустить анализ'
            )}
          </button>
        </div>
        {faithError && (
          <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700 mt-3">
            <span className="font-semibold">Ошибка: </span>{faithError}
          </div>
        )}
      </div>

      {faithResult && <FaithfulnessCard result={faithResult} />}
    </div>
  )
}
