import Plot from 'react-plotly.js'
import { useState } from 'react'
import type { CascadeStep, MethodSanity, SanityResult } from '../services/api'

interface Props {
  result: SanityResult
}

type XAIMethod = 'shap' | 'lime'

// ── Helpers ───────────────────────────────────────────────────────────────────

function simColor(v: number) {
  // For data randomization: LOW similarity is the EXPECTED / good result
  if (v < 0.4) return 'text-green-700'
  if (v < 0.7) return 'text-yellow-600'
  return 'text-red-600'
}

function simLabel(v: number) {
  if (v < 0.4) return 'Expected (low)'
  if (v < 0.7) return 'Marginal'
  return 'Unexpected (high)'
}

// ── Cascade chart ─────────────────────────────────────────────────────────────

function CascadeChart({ cascade }: { cascade: CascadeStep[] }) {
  const labels = cascade.map((s) => s.label)
  const cosValues = cascade.map((s) => s.cosine_similarity)
  const rhoValues = cascade.map((s) => s.spearman_correlation)
  const top5Values = cascade.map((s) => s.top5_overlap)

  return (
    <Plot
      data={[
        {
          type: 'scatter' as const,
          mode: 'lines+markers' as const,
          name: 'Cosine similarity',
          x: labels,
          y: cosValues,
          line: { color: '#3b82f6', width: 2 },
          marker: { size: 7 },
          hovertemplate: '<b>%{x}</b><br>Cosine: %{y:.4f}<extra></extra>',
        },
        {
          type: 'scatter' as const,
          mode: 'lines+markers' as const,
          name: 'Spearman ρ',
          x: labels,
          y: rhoValues,
          line: { color: '#f59e0b', width: 2, dash: 'dash' as const },
          marker: { size: 7 },
          hovertemplate: '<b>%{x}</b><br>ρ: %{y:.4f}<extra></extra>',
        },
        {
          type: 'scatter' as const,
          mode: 'lines+markers' as const,
          name: 'Top-5 overlap',
          x: labels,
          y: top5Values,
          line: { color: '#10b981', width: 2, dash: 'dot' as const },
          marker: { size: 7 },
          hovertemplate: '<b>%{x}</b><br>Top-5: %{y:.4f}<extra></extra>',
        },
      ]}
      layout={{
        margin: { l: 50, r: 20, t: 20, b: 100 },
        height: 300,
        xaxis: {
          tickangle: -20,
          tickfont: { size: 11 },
          gridcolor: '#f3f4f6',
        },
        yaxis: {
          title: 'Similarity to original',
          range: [-0.1, 1.05],
          gridcolor: '#f3f4f6',
        },
        legend: { orientation: 'h', y: -0.45 },
        plot_bgcolor: '#f9fafb',
        paper_bgcolor: '#ffffff',
        hovermode: 'x unified',
      }}
      config={{ responsive: true, displayModeBar: false }}
      style={{ width: '100%' }}
    />
  )
}

// ── Data randomization summary ────────────────────────────────────────────────

function DataRandSummary({ step }: { step: CascadeStep }) {
  return (
    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
      <div className="bg-gray-50 rounded-lg p-4">
        <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Cosine similarity</p>
        <p className={`text-2xl font-bold mt-1 ${simColor(step.cosine_similarity)}`}>
          {step.cosine_similarity.toFixed(4)}
        </p>
        <p className="text-xs text-gray-500 mt-1">{simLabel(step.cosine_similarity)}</p>
      </div>
      <div className="bg-gray-50 rounded-lg p-4">
        <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Spearman ρ</p>
        <p className={`text-2xl font-bold mt-1 ${simColor(step.spearman_correlation)}`}>
          {step.spearman_correlation.toFixed(4)}
        </p>
        <p className="text-xs text-gray-500 mt-1">{simLabel(step.spearman_correlation)}</p>
      </div>
      <div className="bg-gray-50 rounded-lg p-4">
        <p className="text-xs font-medium text-gray-400 uppercase tracking-wider">Top-5 overlap</p>
        <p className={`text-2xl font-bold mt-1 ${simColor(step.top5_overlap)}`}>
          {(step.top5_overlap * 100).toFixed(0)}%
        </p>
        <p className="text-xs text-gray-500 mt-1">{simLabel(step.top5_overlap)}</p>
      </div>
    </div>
  )
}

// ── Main component ────────────────────────────────────────────────────────────

export default function SanityCard({ result }: Props) {
  const [xaiMethod, setXaiMethod] = useState<XAIMethod>('shap')
  const sanity: MethodSanity = xaiMethod === 'shap' ? result.shap : result.lime

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-6 shadow-sm space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-semibold text-gray-800">Sanity Checks</h2>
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

      {/* ── Test 1: Parameter randomization cascade ── */}
      <div>
        <p className="text-sm font-semibold text-gray-700 mb-1">
          Test 1 — Parameter randomization (cascade)
        </p>
        <p className="text-xs text-gray-400 mb-3">
          MLP layers are progressively re-initialized from output to input.
          Similarity to the original explanation should <span className="font-medium">drop</span> as more
          layers are randomized — confirming the method is model-dependent.
        </p>
        <CascadeChart cascade={sanity.parameter_randomization} />

        {/* Final step summary */}
        {(() => {
          const last = sanity.parameter_randomization[sanity.parameter_randomization.length - 1]
          const drops = last.cosine_similarity < 0.5
          return (
            <div className={`mt-3 rounded-lg px-4 py-2 text-sm border ${drops ? 'bg-green-50 border-green-200 text-green-800' : 'bg-red-50 border-red-200 text-red-800'}`}>
              {drops
                ? `✓ Cosine similarity dropped to ${last.cosine_similarity.toFixed(3)} after full randomization — explanation is model-dependent.`
                : `⚠ Cosine similarity remained at ${last.cosine_similarity.toFixed(3)} after full randomization — explanation may not depend on model parameters.`}
            </div>
          )
        })()}
      </div>

      {/* ── Test 2: Data randomization ── */}
      <div>
        <p className="text-sm font-semibold text-gray-700 mb-1">
          Test 2 — Data randomization
        </p>
        <p className="text-xs text-gray-400 mb-3">
          A fresh model was trained on <span className="font-medium">permuted labels</span> (same architecture,
          same scaler).  Low similarity between original and scrambled-model explanations confirms
          the method reflects what the model actually learned.
        </p>
        <DataRandSummary step={sanity.data_randomization} />
      </div>

      <p className="text-xs text-gray-400">
        Reference: Adebayo et al. (2018) "Sanity Checks for Saliency Maps" (NeurIPS 2018).
        Both tests are run with {xaiMethod.toUpperCase()} using {xaiMethod === 'shap' ? '50' : '200'} perturbation samples per call.
      </p>
    </div>
  )
}
