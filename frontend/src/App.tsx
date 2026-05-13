import { useState } from 'react'
import ImageTab from './components/ImageTab'
import TabularTab from './components/TabularTab'

type Tab = 'tabular' | 'images'

const TABS: { id: Tab; label: string }[] = [
  { id: 'tabular', label: 'Табличные данные' },
  { id: 'images', label: 'Изображения' },
]

export default function App() {
  const [activeTab, setActiveTab] = useState<Tab>('tabular')

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="bg-white border-b border-gray-200 shadow-sm">
        <div className="max-w-5xl mx-auto px-6 py-4">
          <h1 className="text-xl font-bold text-gray-900">XAI Dashboard</h1>
          <p className="text-xs text-gray-400 mt-0.5">
            Объяснимый ИИ — SHAP · LIME · Grad-CAM · Grad-CAM++ · Guided Backprop
          </p>
        </div>
      </header>

      <div className="max-w-5xl mx-auto px-6 pt-5">
        <div className="flex border-b border-gray-200">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`px-5 py-2.5 text-sm font-medium border-b-2 transition-colors ${
                activeTab === tab.id
                  ? 'border-blue-600 text-blue-600'
                  : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      <main className="max-w-5xl mx-auto px-6 py-6">
        {activeTab === 'tabular' ? <TabularTab /> : <ImageTab />}
      </main>
    </div>
  )
}
