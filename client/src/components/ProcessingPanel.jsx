import { useState, useEffect } from 'react'
import './ProcessingPanel.css'

function ProcessingPanel({ hasInput, processing, progress, statusMessage, selectedModel, onStatusChange, onPollStatus }) {
  const [builtinModels, setBuiltinModels] = useState([])
  const [selectedBuiltin, setSelectedBuiltin] = useState('')
  const [useThreshold, setUseThreshold] = useState(false)
  const [threshold, setThreshold] = useState(0.5)

  useEffect(() => {
    fetch('/api/builtin-models')
      .then(r => r.json())
      .then(data => setBuiltinModels(data))
      .catch(() => {})
  }, [])

  const runProcessing = async () => {
    const modelId = selectedBuiltin || (selectedModel?.id) || null
    onStatusChange('Starting processing...')
    try {
      const res = await fetch('/api/run-processing', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: modelId,
          use_threshold: useThreshold,
          threshold: threshold,
        }),
      })
      const data = await res.json()
      if (data.error) {
        onStatusChange(`Error: ${data.error}`)
      } else {
        onStatusChange('Processing started...')
        const pollInterval = setInterval(() => {
          onPollStatus()
        }, 500)
        setTimeout(() => clearInterval(pollInterval), 300000)
      }
    } catch (e) {
      onStatusChange(`Error: ${e.message}`)
    }
  }

  return (
    <div className="panel-section processing-panel">
      <h3>Processing</h3>

      <label className="field-label">Built-in Model:</label>
      <select
        className="full-width-select"
        value={selectedBuiltin}
        onChange={(e) => setSelectedBuiltin(e.target.value)}
      >
        <option value="">(Use Model Browser selection)</option>
        {builtinModels.map(m => (
          <option key={m.id} value={m.id}>{m.name}</option>
        ))}
      </select>

      {selectedModel && !selectedBuiltin && (
        <p className="selected-info">Model Browser: {selectedModel.name}</p>
      )}

      <div className="threshold-row">
        <label>
          <input
            type="checkbox"
            checked={useThreshold}
            onChange={(e) => setUseThreshold(e.target.checked)}
          />
          Binary output (threshold):
        </label>
        <input
          type="number"
          min="0"
          max="1"
          step="0.05"
          value={threshold}
          onChange={(e) => setThreshold(parseFloat(e.target.value))}
          disabled={!useThreshold}
          className="threshold-input"
        />
      </div>

      <button
        className="run-btn"
        onClick={runProcessing}
        disabled={!hasInput || processing}
      >
        {processing ? 'Processing...' : 'Run Processing'}
      </button>

      {processing && (
        <div className="proc-progress-container">
          <div className="proc-progress-bar" style={{ width: `${progress}%` }}></div>
          <span className="proc-progress-text">{progress}%</span>
        </div>
      )}

      <p className="proc-status">{statusMessage}</p>
    </div>
  )
}

export default ProcessingPanel
