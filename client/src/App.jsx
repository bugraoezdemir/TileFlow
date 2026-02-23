import { useState, useEffect, useCallback } from 'react'
import './App.css'
import MetadataPanel from './components/MetadataPanel'
import ImageViewer from './components/ImageViewer'
import ModelBrowser from './components/ModelBrowser'
import ProcessingPanel from './components/ProcessingPanel'
import FileBrowser from './components/FileBrowser'

function App() {
  const [activeTab, setActiveTab] = useState('viewer')
  const [metadata, setMetadata] = useState(null)
  const [inputPath, setInputPath] = useState('')
  const [hasInput, setHasInput] = useState(false)
  const [hasOutput, setHasOutput] = useState(false)
  const [processing, setProcessing] = useState(false)
  const [progress, setProgress] = useState(0)
  const [statusMessage, setStatusMessage] = useState('Ready. Load an OME-Zarr dataset to begin.')
  const [selectedModel, setSelectedModel] = useState(null)
  const [showFileBrowser, setShowFileBrowser] = useState(false)

  const pollStatus = useCallback(async () => {
    try {
      const res = await fetch('/api/status')
      const data = await res.json()
      setHasInput(data.has_input)
      setHasOutput(data.has_output)
      setProcessing(data.processing)
      setProgress(data.progress)
      setStatusMessage(data.status_message)
      setInputPath(data.input_path)
    } catch (e) {
      // server not ready yet
    }
  }, [])

  useEffect(() => {
    pollStatus()
    const interval = setInterval(pollStatus, 1500)
    return () => clearInterval(interval)
  }, [pollStatus])

  const createSample = async () => {
    setStatusMessage('Creating sample dataset...')
    try {
      const res = await fetch('/api/create-sample', { method: 'POST' })
      const data = await res.json()
      if (data.error) {
        setStatusMessage(`Error: ${data.error}`)
      } else {
        setMetadata(data.metadata)
        setStatusMessage('Sample dataset created and loaded')
        setHasInput(true)
      }
    } catch (e) {
      setStatusMessage(`Error: ${e.message}`)
    }
  }

  const loadDataset = async (path) => {
    setStatusMessage(`Loading dataset from ${path}...`)
    try {
      const res = await fetch('/api/load-dataset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path }),
      })
      const data = await res.json()
      if (data.error) {
        setStatusMessage(`Error: ${data.error}`)
      } else {
        setMetadata(data.metadata)
        setStatusMessage(`Dataset loaded: ${path}`)
        setHasInput(true)
        setShowFileBrowser(false)
      }
    } catch (e) {
      setStatusMessage(`Error: ${e.message}`)
    }
  }

  return (
    <div className="app">
      <header className="app-header">
        <h1>OME-Zarr AI Processor</h1>
        <div className="toolbar">
          <button onClick={() => setShowFileBrowser(true)}>Open OME-Zarr</button>
          <button onClick={createSample}>Sample Data</button>
          <span className="separator">|</span>
          <button onClick={() => setActiveTab('viewer')} className={activeTab === 'viewer' ? 'active' : ''}>
            Image Viewer
          </button>
          <button onClick={() => setActiveTab('models')} className={activeTab === 'models' ? 'active' : ''}>
            Model Browser
          </button>
        </div>
      </header>

      <div className="app-body">
        <aside className="left-panel">
          <div className="panel-section">
            <h3>Input / Output</h3>
            <p className="input-label">{hasInput ? `Input: ${inputPath.split('/').pop()}` : 'No input loaded'}</p>
            <button className="full-width" onClick={() => setShowFileBrowser(true)}>Open OME-Zarr</button>
            {metadata && <MetadataPanel metadata={metadata} />}
          </div>

          <ProcessingPanel
            hasInput={hasInput}
            processing={processing}
            progress={progress}
            statusMessage={statusMessage}
            selectedModel={selectedModel}
            onStatusChange={setStatusMessage}
            onPollStatus={pollStatus}
          />
        </aside>

        <main className="right-panel">
          {activeTab === 'viewer' && (
            <div className="viewer-container">
              <div className="viewer-pane">
                <h3>Input</h3>
                <ImageViewer source="input" hasData={hasInput} processing={processing} />
              </div>
              <div className="viewer-pane">
                <h3>Output</h3>
                <ImageViewer source="output" hasData={hasOutput} processing={processing} />
              </div>
            </div>
          )}
          {activeTab === 'models' && (
            <ModelBrowser onModelSelected={setSelectedModel} />
          )}
        </main>
      </div>

      <footer className="status-bar">
        {processing && (
          <div className="progress-bar-container">
            <div className="progress-bar" style={{ width: `${progress}%` }}></div>
          </div>
        )}
        <span>{statusMessage}</span>
      </footer>

      {showFileBrowser && (
        <FileBrowser
          onSelect={loadDataset}
          onClose={() => setShowFileBrowser(false)}
        />
      )}
    </div>
  )
}

export default App
