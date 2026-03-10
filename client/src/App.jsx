import { useState, useEffect, useCallback } from 'react'
import './App.css'
import MetadataPanel from './components/MetadataPanel'
import ImageViewer from './components/ImageViewer'
import ProcessingPanel from './components/ProcessingPanel'
import FileBrowser from './components/FileBrowser'

function App() {
  const [metadata, setMetadata] = useState(null)
  const [inputPath, setInputPath] = useState('')
  const [hasInput, setHasInput] = useState(false)
  const [hasOutput, setHasOutput] = useState(false)
  const [processing, setProcessing] = useState(false)
  const [progress, setProgress] = useState(0)
  const [statusMessage, setStatusMessage] = useState('Ready. Load an OME-Zarr dataset to begin.')
  const [outputVariants, setOutputVariants] = useState([])
  const [outputDefaultVariant, setOutputDefaultVariant] = useState('')
  const [showFileBrowser, setShowFileBrowser] = useState(false)
  const [serverConnected, setServerConnected] = useState(false)
  const [initialized, setInitialized] = useState(false)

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
      setOutputVariants(data.output_variants || [])
      setOutputDefaultVariant(data.output_default_variant || '')
      
      // If we were disconnected and got a successful response, server is back
      if (!serverConnected) {
        setServerConnected(true)
      }
      
      // Clear metadata if no input
      if (!data.has_input && initialized) {
        setMetadata(null)
      }
    } catch (e) {
      // server not ready yet
      setServerConnected(false)
    }
  }, [serverConnected, initialized])

  useEffect(() => {
    // Initial sync with backend
    const initialSync = async () => {
      await pollStatus()
      setInitialized(true)
    }
    initialSync()
  }, [])

  useEffect(() => {
    if (!initialized) return
    const interval = setInterval(pollStatus, 1500)
    return () => clearInterval(interval)
  }, [pollStatus, initialized])

  const loadDataset = async (path) => {
    setStatusMessage(`Loading dataset from ${path}...`)
    setHasInput(false)
    setHasOutput(false)
    setMetadata(null)
    setOutputVariants([])
    setOutputDefaultVariant('')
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
        setInputPath(data.path || path)
        setStatusMessage(`Dataset loaded: ${data.path || path}`)
        setHasInput(true)
        setHasOutput(false)
        setShowFileBrowser(false)
      }
    } catch (e) {
      setStatusMessage(`Error: ${e.message}`)
    }
  }

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>TileFlow</h1>
          <p className="app-subtitle">Load an OME-Zarr, choose a layer, run Cellpose or BioImage.IO processing, and inspect the output.</p>
        </div>
        <div className="toolbar">
          <button onClick={() => setShowFileBrowser(true)}>Open OME-Zarr</button>
          <span className={`server-pill ${serverConnected ? 'online' : 'offline'}`}>
            {serverConnected ? 'Backend online' : 'Backend offline'}
          </span>
        </div>
      </header>

      <div className="app-body">
        <aside className="left-panel">
          <div className="panel-section">
            <h3>Dataset</h3>
            <p className="input-label">{hasInput ? `Input: ${inputPath.split('/').pop()}` : 'No input loaded'}</p>
            <button className="full-width" onClick={() => setShowFileBrowser(true)}>Open OME-Zarr</button>
            {metadata && <MetadataPanel key={inputPath || metadata.name} metadata={metadata} />}
          </div>

          <ProcessingPanel
            metadata={metadata}
            inputPath={inputPath}
            hasInput={hasInput}
            processing={processing}
            progress={progress}
            statusMessage={statusMessage}
            onStatusChange={setStatusMessage}
            onPollStatus={pollStatus}
          />
        </aside>

        <main className="right-panel">
          <div className="viewer-container">
            <div className="viewer-pane">
              <h3>Input</h3>
              <ImageViewer
                key={`input:${inputPath || 'empty'}`}
                source="input"
                hasData={hasInput}
                processing={processing}
                datasetKey={inputPath}
              />
            </div>
            <div className="viewer-pane">
              <h3>Output</h3>
              <ImageViewer
                key={`output:${inputPath || 'empty'}:${outputVariants.map(variant => variant.id).join('|')}`}
                source="output"
                hasData={hasOutput}
                processing={processing}
                outputVariants={outputVariants}
                outputDefaultVariant={outputDefaultVariant}
                datasetKey={`${inputPath}:${outputVariants.map(variant => variant.id).join('|')}`}
              />
            </div>
          </div>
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
