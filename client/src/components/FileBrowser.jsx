import { useState, useEffect } from 'react'
import './FileBrowser.css'

function FileBrowser({ onSelect, onClose }) {
  const [entries, setEntries] = useState([])
  const [currentPath, setCurrentPath] = useState('')
  const [loading, setLoading] = useState(false)
  const [manualPath, setManualPath] = useState('')

  useEffect(() => {
    loadDir('')
  }, [])

  const loadDir = async (path) => {
    setLoading(true)
    try {
      const url = path ? `/api/list-zarr-dirs?path=${encodeURIComponent(path)}` : '/api/list-zarr-dirs'
      const res = await fetch(url)
      const data = await res.json()
      if (!data.error) {
        setEntries(data.entries)
        setCurrentPath(data.current)
        setManualPath(data.current)
      }
    } catch (e) {
      // ignore
    } finally {
      setLoading(false)
    }
  }

  const goUp = () => {
    const sep = currentPath.includes('\\') ? '\\' : '/'
    const parts = currentPath.split(sep).filter(Boolean)
    parts.pop()
    const parent = parts.length
      ? (currentPath.startsWith('\\\\') ? '\\\\' : '') + parts.join(sep)
      : sep
    if (parent && parent !== currentPath) loadDir(parent)
  }

  const handleEntry = (entry) => {
    if (entry.is_zarr) {
      onSelect(entry.path)
    } else {
      loadDir(entry.path)
    }
  }

  const handleManualLoad = () => {
    if (manualPath.trim()) {
      onSelect(manualPath.trim())
    }
  }

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal file-browser-modal" onClick={e => e.stopPropagation()}>
        <h2>Open OME-Zarr Dataset</h2>

        <div className="path-input-row">
          <input
            type="text"
            value={manualPath}
            onChange={(e) => setManualPath(e.target.value)}
            placeholder="Enter path to .zarr directory..."
            onKeyDown={(e) => { if (e.key === 'Enter') handleManualLoad() }}
          />
          <button onClick={handleManualLoad}>Load</button>
        </div>

        <div className="browser-toolbar">
          <button onClick={goUp} disabled={!currentPath || currentPath === '/'}>Up</button>
          <span className="current-path">{currentPath}</span>
        </div>

        <div className="file-list">
          {loading ? (
            <div className="file-loading">Loading...</div>
          ) : entries.length === 0 ? (
            <div className="file-empty">No directories found</div>
          ) : (
            entries.map(entry => (
              <div
                key={entry.path}
                className={`file-entry ${entry.is_zarr ? 'zarr-entry' : ''}`}
                onClick={() => handleEntry(entry)}
              >
                <span className="file-icon">{entry.is_zarr ? '\uD83D\uDCCA' : '\uD83D\uDCC1'}</span>
                <span className="file-name">{entry.name}</span>
                {entry.is_zarr && <span className="zarr-badge">OME-Zarr</span>}
              </div>
            ))
          )}
        </div>

        <div className="modal-actions">
          <button onClick={onClose}>Cancel</button>
        </div>
      </div>
    </div>
  )
}

export default FileBrowser
