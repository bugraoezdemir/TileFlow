import { useState } from 'react'
import './ModelBrowser.css'

function ModelBrowser({ onModelSelected }) {
  const [models, setModels] = useState([])
  const [filteredModels, setFilteredModels] = useState([])
  const [searchText, setSearchText] = useState('')
  const [category, setCategory] = useState('All')
  const [selectedModel, setSelectedModel] = useState(null)
  const [loading, setLoading] = useState(false)
  const [statusText, setStatusText] = useState("Click 'Refresh Models' to browse the BioImage Model Zoo.")
  const [downloading, setDownloading] = useState(false)

  const fetchModels = async () => {
    setLoading(true)
    setStatusText('Fetching models from BioImage Model Zoo...')
    try {
      const res = await fetch('/api/fetch-models', { method: 'POST' })
      const data = await res.json()
      setModels(data.models)
      setFilteredModels(data.models)
      setStatusText(`Loaded ${data.count} models from BioImage Model Zoo.`)
    } catch (e) {
      setStatusText('Error fetching models.')
    } finally {
      setLoading(false)
    }
  }

  const filterModels = (text, cat) => {
    const st = text.toLowerCase()
    const c = cat.toLowerCase()
    const filtered = models.filter(model => {
      const textMatch = !st ||
        model.name.toLowerCase().includes(st) ||
        (model.description || '').toLowerCase().includes(st) ||
        (model.tags || []).some(t => t.toLowerCase().includes(st))

      const catMatch = c === 'all' ||
        (model.tags || []).some(t => t.toLowerCase().includes(c)) ||
        (model.description || '').toLowerCase().includes(c)

      return textMatch && catMatch
    })
    setFilteredModels(filtered)
    setStatusText(`Showing ${filtered.length} of ${models.length} models.`)
  }

  const handleSearch = (e) => {
    const text = e.target.value
    setSearchText(text)
    filterModels(text, category)
  }

  const handleCategory = (e) => {
    const cat = e.target.value
    setCategory(cat)
    filterModels(searchText, cat)
  }

  const selectModel = (model) => {
    setSelectedModel(model)
    onModelSelected(model)
  }

  const downloadModel = async () => {
    if (!selectedModel) return
    setDownloading(true)
    setStatusText(`Downloading model spec for '${selectedModel.id}'...`)
    try {
      const res = await fetch('/api/download-model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id: selectedModel.id }),
      })
      const data = await res.json()
      if (data.rdf_path) {
        setStatusText(`Model spec for '${selectedModel.id}' saved to ${data.model_dir}`)
      } else {
        setStatusText(`Model '${selectedModel.id}' info saved. Use bioimageio.core to download weights.`)
      }
    } catch (e) {
      setStatusText('Error downloading model.')
    } finally {
      setDownloading(false)
    }
  }

  const detectFramework = (model) => {
    const tags = (model.tags || []).map(t => t.toLowerCase())
    if (tags.some(t => t.includes('pytorch') || t.includes('torch'))) return 'PyTorch'
    if (tags.some(t => t.includes('tensorflow') || t.includes('tf') || t.includes('keras'))) return 'TensorFlow'
    if (tags.some(t => t.includes('onnx'))) return 'ONNX'
    return 'Unknown'
  }

  return (
    <div className="model-browser">
      <div className="model-search-bar">
        <input
          type="text"
          placeholder="Search models by name, task, or tag..."
          value={searchText}
          onChange={handleSearch}
        />
        <select value={category} onChange={handleCategory}>
          <option>All</option>
          <option>Segmentation</option>
          <option>Denoising</option>
          <option>Classification</option>
          <option>Restoration</option>
          <option>Detection</option>
        </select>
        <button onClick={fetchModels} disabled={loading}>
          {loading ? 'Loading...' : 'Refresh Models'}
        </button>
      </div>

      <div className="model-content">
        <div className="model-list">
          <table>
            <thead>
              <tr>
                <th>Name</th>
                <th>Tags</th>
                <th>Framework</th>
              </tr>
            </thead>
            <tbody>
              {filteredModels.map(model => (
                <tr
                  key={model.id}
                  className={selectedModel?.id === model.id ? 'selected' : ''}
                  onClick={() => selectModel(model)}
                >
                  <td>{model.name}</td>
                  <td>{(model.tags || []).slice(0, 5).join(', ')}</td>
                  <td>{detectFramework(model)}</td>
                </tr>
              ))}
              {filteredModels.length === 0 && (
                <tr><td colSpan={3} className="empty-row">No models loaded. Click "Refresh Models" to fetch.</td></tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="model-detail">
          {selectedModel ? (
            <>
              <h3>{selectedModel.name}</h3>
              <p><strong>ID:</strong> {selectedModel.id}</p>
              <p><strong>Description:</strong> {selectedModel.description || 'N/A'}</p>
              <p><strong>Tags:</strong> {(selectedModel.tags || []).join(', ')}</p>
              <p><strong>License:</strong> {selectedModel.license || 'Unknown'}</p>
              {selectedModel.authors && selectedModel.authors.length > 0 && (
                <p><strong>Authors:</strong> {selectedModel.authors.map(a =>
                  typeof a === 'object' ? a.name || JSON.stringify(a) : a
                ).join(', ')}</p>
              )}
              {selectedModel.source && (
                <p><strong>Source:</strong> <a href={selectedModel.source} target="_blank" rel="noopener noreferrer">{selectedModel.source}</a></p>
              )}
              <button onClick={downloadModel} disabled={downloading}>
                {downloading ? 'Downloading...' : 'Download Selected Model'}
              </button>
            </>
          ) : (
            <p className="no-selection">Select a model from the list above to see details.</p>
          )}
          <p className="model-status">{statusText}</p>
        </div>
      </div>
    </div>
  )
}

export default ModelBrowser
