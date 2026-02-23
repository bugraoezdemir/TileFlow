import { useState } from 'react'
import './MetadataPanel.css'

function MetadataPanel({ metadata }) {
  const [expanded, setExpanded] = useState({
    general: true,
    shape: false,
    chunks: false,
    scales: false,
    units: false,
    layers: false,
  })

  const toggle = (key) => {
    setExpanded(prev => ({ ...prev, [key]: !prev[key] }))
  }

  if (!metadata) return null

  return (
    <div className="metadata-panel">
      <h4 className="metadata-title">Dataset: {metadata.name}</h4>

      <div className="meta-group">
        <div className="meta-group-header" onClick={() => toggle('general')}>
          <span>{expanded.general ? '\u25BC' : '\u25B6'} General</span>
        </div>
        {expanded.general && (
          <div className="meta-group-body">
            <div className="meta-row"><span>Axis Order</span><span>{metadata.axis_order}</span></div>
            <div className="meta-row"><span>Dimensions</span><span>{metadata.ndim}</span></div>
            <div className="meta-row"><span>Resolution Levels</span><span>{metadata.nlayers}</span></div>
            <div className="meta-row"><span>Data Type</span><span>{metadata.dtype}</span></div>
            <div className="meta-row"><span>Tag/Name</span><span>{metadata.tag}</span></div>
          </div>
        )}
      </div>

      <div className="meta-group">
        <div className="meta-group-header" onClick={() => toggle('shape')}>
          <span>{expanded.shape ? '\u25BC' : '\u25B6'} Shape (Full Resolution)</span>
        </div>
        {expanded.shape && (
          <div className="meta-group-body">
            {metadata.axis_order.split('').map((ax, i) => (
              <div className="meta-row" key={ax}><span>{ax.toUpperCase()}</span><span>{metadata.shape[i]}</span></div>
            ))}
          </div>
        )}
      </div>

      <div className="meta-group">
        <div className="meta-group-header" onClick={() => toggle('chunks')}>
          <span>{expanded.chunks ? '\u25BC' : '\u25B6'} Chunks (Full Resolution)</span>
        </div>
        {expanded.chunks && (
          <div className="meta-group-body">
            {metadata.axis_order.split('').map((ax, i) => (
              <div className="meta-row" key={ax}><span>{ax.toUpperCase()}</span><span>{metadata.chunks[i]}</span></div>
            ))}
          </div>
        )}
      </div>

      <div className="meta-group">
        <div className="meta-group-header" onClick={() => toggle('layers')}>
          <span>{expanded.layers ? '\u25BC' : '\u25B6'} Resolution Layers</span>
        </div>
        {expanded.layers && (
          <div className="meta-group-body">
            {metadata.layers.map(layer => (
              <div key={layer.path} className="meta-sublayer">
                <div className="meta-row"><span>Level {layer.path}</span><span></span></div>
                <div className="meta-row sub"><span>Shape</span><span>{JSON.stringify(layer.shape)}</span></div>
                <div className="meta-row sub"><span>Chunks</span><span>{JSON.stringify(layer.chunks)}</span></div>
              </div>
            ))}
          </div>
        )}
      </div>

      {metadata.units && (
        <div className="meta-group">
          <div className="meta-group-header" onClick={() => toggle('units')}>
            <span>{expanded.units ? '\u25BC' : '\u25B6'} Units</span>
          </div>
          {expanded.units && (
            <div className="meta-group-body">
              {metadata.axis_order.split('').map((ax, i) => (
                <div className="meta-row" key={ax}><span>{ax.toUpperCase()}</span><span>{metadata.units[i]}</span></div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default MetadataPanel
