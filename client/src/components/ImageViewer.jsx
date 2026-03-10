import { useState, useEffect, useCallback } from 'react'
import './ImageViewer.css'

function ImageViewer({ source, hasData, processing, outputVariants = [], outputDefaultVariant = '', datasetKey = '' }) {
  const [imageData, setImageData] = useState(null)
  const [datasetInfo, setDatasetInfo] = useState(null)
  const [resolution, setResolution] = useState('0')
  const [slices, setSlices] = useState({})
  const [loading, setLoading] = useState(false)
  const [vmin, setVmin] = useState(0)
  const [vmax, setVmax] = useState(1)
  const [selectedVariant, setSelectedVariant] = useState('')

  const effectiveVariant = source === 'output'
    ? (selectedVariant || outputDefaultVariant || outputVariants[0]?.id || '')
    : ''

  const fetchDatasetInfo = useCallback(async () => {
    if (!hasData) return
    try {
      const params = new URLSearchParams({ source })
      if (effectiveVariant) {
        params.set('variant', effectiveVariant)
      }
      const res = await fetch(`/api/dataset-info?${params.toString()}`)
      const data = await res.json()
      if (!data.error) {
        setDatasetInfo(data)
        if (data.resolution_levels.length > 0) {
          setResolution(data.resolution_levels[0].path)
          const initSlices = {}
          data.resolution_levels[0].sliders.forEach(s => {
            initSlices[s.axis] = 0
          })
          setSlices(initSlices)
        }
      }
    } catch (e) {
      // ignore
    }
  }, [effectiveVariant, hasData, source])

  useEffect(() => {
    fetchDatasetInfo()
  }, [fetchDatasetInfo])

  useEffect(() => {
    setImageData(null)
    setDatasetInfo(null)
    setResolution('0')
    setSlices({})
    setVmin(0)
    setVmax(1)
    if (source === 'output') {
      setSelectedVariant('')
    }
  }, [datasetKey, source])

  useEffect(() => {
    if (source !== 'output') return
    const fallbackVariant = outputDefaultVariant || outputVariants[0]?.id || ''
    if (!fallbackVariant) {
      setSelectedVariant('')
      return
    }
    const stillValid = outputVariants.some(variant => variant.id === selectedVariant)
    if (!selectedVariant || !stillValid) {
      setSelectedVariant(fallbackVariant)
    }
  }, [outputDefaultVariant, outputVariants, selectedVariant, source])

  const fetchImage = useCallback(async () => {
    if (!hasData) return
    setLoading(true)
    try {
      const params = new URLSearchParams({
        source,
        resolution,
        slices: JSON.stringify(slices),
      })
      if (effectiveVariant) {
        params.set('variant', effectiveVariant)
      }
      const res = await fetch(`/api/slice-image?${params.toString()}`)
      const data = await res.json()
      if (!data.error) {
        setImageData(data.image)
        setVmin(data.vmin)
        setVmax(data.vmax)
      }
    } catch (e) {
      // ignore
    } finally {
      setLoading(false)
    }
  }, [effectiveVariant, hasData, resolution, slices, source])

  useEffect(() => {
    fetchImage()
  }, [fetchImage])

  useEffect(() => {
    if (hasData && source === 'output' && !processing) {
      fetchDatasetInfo()
    }
  }, [hasData, source, processing, fetchDatasetInfo])

  useEffect(() => {
    if (hasData && source === 'input') {
      fetchDatasetInfo()
    }
  }, [hasData, source, datasetKey, fetchDatasetInfo])

  const handleSliderChange = (axis, value) => {
    setSlices(prev => ({ ...prev, [axis]: parseInt(value) }))
  }

  const handleResolutionChange = (e) => {
    const newRes = e.target.value
    setResolution(newRes)
    if (datasetInfo) {
      const level = datasetInfo.resolution_levels.find(l => l.path === newRes)
      if (level) {
        const initSlices = {}
        level.sliders.forEach(s => {
          initSlices[s.axis] = 0
        })
        setSlices(initSlices)
      }
    }
  }

  if (!hasData) {
    return (
      <div className="viewer-empty">
        <p>No data loaded</p>
      </div>
    )
  }

  const currentLevel = datasetInfo?.resolution_levels.find(l => l.path === resolution)

  return (
    <div className="image-viewer">
      <div className="viewer-image-area">
        {loading && <div className="viewer-loading">Loading...</div>}
        {imageData ? (
          <img
            src={`data:image/png;base64,${imageData}`}
            alt={`${source} view`}
            className="viewer-image"
          />
        ) : (
          <div className="viewer-placeholder">Loading image...</div>
        )}
      </div>

      <div className="viewer-controls">
        {source === 'output' && outputVariants.length > 0 && (
          <div className="control-row">
            <label>Output:</label>
            <select value={effectiveVariant} onChange={(e) => setSelectedVariant(e.target.value)}>
              {outputVariants.map(variant => (
                <option key={variant.id} value={variant.id}>
                  {variant.label}
                </option>
              ))}
            </select>
          </div>
        )}

        <div className="control-row">
          <label>Resolution:</label>
          <select value={resolution} onChange={handleResolutionChange}>
            {datasetInfo?.resolution_levels.map(level => (
              <option key={level.path} value={level.path}>
                Level {level.path} ({level.shape.join(' x ')})
              </option>
            ))}
          </select>
        </div>

        {currentLevel?.sliders.map(slider => (
          <div className="control-row" key={slider.axis}>
            <label>{slider.label} = {slices[slider.axis] || 0}</label>
            <input
              type="range"
              min={0}
              max={slider.max}
              value={slices[slider.axis] || 0}
              onChange={(e) => handleSliderChange(slider.axis, e.target.value)}
            />
          </div>
        ))}

        {source === 'output' && outputVariants.length > 0 && (
          <div className="viewer-output-path">
            {(outputVariants.find(variant => variant.id === effectiveVariant)?.path) || ''}
          </div>
        )}

        <div className="value-range">
          <span>Min: {vmin.toFixed(1)}</span>
          <span>Max: {vmax.toFixed(1)}</span>
        </div>
      </div>
    </div>
  )
}

export default ImageViewer
