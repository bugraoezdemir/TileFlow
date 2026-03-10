import { useEffect, useMemo, useState } from 'react'
import './ProcessingPanel.css'

function preferredDevice(devices) {
  return devices.find(device => device !== 'cpu') || devices[0] || 'cpu'
}

function titleSort(items) {
  return [...items].sort((left, right) => left.localeCompare(right))
}

function ProcessingPanel({ metadata, inputPath, hasInput, processing, progress, statusMessage, onStatusChange, onPollStatus }) {
  const [modelFamily, setModelFamily] = useState('cellpose')
  const [cellposeModels, setCellposeModels] = useState([])
  const [bioimageModels, setBioimageModels] = useState([])
  const [modelPreset, setModelPreset] = useState('cpsam')
  const [modelName, setModelName] = useState('cpsam')
  const [bioimageModelId, setBioimageModelId] = useState('')
  const [bioimageTaskFilter, setBioimageTaskFilter] = useState('all')
  const [bioimageTargetFilter, setBioimageTargetFilter] = useState('all')
  const [resolutionLevel, setResolutionLevel] = useState('0')
  const [timeIndex, setTimeIndex] = useState(0)
  const [channelIndex, setChannelIndex] = useState(0)
  const [outputPath, setOutputPath] = useState('output.zarr')
  const [device, setDevice] = useState('cpu')
  const [volumeMode, setVolumeMode] = useState('3d')
  const [availableDevices, setAvailableDevices] = useState(['cpu'])
  const [nWorkers, setNWorkers] = useState(1)
  const [ncpus, setNCpus] = useState(4)
  const [threadsPerWorker, setThreadsPerWorker] = useState(1)
  const [memoryLimit, setMemoryLimit] = useState('16GB')
  const [workerMode, setWorkerMode] = useState('auto')
  const [regionMemoryMb, setRegionMemoryMb] = useState(512)
  const [bioimageTileCoreSize, setBioimageTileCoreSize] = useState('')
  const [bioimageThreshold, setBioimageThreshold] = useState('0.5')
  const [bioimageInvertOutput, setBioimageInvertOutput] = useState(false)
  const [bioimageSaveMask, setBioimageSaveMask] = useState(true)
  const [diameter, setDiameter] = useState(30)
  const [flowThreshold, setFlowThreshold] = useState('')
  const [cellprobThreshold, setCellprobThreshold] = useState('')
  const [blocksizeZ, setBlocksizeZ] = useState(64)
  const [blocksizeY, setBlocksizeY] = useState(256)
  const [blocksizeX, setBlocksizeX] = useState(256)
  const [blocksizeEdited, setBlocksizeEdited] = useState(false)

  const axisOrder = metadata?.axis_order?.split('') || []
  const fullShape = metadata?.shape || []

  const axisSize = useMemo(() => {
    const result = {}
    axisOrder.forEach((axis, index) => {
      result[axis] = fullShape[index]
    })
    return result
  }, [axisOrder, fullShape])

  const hasZ = axisOrder.includes('z')
  const hasT = axisOrder.includes('t')
  const hasC = axisOrder.includes('c')
  const overlapHint = Number.isFinite(Number(diameter)) ? Number(diameter) * 2 : 60
  const selectedLayer = useMemo(
    () => (metadata?.layers || []).find(layer => layer.path === resolutionLevel) || metadata?.layers?.[0] || null,
    [metadata, resolutionLevel],
  )
  const selectedLayerShape = selectedLayer?.shape || []
  const spatialAxes = axisOrder.filter(axis => axis !== 't' && axis !== 'c')
  const keptAxes = spatialAxes.join('')
  const selectedSpatialShape = useMemo(() => {
    return axisOrder.reduce((result, axis, index) => {
      if (axis === 't' || axis === 'c') {
        return result
      }
      const size = Number(selectedLayerShape[index])
      if (Number.isFinite(size) && size > 0) {
        result.push(size)
      }
      return result
    }, [])
  }, [axisOrder, selectedLayerShape])
  const requestedBlocksize = useMemo(() => {
    if (keptAxes === 'zyx') {
      return [blocksizeZ, blocksizeY, blocksizeX]
    }
    return [blocksizeY, blocksizeX]
  }, [blocksizeX, blocksizeY, blocksizeZ, keptAxes])
  const effectiveBlocksize = useMemo(() => {
    return selectedSpatialShape.map((size, index) => Math.min(size, requestedBlocksize[index] || size))
  }, [requestedBlocksize, selectedSpatialShape])
  const blockCounts = useMemo(() => {
    return selectedSpatialShape.map((size, index) => {
      const block = effectiveBlocksize[index] || 1
      return Math.max(1, Math.ceil(size / block))
    })
  }, [effectiveBlocksize, selectedSpatialShape])
  const totalBlocks = blockCounts.reduce((product, count) => product * count, blockCounts.length ? 1 : 0)
  const sliceBySliceMode = keptAxes === 'zyx' && volumeMode === 'slice-by-slice'
  const singleBlockFastPath = keptAxes === 'yx' && totalBlocks === 1 && selectedSpatialShape.length === 2
  const executionPathLabel = sliceBySliceMode
    ? '2D slice-by-slice path'
    : singleBlockFastPath
      ? 'Direct single-block path'
      : 'Distributed Cellpose path'
  const executionPathNote = sliceBySliceMode
    ? `Processes ${selectedSpatialShape[0] || 0} z-slices independently as 2D images.`
    : singleBlockFastPath
    ? '2D selection fits into one block, so the runner skips Dask orchestration.'
    : keptAxes === 'zyx' && totalBlocks === 1
      ? '3D one-block inputs still use the distributed path to preserve the current behavior.'
      : `Estimated block grid: ${blockCounts.join(' x ') || 'n/a'} (${totalBlocks || 0} block${totalBlocks === 1 ? '' : 's'}).`
  const suggestedBlocksize = useMemo(() => {
    if (keptAxes === 'zyx') {
      const [z = 16, y = 128, x = 128] = selectedSpatialShape
      return {
        z: Math.max(1, Math.min(z, 16)),
        y: Math.max(1, Math.min(y, 128)),
        x: Math.max(1, Math.min(x, 128)),
      }
    }
    const [y = 256, x = 256] = selectedSpatialShape
    return {
      z: 1,
      y: Math.max(1, Math.min(y, 256)),
      x: Math.max(1, Math.min(x, 256)),
    }
  }, [keptAxes, selectedSpatialShape])
  const singleVolumeWarning = keptAxes === 'zyx' && totalBlocks === 1
  const cpu3DWarning = keptAxes === 'zyx' && device === 'cpu'
  const selectedBioimageModel = useMemo(
    () => bioimageModels.find(model => model.id === bioimageModelId) || null,
    [bioimageModelId, bioimageModels],
  )
  const isBioimage = modelFamily === 'bioimageio'
  const bioimageTaskOptions = useMemo(() => {
    const values = bioimageModels.flatMap(model => model.task_labels || [])
    return titleSort(Array.from(new Set(values.filter(Boolean))))
  }, [bioimageModels])
  const bioimageTargetOptions = useMemo(() => {
    const values = bioimageModels.flatMap(model => model.target_labels || [])
    return titleSort(Array.from(new Set(values.filter(Boolean))))
  }, [bioimageModels])
  const filteredBioimageModels = useMemo(() => {
    return bioimageModels.filter(model => {
      const taskMatch = bioimageTaskFilter === 'all' || (model.task_labels || []).includes(bioimageTaskFilter)
      const targetMatch = bioimageTargetFilter === 'all' || (model.target_labels || []).includes(bioimageTargetFilter)
      return taskMatch && targetMatch
    })
  }, [bioimageModels, bioimageTargetFilter, bioimageTaskFilter])
  const groupedBioimageModels = useMemo(() => {
    const grouped = new Map()
    filteredBioimageModels.forEach(model => {
      const groupLabel = `${model.primary_task || 'Other'} / ${model.primary_target || 'General'}`
      if (!grouped.has(groupLabel)) {
        grouped.set(groupLabel, [])
      }
      grouped.get(groupLabel).push(model)
    })
    return Array.from(grouped.entries())
      .sort((left, right) => left[0].localeCompare(right[0]))
      .map(([label, models]) => [
        label,
        [...models].sort((left, right) => (left.display_name || left.name || left.id).localeCompare(right.display_name || right.name || right.id)),
      ])
  }, [filteredBioimageModels])
  const selectedFilteredBioimageModel = useMemo(
    () => filteredBioimageModels.find(model => model.id === bioimageModelId) || null,
    [bioimageModelId, filteredBioimageModels],
  )
  const derivedMaskOutputPath = useMemo(() => {
    const trimmedOutputPath = outputPath.trim()
    if (!trimmedOutputPath) return ''
    if (/\.zarr$/i.test(trimmedOutputPath)) {
      return trimmedOutputPath.replace(/\.zarr$/i, '_mask.zarr')
    }
    return `${trimmedOutputPath}_mask`
  }, [outputPath])

  const workerModePayload = useMemo(() => {
    if (workerMode === 'threads') return false
    if (workerMode === 'processes') return true
    return null
  }, [workerMode])

  useEffect(() => {
    fetch('/api/cellpose-models')
      .then(r => r.json())
      .then(data => setCellposeModels(data.models || []))
      .catch(() => {})

    fetch('/api/bioimage-models')
      .then(r => r.json())
      .then(data => {
        const models = data.models || []
        setBioimageModels(models)
        if (models.length > 0) {
          setBioimageModelId(models[0].id)
        }
      })
      .catch(() => {})

    fetch('/api/output-path')
      .then(r => r.json())
      .then(data => setOutputPath(data.output_path || 'output.zarr'))
      .catch(() => {})

    fetch('/api/available-devices')
      .then(r => r.json())
      .then(data => {
        const devices = data.devices || ['cpu']
        setAvailableDevices(devices)
        if (devices.length > 0) {
          setDevice(current => {
            if (current && devices.includes(current) && current !== 'cpu') {
              return current
            }
            return preferredDevice(devices)
          })
        }
      })
      .catch(() => {})
  }, [])

  useEffect(() => {
    if (metadata?.layers?.length) {
      setResolutionLevel(metadata.layers[0].path)
      setBlocksizeEdited(false)
    }
  }, [metadata])

  useEffect(() => {
    if (!isBioimage) return
    if (!filteredBioimageModels.length) return
    if (!selectedFilteredBioimageModel) {
      setBioimageModelId(filteredBioimageModels[0].id)
    }
  }, [filteredBioimageModels, isBioimage, selectedFilteredBioimageModel])

  useEffect(() => {
    if (!selectedSpatialShape.length || blocksizeEdited) return
    setBlocksizeZ(suggestedBlocksize.z)
    setBlocksizeY(suggestedBlocksize.y)
    setBlocksizeX(suggestedBlocksize.x)
  }, [blocksizeEdited, selectedSpatialShape, suggestedBlocksize])

  useEffect(() => {
    if (!inputPath) return
    const suggested = inputPath.endsWith('.zarr')
      ? inputPath.replace(/\.zarr$/i, '_cellpose.zarr')
      : `${inputPath}_cellpose.zarr`
    setOutputPath(prev => (prev === 'output.zarr' || !prev ? suggested : prev))
  }, [inputPath])

  useEffect(() => {
    if (!processing) return undefined
    const interval = setInterval(() => {
      onPollStatus()
    }, 1200)
    return () => clearInterval(interval)
  }, [processing, onPollStatus])

  const handlePresetChange = (value) => {
    setModelPreset(value)
    if (value) {
      setModelName(value)
    }
  }

  const cacheSelectedBioimageModel = async () => {
    if (!selectedBioimageModel) return
    onStatusChange(`Caching BioImage.IO model ${selectedBioimageModel.id}...`)
    try {
      const res = await fetch('/api/cache-bioimage-model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: selectedBioimageModel.id,
          rdf_source: selectedBioimageModel.rdf_source,
        }),
      })
      const data = await res.json()
      if (data.error) {
        onStatusChange(`Error: ${data.error}`)
        return
      }
      const modelsRes = await fetch('/api/bioimage-models')
      const modelsData = await modelsRes.json()
      setBioimageModels(modelsData.models || [])
      onStatusChange(`Cached BioImage.IO model ${selectedBioimageModel.id}.`)
    } catch (e) {
      onStatusChange(`Error: ${e.message}`)
    }
  }

  const applySuggestedBlocksize = () => {
    setBlocksizeZ(suggestedBlocksize.z)
    setBlocksizeY(suggestedBlocksize.y)
    setBlocksizeX(suggestedBlocksize.x)
    setBlocksizeEdited(false)
  }

  const runProcessing = async () => {
    if (!isBioimage && !modelName.trim()) {
      onStatusChange('Enter a Cellpose model name or path.')
      return
    }
    if (isBioimage && !selectedBioimageModel) {
      onStatusChange('Select a BioImage.IO model.')
      return
    }
    if (isBioimage && bioimageSaveMask && !bioimageThreshold.trim()) {
      onStatusChange('Enter a BioImage.IO threshold or disable mask export.')
      return
    }

    onStatusChange(`Starting ${isBioimage ? 'BioImage.IO' : 'Cellpose'} processing...`)
    try {
      const payload = isBioimage
        ? {
            model_family: 'bioimageio',
            model_id: selectedBioimageModel.id,
            rdf_source: selectedBioimageModel.rdf_source,
            resolution_level: resolutionLevel,
            time_index: timeIndex,
            channel_index: channelIndex,
            output_path: outputPath.trim(),
            device,
            region_memory_mb: regionMemoryMb,
            tile_core_size: bioimageTileCoreSize.trim(),
            threshold: bioimageSaveMask ? bioimageThreshold.trim() : '',
            invert_output: bioimageInvertOutput,
            mask_output_path: bioimageSaveMask ? derivedMaskOutputPath : '',
          }
        : {
            model_family: 'cellpose',
            model_name: modelName.trim(),
            resolution_level: resolutionLevel,
            time_index: timeIndex,
            channel_index: channelIndex,
            output_path: outputPath.trim(),
            device,
            volume_mode: volumeMode,
            use_processes: workerModePayload,
            n_workers: nWorkers,
            ncpus,
            threads_per_worker: threadsPerWorker,
            memory_limit: memoryLimit.trim(),
            diameter,
            flow_threshold: flowThreshold.trim(),
            cellprob_threshold: cellprobThreshold.trim(),
            blocksize_z: blocksizeZ,
            blocksize_y: blocksizeY,
            blocksize_x: blocksizeX,
          }

      const res = await fetch('/api/run-processing', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const data = await res.json()
      if (data.error) {
        onStatusChange(`Error: ${data.error}`)
        return
      }
      onStatusChange(`${isBioimage ? 'BioImage.IO' : 'Cellpose'} job started...`)
      onPollStatus()
    } catch (e) {
      onStatusChange(`Error: ${e.message}`)
    }
  }

  const stopProcessing = async () => {
    try {
      await fetch('/api/stop-processing', { method: 'POST' })
      onStatusChange('Stop requested. If Cellpose is already running, it may stop only after the current stage.')
    } catch (e) {
      onStatusChange(`Error: ${e.message}`)
    }
  }

  return (
    <div className="panel-section processing-panel">
      <h3>Processing</h3>

      <div className="processing-card">
        <label className="field-label">Model Family</label>
        <select
          className="full-width-select"
          value={modelFamily}
          onChange={(e) => setModelFamily(e.target.value)}
          disabled={processing}
        >
          <option value="cellpose">Cellpose</option>
          <option value="bioimageio">BioImage.IO</option>
        </select>
      </div>

      {!isBioimage && (
        <div className="processing-card">
        <label className="field-label">Model Preset</label>
        <select
          className="full-width-select"
          value={modelPreset}
          onChange={(e) => handlePresetChange(e.target.value)}
          disabled={processing}
        >
          {cellposeModels.map(model => (
            <option key={model.id} value={model.id}>{model.name}</option>
          ))}
        </select>

        <label className="field-label">Model Name Or Path</label>
        <input
          className="full-width-input"
          value={modelName}
          onChange={(e) => setModelName(e.target.value)}
          disabled={processing}
          placeholder="cpsam, cyto3, nuclei, or a local pretrained model path"
        />
        <p className="field-help">Use the preset list or enter any Cellpose model name or path accepted by CellposeModel.</p>
        </div>
      )}

      {isBioimage && (
        <div className="processing-card">
          <div className="two-col-grid bioimage-filter-grid">
            <div>
              <label className="field-label">Task</label>
              <select
                className="full-width-select"
                value={bioimageTaskFilter}
                onChange={(e) => setBioimageTaskFilter(e.target.value)}
                disabled={processing}
              >
                <option value="all">All tasks</option>
                {bioimageTaskOptions.map(task => (
                  <option key={task} value={task}>{task}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="field-label">Target</label>
              <select
                className="full-width-select"
                value={bioimageTargetFilter}
                onChange={(e) => setBioimageTargetFilter(e.target.value)}
                disabled={processing}
              >
                <option value="all">All targets</option>
                {bioimageTargetOptions.map(target => (
                  <option key={target} value={target}>{target}</option>
                ))}
              </select>
            </div>
          </div>

          <label className="field-label">BioImage.IO Model</label>
          <select
            className="full-width-select"
            value={bioimageModelId}
            onChange={(e) => setBioimageModelId(e.target.value)}
            disabled={processing}
          >
            {groupedBioimageModels.map(([groupLabel, models]) => (
              <optgroup key={groupLabel} label={groupLabel}>
                {models.map(model => (
                  <option key={model.id} value={model.id}>
                    {model.display_name || model.name || model.id}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          <p className="field-help">Showing {filteredBioimageModels.length} model{filteredBioimageModels.length === 1 ? '' : 's'} from the current task/target filters.</p>
          {selectedBioimageModel && (
            <>
              <p className="field-help bioimage-model-id">ID: {selectedBioimageModel.id}</p>
              <div className="bioimage-tag-row">
                {(selectedBioimageModel.task_labels || []).map(label => (
                  <span key={`task-${label}`} className="bioimage-tag">{label}</span>
                ))}
                {(selectedBioimageModel.target_labels || []).map(label => (
                  <span key={`target-${label}`} className="bioimage-tag bioimage-tag-muted">{label}</span>
                ))}
              </div>
              <p className="field-help">{selectedBioimageModel.description}</p>
              <p className="field-help">
                {selectedBioimageModel.cached ? 'Cached locally.' : 'Remote model; cache recommended for repeat use.'}
              </p>
              <button
                type="button"
                className="secondary-btn"
                onClick={cacheSelectedBioimageModel}
                disabled={processing || selectedBioimageModel.cached}
              >
                {selectedBioimageModel.cached ? 'Model Cached' : 'Cache Selected Model'}
              </button>
            </>
          )}
        </div>
      )}

      <div className="processing-card two-col-grid">
        <div>
          <label className="field-label">Resolution Level</label>
          <select
            className="full-width-select"
            value={resolutionLevel}
            onChange={(e) => setResolutionLevel(e.target.value)}
            disabled={!hasInput || processing}
          >
            {(metadata?.layers || []).map(layer => (
              <option key={layer.path} value={layer.path}>
                {layer.path} ({layer.shape.join(' x ')})
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="field-label">Device</label>
          <select
            className="full-width-select"
            value={device}
            onChange={(e) => setDevice(e.target.value)}
            disabled={processing}
          >
            {availableDevices.map(item => (
              <option key={item} value={item}>{item}</option>
            ))}
          </select>
        </div>

        {hasZ && !isBioimage && (
          <div>
            <label className="field-label">3D Execution</label>
            <select
              className="full-width-select"
              value={volumeMode}
              onChange={(e) => setVolumeMode(e.target.value)}
              disabled={processing}
            >
              <option value="3d">3D volume</option>
              <option value="slice-by-slice">2D slice-by-slice</option>
            </select>
          </div>
        )}

        {hasT && (
          <div>
            <label className="field-label">Time Index</label>
            <input
              type="number"
              className="full-width-input"
              min="0"
              max={Math.max(0, (axisSize.t || 1) - 1)}
              value={timeIndex}
              onChange={(e) => setTimeIndex(Math.max(0, parseInt(e.target.value, 10) || 0))}
              disabled={processing}
            />
          </div>
        )}

        {hasC && (
          <div>
            <label className="field-label">Channel Index</label>
            <input
              type="number"
              className="full-width-input"
              min="0"
              max={Math.max(0, (axisSize.c || 1) - 1)}
              value={channelIndex}
              onChange={(e) => setChannelIndex(Math.max(0, parseInt(e.target.value, 10) || 0))}
              disabled={processing}
            />
          </div>
        )}
      </div>

      {!isBioimage && (
        <div className="processing-card two-col-grid">
        <div>
          <label className="field-label">Workers</label>
          <input
            type="number"
            className="full-width-input"
            min="1"
            value={nWorkers}
            onChange={(e) => setNWorkers(Math.max(1, parseInt(e.target.value, 10) || 1))}
            disabled={processing}
          />
        </div>

        <div>
          <label className="field-label">CPU Cores Per Worker</label>
          <input
            type="number"
            className="full-width-input"
            min="1"
            value={ncpus}
            onChange={(e) => setNCpus(Math.max(1, parseInt(e.target.value, 10) || 1))}
            disabled={processing}
          />
        </div>

        <div>
          <label className="field-label">Worker Mode</label>
          <select
            className="full-width-select"
            value={workerMode}
            onChange={(e) => setWorkerMode(e.target.value)}
            disabled={processing}
          >
            <option value="auto">Auto</option>
            <option value="threads">Threads</option>
            <option value="processes">Processes</option>
          </select>
        </div>

        <div>
          <label className="field-label">Threads Per Worker</label>
          <input
            type="number"
            className="full-width-input"
            min="1"
            value={threadsPerWorker}
            onChange={(e) => setThreadsPerWorker(Math.max(1, parseInt(e.target.value, 10) || 1))}
            disabled={processing}
          />
        </div>

        <div>
          <label className="field-label">Memory Limit Per Worker</label>
          <input
            className="full-width-input"
            value={memoryLimit}
            onChange={(e) => setMemoryLimit(e.target.value)}
            disabled={processing}
            placeholder="16GB"
          />
        </div>
        </div>
      )}

      {isBioimage && (
        <div className="processing-card">
          <label className="field-label">Region Memory Budget (MB)</label>
          <input
            type="number"
            className="full-width-input"
            min="32"
            step="32"
            value={regionMemoryMb}
            onChange={(e) => setRegionMemoryMb(Math.max(32, parseInt(e.target.value, 10) || 32))}
            disabled={processing}
          />
          <p className="field-help">Controls BioImage.IO blocking size. Most supported models use BioImage.IO internal blocking, but some fixed-size v0.5 models still need an external stitched fallback in the current runtime.</p>

          <div>
            <div>
              <label className="field-label">Manual Core Size</label>
              <input
                className="full-width-input"
                value={bioimageTileCoreSize}
                onChange={(e) => setBioimageTileCoreSize(e.target.value)}
                disabled={processing}
                placeholder="Optional"
              />
            </div>
          </div>

          <p className="field-help">If a fixed-size model uses the external stitched fallback path, halo is derived automatically from the fixed tile size and the core size you enter here. Leave this empty to use the default core size.</p>

          <div className="two-col-grid bioimage-threshold-grid">
            <div>
              <label className="field-label">Mask Threshold</label>
              <input
                className="full-width-input"
                value={bioimageThreshold}
                onChange={(e) => setBioimageThreshold(e.target.value)}
                disabled={processing || !bioimageSaveMask}
                placeholder="0.5"
              />
            </div>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={bioimageSaveMask}
                onChange={(e) => setBioimageSaveMask(e.target.checked)}
                disabled={processing}
              />
              <span>Write thresholded mask OME-Zarr</span>
            </label>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={bioimageInvertOutput}
                onChange={(e) => setBioimageInvertOutput(e.target.checked)}
                disabled={processing || !bioimageSaveMask}
              />
              <span>Invert probability map before thresholding</span>
            </label>
          </div>

          <p className="field-help">The main output path stores the raw BioImage.IO probability map. When mask export is enabled, a sibling binary OME-Zarr is written to {derivedMaskOutputPath || '...'}.</p>
        </div>
      )}

      {!isBioimage && (
        <div className="processing-card two-col-grid">
        <div>
          <label className="field-label">Diameter</label>
          <input
            type="number"
            className="full-width-input"
            min="1"
            step="1"
            value={diameter}
            onChange={(e) => setDiameter(Math.max(1, parseFloat(e.target.value) || 1))}
            disabled={processing}
          />
        </div>

        <div>
          <label className="field-label">Flow Threshold</label>
          <input
            className="full-width-input"
            value={flowThreshold}
            onChange={(e) => setFlowThreshold(e.target.value)}
            disabled={processing}
            placeholder="Optional"
          />
        </div>

        <div>
          <label className="field-label">Cellprob Threshold</label>
          <input
            className="full-width-input"
            value={cellprobThreshold}
            onChange={(e) => setCellprobThreshold(e.target.value)}
            disabled={processing}
            placeholder="Optional"
          />
        </div>

        <div className="hint-tile">
          <span className="hint-title">Overlap</span>
          <span className="hint-value">Auto = {overlapHint}px</span>
          <span className="hint-note">Cellpose Distributed derives overlap from diameter x 2.</span>
        </div>

        <div className="hint-tile execution-tile">
          <span className="hint-title">Execution Path</span>
          <span className="hint-value">{executionPathLabel}</span>
          <span className="hint-note">{executionPathNote}</span>
        </div>

        <div className="hint-tile execution-tile">
          <span className="hint-title">Model Loading</span>
          <span className="hint-value">Worker cache enabled</span>
          <span className="hint-note">Each worker reuses its Cellpose model instead of rebuilding it per block.</span>
        </div>
        </div>
      )}

      {isBioimage && (
        <div className="processing-card">
          <div className="hint-tile execution-tile">
            <span className="hint-title">BioImage.IO Scope</span>
            <span className="hint-value">2D PyTorch 0.5+</span>
            <span className="hint-note">3D inputs are handled slice-by-slice through the BioImage.IO engine when the selected model is 2D.</span>
          </div>
        </div>
      )}

      {!isBioimage && (
        <div className="processing-card two-col-grid">
        {hasZ && (
          <div>
            <label className="field-label">Blocksize Z</label>
            <input
              type="number"
              className="full-width-input"
              min="1"
              value={blocksizeZ}
              onChange={(e) => {
                setBlocksizeEdited(true)
                setBlocksizeZ(Math.max(1, parseInt(e.target.value, 10) || 1))
              }}
              disabled={processing}
            />
          </div>
        )}

        <div>
          <label className="field-label">Blocksize Y</label>
          <input
            type="number"
            className="full-width-input"
            min="1"
            value={blocksizeY}
            onChange={(e) => {
              setBlocksizeEdited(true)
              setBlocksizeY(Math.max(1, parseInt(e.target.value, 10) || 1))
            }}
            disabled={processing}
          />
        </div>

        <div>
          <label className="field-label">Blocksize X</label>
          <input
            type="number"
            className="full-width-input"
            min="1"
            value={blocksizeX}
            onChange={(e) => {
              setBlocksizeEdited(true)
              setBlocksizeX(Math.max(1, parseInt(e.target.value, 10) || 1))
            }}
            disabled={processing}
          />
        </div>
        </div>
      )}

      {!isBioimage && (
        <div className="processing-card blocksize-card">
        <div className="blocksize-card-header">
          <div>
            <label className="field-label">Suggested Blocksize</label>
            <p className="field-help blocksize-help">
              {keptAxes === 'zyx'
                ? `Suggested ${suggestedBlocksize.z} x ${suggestedBlocksize.y} x ${suggestedBlocksize.x} for this volume.`
                : `Suggested ${suggestedBlocksize.y} x ${suggestedBlocksize.x} for this image.`}
            </p>
          </div>
          <button type="button" className="secondary-btn" onClick={applySuggestedBlocksize} disabled={processing}>
            Use Suggested
          </button>
        </div>
        {singleVolumeWarning && (
          <p className="blocksize-warning">
            Current blocksize collapses to the full 3D volume ({effectiveBlocksize.join(' x ')}), so Cellpose runs one large block.
          </p>
        )}
        </div>
      )}

      {cpu3DWarning && !isBioimage && (
        <div className="processing-card performance-warning-card">
          <p className="performance-warning-title">3D Cellpose on CPU is not a practical default.</p>
          <p className="performance-warning-body">
            This setup runs the full 3D `cpsam` network on the CPU and will be very slow even for small volumes.
            Switch the device to CUDA if it is available on this machine.
          </p>
        </div>
      )}

      <div className="processing-card">
        <label className="field-label">Output OME-Zarr Path</label>
        <input
          className="full-width-input"
          value={outputPath}
          onChange={(e) => setOutputPath(e.target.value)}
          disabled={processing}
          placeholder="C:\\path\\to\\labels.zarr"
        />
      </div>

      <button
        className="run-btn"
        onClick={runProcessing}
        disabled={!hasInput || processing || (isBioimage ? !selectedBioimageModel : !modelName.trim())}
      >
        {isBioimage ? 'Run BioImage.IO' : 'Run Cellpose Distributed'}
      </button>

      {processing && (
        <button className="run-btn kill-btn" onClick={stopProcessing}>
          Stop
        </button>
      )}

      <div className="proc-progress-container">
        <div className="proc-progress-bar" style={{ width: `${progress}%` }}></div>
        <div className="proc-progress-text">{progress}%</div>
      </div>
      <p className="proc-status">{statusMessage}</p>
    </div>
  )
}

export default ProcessingPanel
