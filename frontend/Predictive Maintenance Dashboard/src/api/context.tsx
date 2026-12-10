import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { createApiClient, type ApiClient, ApiError } from './client'
import { plannedEndpoints } from './endpoints'
import type { CapabilitiesResponse, ConnectionStatus, DatasetInfo, DatasetSplit, HealthResponse } from './types'

const DEFAULT_API_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
const STORAGE_KEY = 'prognos-api-url'

interface ApiContextValue {
  api: ApiClient
  baseUrl: string
  setBaseUrl: (url: string) => void
  connectionStatus: ConnectionStatus
  health: HealthResponse | null
  connectionError: string
  lastConnectedAt: Date | null
  testConnection: () => Promise<boolean>
  datasets: DatasetInfo[]
  datasetsLoading: boolean
  datasetsError: string
  refreshDatasets: () => Promise<void>
  selectedDatasetId: string
  setSelectedDatasetId: (id: string) => void
  split: DatasetSplit
  setSplit: (split: DatasetSplit) => void
  selectedEngineId: string
  setSelectedEngineId: (id: string) => void
  capabilities: CapabilitiesResponse | null
  monitorInterval: number
  setMonitorInterval: (milliseconds: number) => void
  refreshVersion: number
  refreshAll: () => void
}

const ApiContext = createContext<ApiContextValue | null>(null)

export function ApiProvider({ children }: { children: React.ReactNode }) {
  const [baseUrl, setBaseUrlState] = useState(() => localStorage.getItem(STORAGE_KEY) || DEFAULT_API_URL)
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('connecting')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [connectionError, setConnectionError] = useState('')
  const [lastConnectedAt, setLastConnectedAt] = useState<Date | null>(null)
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  const [datasetsLoading, setDatasetsLoading] = useState(false)
  const [datasetsError, setDatasetsError] = useState('')
  const [selectedDatasetId, setSelectedDatasetIdState] = useState('')
  const [split, setSplit] = useState<DatasetSplit>('test')
  const [selectedEngineId, setSelectedEngineId] = useState('')
  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(null)
  const [monitorInterval, setMonitorInterval] = useState(30000)
  const [refreshVersion, setRefreshVersion] = useState(0)
  const api = useMemo(() => createApiClient(baseUrl), [baseUrl])
  const datasetRequest = useRef(0)

  const setBaseUrl = (url: string) => {
    const cleaned = url.trim().replace(/\/+$/, '')
    localStorage.setItem(STORAGE_KEY, cleaned)
    setBaseUrlState(cleaned)
    setSelectedDatasetIdState('')
    setSelectedEngineId('')
    setDatasets([])
    setConnectionStatus('connecting')
  }

  const testConnection = useCallback(async () => {
    setConnectionStatus('connecting')
    setConnectionError('')
    try {
      const response = await api.getHealth()
      setHealth(response)
      setConnectionStatus('connected')
      setLastConnectedAt(new Date())
      return true
    } catch (error) {
      setHealth(null)
      setConnectionStatus('disconnected')
      setConnectionError(error instanceof ApiError ? error.message : 'Connection failed.')
      return false
    }
  }, [api])

  const refreshDatasets = useCallback(async () => {
    const requestId = ++datasetRequest.current
    setDatasetsLoading(true)
    setDatasetsError('')
    try {
      const response = await api.getDatasets()
      if (requestId !== datasetRequest.current) return
      const next = Array.isArray(response.datasets) ? response.datasets : []
      setDatasets(next)
      setSelectedDatasetIdState((current) => {
  const ids = next.map((dataset) =>
    String(dataset.dataset_id ?? dataset.id ?? '')
  )

  return ids.includes(current)
    ? current
    : (ids[0] ?? '')
})
    } catch (error) {
      if (requestId !== datasetRequest.current) return
      setDatasets([])
      setDatasetsError(error instanceof ApiError ? error.message : 'Datasets could not be loaded.')
    } finally {
      if (requestId === datasetRequest.current) setDatasetsLoading(false)
    }
  }, [api])

  const refreshAll = () => setRefreshVersion((value) => value + 1)
  const setSelectedDatasetId = (id: string) => {
    setSelectedDatasetIdState(id)
    setSelectedEngineId('')
  }

 // Refresh connection status and datasets independently.
useEffect(() => {
  void testConnection()
  void refreshDatasets()
}, [testConnection, refreshDatasets, refreshVersion])

  useEffect(() => {
    const controller = new AbortController()
    api.getOptional<CapabilitiesResponse>(plannedEndpoints.capabilities, controller.signal)
      .then(setCapabilities)
      .catch((error) => { if (!(error instanceof ApiError && error.status === 404)) setCapabilities(null) })
    return () => controller.abort()
  }, [api, refreshVersion])

  useEffect(() => {
    if (!monitorInterval) return
    const timer = window.setInterval(testConnection, monitorInterval)
    return () => window.clearInterval(timer)
  }, [monitorInterval, testConnection])

  return <ApiContext.Provider value={{
    api, baseUrl, setBaseUrl, connectionStatus, health, connectionError, lastConnectedAt, testConnection,
    datasets, datasetsLoading, datasetsError, refreshDatasets, selectedDatasetId, setSelectedDatasetId,
    split, setSplit, selectedEngineId, setSelectedEngineId, capabilities, monitorInterval,
    setMonitorInterval, refreshVersion, refreshAll,
  }}>{children}</ApiContext.Provider>
}

export function useApi() {
  const context = useContext(ApiContext)
  if (!context) throw new Error('useApi must be used within ApiProvider')
  return context
}

export function datasetId(dataset?: DatasetInfo) {
  return String(dataset?.dataset_id ?? dataset?.id ?? '')
}

export function datasetName(dataset?: DatasetInfo) {
  const value = dataset?.dataset_name ?? dataset?.name ?? datasetId(dataset)
  return String(value || 'Unnamed dataset')
}
