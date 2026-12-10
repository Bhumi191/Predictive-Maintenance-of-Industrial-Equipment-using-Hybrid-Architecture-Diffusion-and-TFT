import { endpoints } from './endpoints'
import type {
  DatasetPreviewResponse, DatasetsResponse, DatasetSplit, EngineDetails, EnginesResponse,
  HealthResponse, ProjectInfo, SensorReadingsResponse, UnknownRecord, ValidationResponse,
} from './types'

export class ApiError extends Error {
  constructor(
    message: string,
    public status?: number,
    public details?: unknown,
    public code: 'network' | 'cors' | 'http' | 'parse' = 'http',
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

function cleanBaseUrl(url: string) {
  return url.trim().replace(/\/+$/, '')
}

export function createApiClient(baseUrl: string) {
  const base = cleanBaseUrl(baseUrl)

  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    let response: Response
    try {
      response = await fetch(`${base}${path}`, {
        ...init,
        headers: init.body instanceof FormData ? init.headers : { Accept: 'application/json', ...init.headers },
      })
    } catch (error) {
      throw new ApiError(
        'The backend could not be reached. Check that FastAPI is running, the URL is correct, and CORS allows this frontend origin.',
        undefined,
        error,
        'network',
      )
    }
    const contentType = response.headers.get('content-type') ?? ''
    const body = contentType.includes('application/json')
      ? await response.json().catch(() => undefined)
      : await response.text().catch(() => undefined)
    if (!response.ok) {
      const detail = typeof body === 'object' && body && 'detail' in body ? (body as { detail?: unknown }).detail : body
      const messages: Record<number, string> = {
        400: 'The request was not accepted. Check the selected values.',
        404: 'This backend feature is not available yet.',
        413: 'The uploaded file exceeds the backend size limit.',
        422: 'The backend could not validate the supplied values or file.',
        500: 'The backend encountered an internal error.',
      }
      throw new ApiError(messages[response.status] ?? `Request failed with HTTP ${response.status}.`, response.status, detail)
    }
    return body as T
  }

  const query = (params: Record<string, string | number | boolean | null | undefined>) => {
    const search = new URLSearchParams()
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== '') search.set(key, String(value))
    })
    return search.toString() ? `?${search}` : ''
  }

  return {
    request,
    getProject: (signal?: AbortSignal) => request<ProjectInfo>(endpoints.project, { signal }),
    getHealth: (signal?: AbortSignal) => request<HealthResponse>(endpoints.health, { signal }),
    getDatasets: (signal?: AbortSignal) => request<DatasetsResponse>(endpoints.datasets, { signal }),
    getEngines: (datasetId: string, split: DatasetSplit, signal?: AbortSignal) =>
      request<EnginesResponse>(`${endpoints.engines}${query({ dataset_id: datasetId, split })}`, { signal }),
    getEngine: (engineId: string | number, datasetId: string, split: DatasetSplit, signal?: AbortSignal) =>
      request<EngineDetails>(`${endpoints.engine(engineId)}${query({ dataset_id: datasetId, split })}`, { signal }),
    getSensorReadings: (params: {
      datasetId: string; engineId: string | number; split: DatasetSplit; sensors: string[];
      startCycle?: number; endCycle?: number; signal?: AbortSignal
    }) => request<SensorReadingsResponse>(`${endpoints.sensorReadings}${query({
      dataset_id: params.datasetId, engine_id: params.engineId, split: params.split,
      sensor: params.sensors.length ? params.sensors.join(',') : 'all',
      start_cycle: params.startCycle, end_cycle: params.endCycle,
    })}`, { signal: params.signal }),
    getDatasetPreview: (params: {
      datasetId: string; split: DatasetSplit; page: number; pageSize: number; columns?: string[];
      engineId?: string | number; startCycle?: number; endCycle?: number; signal?: AbortSignal
    }) => request<DatasetPreviewResponse>(`${endpoints.datasetPreview}${query({
      dataset_id: params.datasetId, split: params.split, page: params.page, page_size: params.pageSize,
      columns: params.columns?.length ? params.columns.join(',') : 'all', engine_id: params.engineId,
      start_cycle: params.startCycle, end_cycle: params.endCycle,
    })}`, { signal: params.signal }),
    validateDataset: (file: File, fileType: 'train' | 'test' | 'rul', signal?: AbortSignal) => {
      const form = new FormData()
      form.append('file', file)
      return request<ValidationResponse>(`${endpoints.validateDataset}${query({ file_type: fileType })}`, {
        method: 'POST', body: form, signal,
      })
    },
    getOptional: <T extends UnknownRecord>(path: string, signal?: AbortSignal) => request<T>(path, { signal }),
  }
}

export type ApiClient = ReturnType<typeof createApiClient>
