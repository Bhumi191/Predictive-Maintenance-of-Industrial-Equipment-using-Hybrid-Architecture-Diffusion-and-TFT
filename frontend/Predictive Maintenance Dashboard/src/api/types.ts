export type UnknownRecord = Record<string, unknown>
export type DatasetSplit = 'train' | 'test'

export interface ProjectInfo extends UnknownRecord {
  project_name?: string
  name?: string
  ml_architecture?: string
  architecture?: string
  message?: string
}

export interface HealthResponse extends UnknownRecord {
  status?: string
  api_version?: string
}

export interface DatasetInfo extends UnknownRecord {
  dataset_id?: string
  id?: string
  dataset_name?: string
  name?: string
  description?: string
  equipment_type?: string
  training_info?: unknown
  testing_info?: unknown
  total_records?: number
  total_engines?: number
  total_columns?: number
  total_sensors?: number
  sensor_names?: string[]
  processed_data_available?: boolean
  actual_rul_file_available?: boolean
  source?: string
  source_url?: string
}

export interface DatasetsResponse extends UnknownRecord {
  total_datasets?: number
  datasets?: DatasetInfo[]
}

export interface EngineSummary extends UnknownRecord {
  engine_id?: string | number
  engine_name?: string
  unique_id?: string
  total_records?: number
  first_cycle?: number
  latest_cycle?: number
  predicted_rul?: number | null
  actual_rul?: number | null
  health_status?: string | null
  total_sensors?: number
  sensor_names?: string[]
}

export interface EnginesResponse extends UnknownRecord {
  dataset_id?: string
  split?: string
  total_engines?: number
  engines?: EngineSummary[]
}

export interface EngineDetails extends EngineSummary {
  dataset_id?: string
  split?: string
  recorded_operating_cycles?: number
  latest_sensor_readings?: UnknownRecord
  operating_settings?: UnknownRecord
  sensor_history?: UnknownRecord[] | UnknownRecord
  complete_sensor_history?: UnknownRecord[] | UnknownRecord
  maintenance_priority?: string
}

export interface SensorStatistics extends UnknownRecord {
  minimum_reading?: number | UnknownRecord
  maximum_reading?: number | UnknownRecord
  average_reading?: number | UnknownRecord
  standard_deviation?: number | UnknownRecord
  latest_reading?: number | UnknownRecord
}

export interface SensorReadingsResponse extends SensorStatistics {
  available_sensors?: string[]
  selected_sensors?: string[]
  total_records?: number
  start_cycle?: number
  end_cycle?: number
  readings?: UnknownRecord[]
  records?: UnknownRecord[]
  sensor_readings?: UnknownRecord[]
  statistics?: UnknownRecord
}

export interface DatasetPreviewResponse extends UnknownRecord {
  original_records?: number
  filtered_records?: number
  total_columns?: number
  available_columns?: string[]
  selected_columns?: string[]
  available_engines?: Array<string | number>
  page?: number
  page_size?: number
  total_pages?: number
  has_next?: boolean
  has_previous?: boolean
  records?: UnknownRecord[]
}

export interface ValidationResponse extends UnknownRecord {
  valid?: boolean
  is_valid?: boolean
  message?: string
  errors?: unknown[]
  warnings?: unknown[]
  statistics?: UnknownRecord
}

export interface CapabilitiesResponse extends UnknownRecord {
  features?: UnknownRecord
  supported_upload_formats?: string[]
  available_models?: unknown[]
  available_metrics?: unknown[]
}

export type ConnectionStatus = 'connected' | 'connecting' | 'disconnected'
