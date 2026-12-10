/** Implemented FastAPI routes. Keep path changes isolated to this file. */
export const endpoints = {
  project: '/',
  health: '/api/v1/health',
  datasets: '/api/v1/datasets',
  engines: '/api/v1/engines',
  engine: (engineId: string | number) => `/api/v1/engines/${encodeURIComponent(engineId)}`,
  sensorReadings: '/api/v1/sensor-readings',
  datasetPreview: '/api/v1/datasets/preview',
  validateDataset: '/api/v1/datasets/validate',
} as const

/** Planned routes are declarations only. UI probes them only on the relevant page. */
export const plannedEndpoints = {
  tftExplainability: "/api/v1/tft/explainability",
  tftTraining: "/api/v1/tft/training",
  tftConfig: "/api/v1/tft/config",
  capabilities: '/api/v1/capabilities',
  config: '/api/v1/config',
  status: '/api/v1/status',
  preprocessing: '/api/v1/preprocessing',
  preprocessingConfig: '/api/v1/preprocessing/config',
  diffusion: '/api/v1/diffusion',
  diffusionConfig: '/api/v1/diffusion/config',
  routing: '/api/v1/routing',
  routingConfig: '/api/v1/routing/config',
  models: '/api/v1/models',
  modelVersions: '/api/v1/models/versions',
  predict: '/api/v1/predict',
  predictBatch: '/api/v1/predict/batch',
  metrics: '/api/v1/metrics',
  maintenance: '/api/v1/maintenance',
  uploadDataset: '/api/v1/datasets/upload',
} as const
