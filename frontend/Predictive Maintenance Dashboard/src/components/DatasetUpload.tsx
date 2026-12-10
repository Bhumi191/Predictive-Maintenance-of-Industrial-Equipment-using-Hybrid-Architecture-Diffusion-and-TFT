import { useState } from 'react'
import { useApi } from '../api/context'

export default function DatasetUpload() {
  const {
    baseUrl,
    refreshDatasets,
    setSelectedDatasetId,
    refreshAll
  } = useApi()

  const [datasetId, setDatasetId] = useState('')
  const [trainFile, setTrainFile] = useState<File | null>(null)
  const [testFile, setTestFile] = useState<File | null>(null)
  const [rulFile, setRulFile] = useState<File | null>(null)

  const [loading, setLoading] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  // Send all dataset files to FastAPI.
  async function uploadDataset() {
    if (!datasetId.trim() || !trainFile || !testFile || !rulFile) {
      setError('Enter a dataset ID and select all three files.')
      return
    }

    setLoading(true)
    setError('')
    setMessage('')

    try {
      const form = new FormData()

      form.append('dataset_id', datasetId)
      form.append('train_file', trainFile)
      form.append('test_file', testFile)
      form.append('rul_file', rulFile)

      const response = await fetch(
        `${baseUrl.replace(/\/+$/, '')}/api/v1/datasets/upload`,
        {
          method: 'POST',
          body: form
        }
      )

      const result = await response.json()

      if (!response.ok) {
        throw new Error(
          typeof result.detail === 'string'
            ? result.detail
            : JSON.stringify(result.detail ?? 'Upload failed')
        )
      }

      setMessage(result.message)

      await refreshDatasets()

      setSelectedDatasetId(result.dataset_id)

      refreshAll()

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Upload failed'
      )

    } finally {
      setLoading(false)
    }
  }

  const fields = [
    {
      label: 'Training data',
      setter: setTrainFile
    },
    {
      label: 'Testing data',
      setter: setTestFile
    },
    {
      label: 'Actual RUL labels',
      setter: setRulFile
    }
  ]

  return (
    <section className="space-y-5 rounded-2xl border
      border-slate-200 bg-white p-5">

      <div>
        <h2 className="text-lg font-bold text-slate-800">
          Add new dataset
        </h2>

        <p className="mt-1 text-sm text-slate-500">
          Validate and permanently save a C-MAPSS-format dataset.
        </p>
      </div>

      <div>
        <label className="text-sm font-semibold text-slate-700">
          Dataset ID
        </label>

        <input
          value={datasetId}
          disabled={loading}
          onChange={(e) =>
            setDatasetId(e.target.value.toUpperCase())
          }
          placeholder="Enter a new ID, e.g. FD005"
          className="mt-2 w-full rounded-xl border
            border-slate-200 p-3 text-sm"
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-3">

        {fields.map(({ label, setter }) => (
          <div
            key={label}
            className="space-y-3 rounded-xl border
              border-slate-200 p-4"
          >
            <label className="text-sm font-bold text-slate-700">
              {label}
            </label>

            <input
              type="file"
              accept=".txt"
              disabled={loading}
              onChange={(e) =>
                setter(e.target.files?.[0] ?? null)
              }
              className="block w-full text-xs"
            />

            <p className="text-xs text-slate-400">
              TXT format · Maximum 20 MB
            </p>

          </div>
        ))}

      </div>

      <button
        onClick={uploadDataset}
        disabled={
          loading ||
          !datasetId.trim() ||
          !trainFile ||
          !testFile ||
          !rulFile
        }
        className="rounded-xl bg-[#153d5d] px-5 py-3
          text-sm font-bold text-white
          disabled:opacity-40"
      >
        {loading
          ? 'Validating and saving...'
          : 'Validate and save dataset'}
      </button>

      {message && (
        <div className="rounded-xl bg-teal-50 p-4
          text-sm text-teal-800">
          {message}
        </div>
      )}

      {error && (
        <div className="rounded-xl bg-red-50 p-4
          text-sm text-red-700">
          {error}
        </div>
      )}

      <p className="text-xs text-slate-500">
        Uploaded datasets become available for exploration.
        ML outputs remain unavailable until the dataset
        has been processed.
      </p>

    </section>
  )
}