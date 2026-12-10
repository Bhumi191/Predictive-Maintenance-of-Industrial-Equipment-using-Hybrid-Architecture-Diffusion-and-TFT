import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../api/client'

export function useResource<T>(
  loader: (signal: AbortSignal) => Promise<T>,
  dependencies: unknown[],
  enabled = true,
) {
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(enabled)
  const [error, setError] = useState<ApiError | null>(null)
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null)
  const [nonce, setNonce] = useState(0)
  const requestId = useRef(0)

  const refresh = useCallback(() => setNonce((value) => value + 1), [])

  useEffect(() => {
    if (!enabled) {
      setData(null)
      setLoading(false)
      setError(null)
      return
    }
    const controller = new AbortController()
    const currentRequest = ++requestId.current
    setLoading(true)
    setError(null)
    loader(controller.signal)
      .then((response) => {
        if (currentRequest !== requestId.current) return
        setData(response)
        setUpdatedAt(new Date())
      })
      .catch((reason) => {
        if (controller.signal.aborted || currentRequest !== requestId.current) return
        setData(null)
        setError(reason instanceof ApiError ? reason : new ApiError('The requested data could not be loaded.'))
      })
      .finally(() => {
        if (currentRequest === requestId.current) setLoading(false)
      })
    return () => controller.abort()
    // Dependencies are intentionally supplied by callers as a stable request key.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...dependencies, nonce, enabled])

  return { data, loading, error, updatedAt, refresh }
}
