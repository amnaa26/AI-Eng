import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError, getJob, JobStatus } from '../api';

export interface UseJobResult {
  job: JobStatus | null;
  error: string | null;
  isPolling: boolean;
  elapsedSeconds: number;
  retry: () => void;
}

const POLL_INTERVAL_MS = 1000;

/**
 * Polls GET /api/jobs/{jobId} every 1 second until the job reaches "done" or "error".
 * Handles AbortController cleanup and tracks an accurate running timer.
 */
export function useJob(jobId: string | null): UseJobResult {
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isPolling, setIsPolling] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [retryToken, setRetryToken] = useState(0);

  const startedAtRef = useRef<number | null>(null);

  const retry = useCallback(() => {
    setError(null);
    setRetryToken((n) => n + 1);
  }, []);

  useEffect(() => {
    if (!jobId) {
      setJob(null);
      setError(null);
      setIsPolling(false);
      setElapsedSeconds(0);
      startedAtRef.current = null;
      return;
    }

    let cancelled = false;
    let pollTimeout: number | undefined;
    let controller = new AbortController();

    startedAtRef.current = Date.now();
    setJob(null);
    setError(null);
    setIsPolling(true);
    setElapsedSeconds(0);

    const timerInterval = window.setInterval(() => {
      if (startedAtRef.current !== null) {
        setElapsedSeconds((Date.now() - startedAtRef.current) / 1000);
      }
    }, 100);

    const stopTimer = () => {
      window.clearInterval(timerInterval);
    };

    const pollOnce = async () => {
      controller = new AbortController();
      try {
        const data = await getJob(jobId, controller.signal);
        if (cancelled) return;

        setJob(data);
        setError(data.status === 'error' ? data.error ?? 'The diagnostic job failed.' : null);

        if (data.status === 'done' || data.status === 'error') {
          setIsPolling(false);
          stopTimer();
          if (startedAtRef.current !== null) {
            setElapsedSeconds((Date.now() - startedAtRef.current) / 1000);
          }
          return;
        }

        pollTimeout = window.setTimeout(pollOnce, POLL_INTERVAL_MS);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;

        const message =
          err instanceof ApiError
            ? err.message
            : 'Unable to fetch job status. Please retry.';
        setError(message);
        setIsPolling(false);
        stopTimer();
      }
    };

    pollOnce();

    return () => {
      cancelled = true;
      controller.abort();
      if (pollTimeout !== undefined) {
        window.clearTimeout(pollTimeout);
      }
      stopTimer();
    };
  }, [jobId, retryToken]);

  return { job, error, isPolling, elapsedSeconds, retry };
}
