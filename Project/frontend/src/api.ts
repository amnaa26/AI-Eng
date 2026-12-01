/**
 * Typed API client for SFM-Triage.
 * Types mirror src/sfm_triage/schemas.py and API_CONTRACT.md.
 */
import * as mockApi from './mockApi';

export type Verdict = 'good' | 'borderline' | 'failing';
export type Cause = 'none' | 'blur' | 'dark' | 'low_overlap' | 'duplicates' | 'other';
export type StepStatus = 'done' | 'running' | 'pending' | 'skipped' | 'error';
export type JobState = 'queued' | 'running' | 'done' | 'error';

export interface ImageStat {
  name: string;
  blur: number; // variance of Laplacian, low = blurry
  brightness: number; // mean grey level 0-255
  best_matches: number; // good feature matches with its best-matching other image
}

export interface QualityReport {
  n_images: number;
  blur_median: number;
  blur_low_fraction: number;
  brightness_median: number;
  dark_fraction: number;
  near_duplicate_pairs: number;
  overlap_median: number;
  isolated_images: string[];
  blurry_images: string[];
  dark_images: string[];
  per_image: ImageStat[];
}

export interface ReconResult {
  status: 'ok' | 'no_model' | 'error';
  registered: number;
  total: number;
  registered_fraction: number;
  points3D: number;
  mean_reproj_error: number | null;
  seconds: number;
  cached: boolean;
  error: string | null;
  cloud_file?: string | null;
}

export interface CameraPose {
  name: string;
  center: [number, number, number];
}

export interface PointCloud {
  /** Points as [x, y, z, r, g, b] where r, g, b are 0-255 */
  points: [number, number, number, number, number, number][];
  cameras: CameraPose[];
}

export interface Diagnosis {
  verdict: Verdict;
  cause: Cause;
  evidence: string[];
  advice: string;
  retake_images: string[];
  tools_used: string[];
  system: string;
}

export interface SystemInfo {
  id: string;
  label: string;
  available: boolean;
}

export interface DemoInfo {
  id: string;
  label?: string;
  title?: string;
  name?: string;
  description?: string;
  subtitle?: string;
  n_images?: number;
  count?: number;
  expected_verdict?: Verdict;
  verdict?: Verdict;
  cause?: Cause;
  scenario?: MockScenarioId;
  thumbnail?: string;
  images?: { name: string; url: string }[];
}

export interface JobStep {
  id: string;
  label: string;
  status: StepStatus;
  seconds?: number | null;
  summary?: string | null;
}

export interface JobResult {
  quality: QualityReport;
  recon: ReconResult | null;
  diagnosis: Diagnosis;
  total_seconds: number;
  /** Set when an AI system could not run and the rules-only answer is shown instead. */
  note?: string | null;
}

export interface JobStatus {
  job_id: string;
  status: JobState;
  steps: JobStep[];
  result: JobResult | null;
  error: string | null;
}

export interface HealthResponse {
  ok: boolean;
}

export interface CreateJobResponse {
  job_id: string;
}

export type MockScenarioId = 'good' | 'blurry' | 'low_overlap';

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export const API_BASE_URL: string = (
  import.meta.env.VITE_API_URL || 'http://localhost:8000'
).replace(/\/+$/, '');

export const IS_MOCK: boolean = import.meta.env.VITE_MOCK === '1';

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  let payload: unknown = null;
  try {
    payload = await res.json();
  } catch {
    // Non-JSON response body
  }

  if (!res.ok) {
    const errMsg =
      payload &&
      typeof payload === 'object' &&
      'error' in payload &&
      typeof (payload as { error: unknown }).error === 'string'
        ? (payload as { error: string }).error
        : `Request failed with status ${res.status}`;
    throw new ApiError(errMsg, res.status);
  }

  return payload as T;
}

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  if (IS_MOCK) {
    return mockApi.mockGetHealth();
  }
  try {
    const res = await fetch(`${API_BASE_URL}/api/health`, { signal });
    return parseJsonOrThrow<HealthResponse>(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      'Unable to reach the SFM-Triage backend. Verify the server is running or enable VITE_MOCK=1.',
      0
    );
  }
}

export async function getSystems(signal?: AbortSignal): Promise<SystemInfo[]> {
  if (IS_MOCK) {
    return mockApi.mockGetSystems();
  }
  try {
    const res = await fetch(`${API_BASE_URL}/api/systems`, { signal });
    return parseJsonOrThrow<SystemInfo[]>(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      'Could not load diagnostic systems from the backend. Check your connection or run with VITE_MOCK=1.',
      0
    );
  }
}

export interface CreateJobOptions {
  /** Used only in mock mode to guide scenario simulation */
  scenarioHint?: MockScenarioId;
  /** Used only in mock mode when re-running after replacing flagged photos */
  retakenNames?: string[];
  signal?: AbortSignal;
}

export async function createJob(
  files: File[],
  system = 'baseline',
  options?: CreateJobOptions
): Promise<CreateJobResponse> {
  if (IS_MOCK) {
    return mockApi.mockCreateJob(files, system, {
      scenarioHint: options?.scenarioHint,
      retakenNames: options?.retakenNames,
    });
  }

  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file, file.name);
  }
  formData.append('system', system);

  try {
    const res = await fetch(`${API_BASE_URL}/api/jobs`, {
      method: 'POST',
      body: formData,
      signal: options?.signal,
    });
    return parseJsonOrThrow<CreateJobResponse>(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      'Upload failed because the backend could not be reached. Please try again.',
      0
    );
  }
}

export async function getJob(jobId: string, signal?: AbortSignal): Promise<JobStatus> {
  if (IS_MOCK) {
    return mockApi.mockGetJob(jobId);
  }
  try {
    const res = await fetch(`${API_BASE_URL}/api/jobs/${encodeURIComponent(jobId)}`, {
      signal,
    });
    return parseJsonOrThrow<JobStatus>(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Lost connection while checking job progress.', 0);
  }
}

/** Optional Gaussian splat preview of a demo set (prototype, not evaluated). */
export interface SplatInfo {
  available: boolean;
  url?: string;
  format?: string;
  bytes?: number;
  /** viewer position = rotation · (scale · (p − centre)); same upright frame as the point cloud */
  transform?: { centre: number[]; scale: number; rotation: number[][] } | null;
}

/** Never throws: anything but a clear "available" answer means "no splat", so the point cloud stays. */
export async function getDemoSplat(demoId: string, signal?: AbortSignal): Promise<SplatInfo> {
  if (IS_MOCK) return { available: false };
  try {
    const res = await fetch(`${API_BASE_URL}/api/demos/${encodeURIComponent(demoId)}/splat`, { signal });
    if (!res.ok) return { available: false };
    const info = (await res.json()) as SplatInfo;
    if (!info?.available || !info.url) return { available: false };
    return { ...info, url: `${API_BASE_URL}${info.url}` };
  } catch {
    return { available: false };
  }
}

/** URL of a small JPEG preview served by the backend; null in mock mode (no backend). */
export function thumbnailUrl(jobId: string, imageName: string): string | null {
  if (IS_MOCK) return null;
  return `${API_BASE_URL}/api/jobs/${encodeURIComponent(jobId)}/thumb/${encodeURIComponent(imageName)}`;
}

export async function getPointCloud(
  jobId: string,
  signal?: AbortSignal
): Promise<PointCloud | null> {
  if (IS_MOCK) {
    return mockApi.mockGetPointCloud(jobId);
  }
  try {
    const res = await fetch(
      `${API_BASE_URL}/api/jobs/${encodeURIComponent(jobId)}/pointcloud`,
      { signal }
    );
    if (res.status === 404) {
      return null;
    }
    return parseJsonOrThrow<PointCloud>(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Failed to load 3D point cloud data.', 0);
  }
}

export async function getDemos(signal?: AbortSignal): Promise<DemoInfo[]> {
  if (IS_MOCK) {
    return mockApi.mockGetDemos();
  }
  try {
    const res = await fetch(`${API_BASE_URL}/api/demos`, { signal });
    if (res.status === 404) {
      return [];
    }
    return parseJsonOrThrow<DemoInfo[]>(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      'Could not load demo photo sets from the backend.',
      0
    );
  }
}

export async function createDemoJob(
  demoId: string,
  system = 'baseline',
  signal?: AbortSignal
): Promise<CreateJobResponse> {
  if (IS_MOCK) {
    return mockApi.mockCreateDemoJob(demoId, system);
  }
  try {
    const url = `${API_BASE_URL}/api/demos/${encodeURIComponent(demoId)}/jobs?system=${encodeURIComponent(system)}`;
    const res = await fetch(url, {
      method: 'POST',
      signal,
    });
    return parseJsonOrThrow<CreateJobResponse>(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Failed to start demo job. Please try again.', 0);
  }
}
