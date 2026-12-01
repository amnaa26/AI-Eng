import {
  ApiError,
  CameraPose,
  CreateJobResponse,
  DemoInfo,
  Diagnosis,
  HealthResponse,
  ImageStat,
  JobResult,
  JobStatus,
  JobStep,
  MockScenarioId,
  PointCloud,
  QualityReport,
  ReconResult,
  SystemInfo,
} from './api';

interface MockJobRecord {
  id: string;
  createdAt: number;
  fileNames: string[];
  system: string;
  scenario: MockScenarioId;
  retakenNames: Set<string>;
  stepDurationsMs: number[];
  skipRecon: boolean;
  skipReason: string | null;
  result: JobResult;
  pointCloud: PointCloud | null;
}

const mockJobs = new Map<string, MockJobRecord>();
let jobCounter = 100;

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Deterministic pseudo-random generator for reproducible mock stats & point clouds */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashString(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function inferScenario(fileNames: string[], hint?: MockScenarioId): MockScenarioId {
  if (hint) return hint;
  const joined = fileNames.join(' ').toLowerCase();
  if (joined.includes('blur')) return 'blurry';
  if (joined.includes('gap') || joined.includes('isolated') || joined.includes('overlap')) {
    return 'low_overlap';
  }
  return 'good';
}

function generateFakePointCloud(
  fileNames: string[],
  scenario: MockScenarioId,
  retakeSet: Set<string>
): PointCloud {
  const rand = mulberry32(hashString(fileNames.join('|') + scenario));
  const points: [number, number, number, number, number, number][] = [];

  // 1. Stone pedestal (octagonal-ish cylinder) y in [-1.1, -0.35]
  const pedestalPoints = 1100;
  for (let i = 0; i < pedestalPoints; i++) {
    const theta = rand() * Math.PI * 2;
    const isTop = rand() < 0.28;
    let r: number;
    let y: number;
    if (isTop) {
      r = Math.sqrt(rand()) * 0.92;
      y = -0.35 + (rand() - 0.5) * 0.025;
    } else {
      r = 0.88 + (rand() - 0.5) * 0.04;
      y = -1.1 + rand() * 0.75;
    }
    const x = Math.cos(theta) * r;
    const z = Math.sin(theta) * r;
    const shade = 148 + Math.floor((rand() - 0.5) * 34 + (y + 1.1) * 28);
    points.push([
      round2(x),
      round2(y),
      round2(z),
      Math.min(255, Math.max(0, shade)),
      Math.min(255, Math.max(0, shade - 4)),
      Math.min(255, Math.max(0, shade - 10)),
    ]);
  }

  // 2. Sculpted ceramic amphora / vessel on the pedestal: y in [-0.35, 1.25]
  const vesselCount = scenario === 'low_overlap' ? 1900 : 2800;
  for (let i = 0; i < vesselCount; i++) {
    let theta = rand() * Math.PI * 2;
    // For low_overlap, leave a sparser gap on one side of the object
    if (scenario === 'low_overlap' && theta > 1.2 && theta < 2.35 && rand() < 0.72) {
      theta = (theta + Math.PI) % (Math.PI * 2);
    }
    const t = rand(); // 0 at base, 1 at rim
    const y = -0.34 + t * 1.55;
    // Profile curve: narrow foot, wide belly, tapered neck, flared lip
    const profile =
      0.26 +
      0.34 * Math.sin(t * Math.PI * 0.92) +
      0.11 * Math.sin(t * Math.PI * 2.2) +
      (t > 0.84 ? (t - 0.84) * 0.85 : 0);
    const noise = (rand() - 0.5) * (scenario === 'low_overlap' ? 0.045 : 0.022);
    const r = Math.max(0.08, profile + noise);
    const x = Math.cos(theta) * r;
    const z = Math.sin(theta) * r;

    // Terracotta & glazed teal decorative band around the middle
    const isGlazeBand = t > 0.44 && t < 0.62;
    const jitter = (rand() - 0.5) * 26;
    let cr: number;
    let cg: number;
    let cb: number;
    if (isGlazeBand) {
      cr = 38 + jitter;
      cg = 136 + jitter;
      cb = 132 + jitter;
    } else {
      cr = 192 + jitter + Math.cos(theta) * 14;
      cg = 116 + jitter + Math.sin(t * Math.PI) * 14;
      cb = 84 + jitter;
    }

    points.push([
      round2(x),
      round2(y),
      round2(z),
      Math.min(255, Math.max(0, Math.round(cr))),
      Math.min(255, Math.max(0, Math.round(cg))),
      Math.min(255, Math.max(0, Math.round(cb))),
    ]);
  }

  // 3. Subtle ground plane scatter
  for (let i = 0; i < 420; i++) {
    const theta = rand() * Math.PI * 2;
    const r = 0.95 + rand() * 1.45;
    const x = Math.cos(theta) * r;
    const z = Math.sin(theta) * r;
    const y = -1.12 + (rand() - 0.5) * 0.03;
    const g = 112 + Math.floor((rand() - 0.5) * 24);
    points.push([round2(x), round2(y), round2(z), g, g + 2, g + 5]);
  }

  // 4. Camera ring around the object
  const cameras: CameraPose[] = fileNames.map((name, idx) => {
    const frac = idx / Math.max(1, fileNames.length);
    const isProblem = retakeSet.has(name);
    const angle = frac * Math.PI * 2 + (isProblem ? 0.28 : 0);
    const radius = isProblem ? 3.55 : 2.85 + Math.sin(idx * 1.7) * 0.18;
    const height = isProblem ? 0.95 : 0.32 + Math.cos(idx * 1.3) * 0.35;
    return {
      name,
      center: [
        round2(Math.cos(angle) * radius),
        round2(height),
        round2(Math.sin(angle) * radius),
      ],
    };
  });

  return { points, cameras };
}

function buildMockRecord(
  id: string,
  fileNames: string[],
  system: string,
  scenarioInput: MockScenarioId,
  retakenNamesList: string[]
): MockJobRecord {
  const retakenSet = new Set(retakenNamesList);
  const rand = mulberry32(hashString(id + fileNames.join(',') + system));

  // If the user retook flagged photos, upgrade the effective scenario to "good"
  const effectiveScenario: MockScenarioId =
    retakenSet.size > 0 ? 'good' : scenarioInput;

  const perImage: ImageStat[] = [];
  const blurryImages: string[] = [];
  const darkImages: string[] = [];
  const isolatedImages: string[] = [];

  fileNames.forEach((name, idx) => {
    const lower = name.toLowerCase();
    let blur = 185 + rand() * 115;
    let brightness = 128 + rand() * 44;
    let bestMatches = Math.round(78 + rand() * 68);

    if (effectiveScenario === 'blurry') {
      const flaggedBlur =
        lower.includes('blur') ||
        idx === 2 ||
        idx === 4 ||
        idx === 6 ||
        (fileNames.length >= 9 && idx === 8);
      const flaggedDark = lower.includes('dark') || idx === 5;
      if (flaggedBlur) {
        blur = 24 + rand() * 34;
        bestMatches = Math.round(16 + rand() * 22);
      }
      if (flaggedDark) {
        brightness = 28 + rand() * 18;
      }
    } else if (effectiveScenario === 'low_overlap') {
      const flaggedIsolated =
        lower.includes('gap') ||
        lower.includes('isolated') ||
        idx === 3 ||
        idx === 7 ||
        (fileNames.length >= 10 && idx === 9);
      if (flaggedIsolated) {
        bestMatches = Math.round(4 + rand() * 9);
      } else {
        bestMatches = Math.round(42 + rand() * 36);
      }
    }

    blur = round1(blur);
    brightness = round1(brightness);

    if (blur < 75) blurryImages.push(name);
    if (brightness < 55) darkImages.push(name);
    if (bestMatches < 20) isolatedImages.push(name);

    perImage.push({
      name,
      blur,
      brightness,
      best_matches: bestMatches,
    });
  });

  const n = fileNames.length;
  const quality: QualityReport = {
    n_images: n,
    blur_median: round1(median(perImage.map((p) => p.blur))),
    blur_low_fraction: round2(blurryImages.length / Math.max(1, n)),
    brightness_median: round1(median(perImage.map((p) => p.brightness))),
    dark_fraction: round2(darkImages.length / Math.max(1, n)),
    near_duplicate_pairs: effectiveScenario === 'low_overlap' ? 1 : 0,
    overlap_median: round1(median(perImage.map((p) => p.best_matches))),
    isolated_images: isolatedImages,
    blurry_images: blurryImages,
    dark_images: darkImages,
    per_image: perImage,
  };

  const isAgentRecon = system === 'agent_recon';
  let skipRecon = false;
  let skipReason: string | null = null;
  let recon: ReconResult | null = null;
  let diagnosis: Diagnosis;
  let retakeImages: string[] = [];

  if (effectiveScenario === 'good') {
    const reconSeconds = isAgentRecon ? 14.8 : 11.4;
    recon = {
      status: 'ok',
      registered: n,
      total: n,
      registered_fraction: 1.0,
      points3D: 14820 + Math.round(rand() * 1400),
      mean_reproj_error: round2(0.39 + rand() * 0.14),
      seconds: reconSeconds,
      cached: retakenSet.size === 0 && !isAgentRecon,
      error: null,
      cloud_file: `work/${id}/cloud.npz`,
    };
    diagnosis = {
      verdict: 'good',
      cause: 'none',
      evidence: [
        `All ${n} of ${n} images registered cleanly into a single 3D model.`,
        `Median sharpness is ${quality.blur_median} (well above the 75 blur floor) with balanced exposure (${quality.brightness_median}/255).`,
        `Strong feature overlap across neighboring viewpoints (median ${quality.overlap_median} matches/image).`,
        `Sparse reconstruction produced ${recon.points3D.toLocaleString()} 3D points with ${recon.mean_reproj_error} px mean reprojection error.`,
      ],
      advice:
        retakenSet.size > 0
          ? 'Your replacement photos resolved the previous issues. The full set now aligns cleanly and is ready for dense 3D reconstruction.'
          : isAgentRecon
            ? 'This photo set is well-balanced in focus, exposure, and camera spacing. Proceed directly to dense meshing or Gaussian splatting.'
            : 'All quality checks and sparse reconstruction succeeded. This photo set is ready for 3D reconstruction.',
      retake_images: [],
      tools_used: isAgentRecon
        ? ['quality_check', 'run_reconstruction', 'llm_diagnosis']
        : ['quality_check', 'run_reconstruction', 'rule_engine'],
      system,
    };
  } else if (effectiveScenario === 'blurry') {
    retakeImages = Array.from(new Set([...blurryImages, ...darkImages]));
    if (!isAgentRecon) {
      skipRecon = true;
      skipReason = `Skipped: ${Math.round(quality.blur_low_fraction * 100)}% of photos failed sharpness check`;
      recon = null;
      diagnosis = {
        verdict: 'failing',
        cause: 'blur',
        evidence: [
          `${blurryImages.length} of ${n} images (${Math.round(quality.blur_low_fraction * 100)}%) fell below the sharpness threshold (Laplacian variance < 75).`,
          `Median blur score is ${quality.blur_median}, with worst shots dropping below 40.`,
          ...(darkImages.length > 0
            ? [`${darkImages.length} photo (${darkImages[0]}) is also underexposed (${perImage.find((p) => p.name === darkImages[0])?.brightness}/255).`]
            : []),
          'Sparse reconstruction was skipped by the router to avoid wasting compute on soft frames.',
        ],
        advice: `Retake the ${retakeImages.length} flagged photos with steadier footing or a faster shutter speed. Pause briefly before pressing the shutter and avoid shooting while walking.`,
        retake_images: retakeImages,
        tools_used: ['quality_check', 'router_gate', 'rule_engine'],
        system,
      };
    } else {
      recon = {
        status: 'no_model',
        registered: Math.max(0, n - retakeImages.length - 1),
        total: n,
        registered_fraction: round2(Math.max(0, n - retakeImages.length - 1) / Math.max(1, n)),
        points3D: 840,
        mean_reproj_error: 2.18,
        seconds: 18.6,
        cached: false,
        error: 'Insufficient sharp keypoints to converge on a stable camera track.',
        cloud_file: null,
      };
      diagnosis = {
        verdict: 'failing',
        cause: 'blur',
        evidence: [
          `${blurryImages.length} of ${n} photos exhibit strong motion blur (variance 24–58).`,
          `COLMAP reconstruction failed to lock onto a stable model (${recon.registered}/${n} registered, 2.18 px error).`,
          ...(darkImages.length > 0
            ? [`${darkImages[0]} is both dim and soft, breaking the loop around the back side.`]
            : []),
        ],
        advice: `Retake the ${retakeImages.length} highlighted shots in brighter light or braced against a surface. Once replaced, the remaining sharp frames already have enough overlap to reconstruct cleanly.`,
        retake_images: retakeImages,
        tools_used: ['quality_check', 'run_reconstruction', 'llm_diagnosis'],
        system,
      };
    }
  } else {
    // low_overlap
    retakeImages = [...isolatedImages];
    const registered = Math.max(3, n - isolatedImages.length);
    const reconSeconds = isAgentRecon ? 16.2 : 12.9;
    recon = {
      status: 'ok',
      registered,
      total: n,
      registered_fraction: round2(registered / Math.max(1, n)),
      points3D: 6410 + Math.round(rand() * 700),
      mean_reproj_error: round2(0.94 + rand() * 0.25),
      seconds: reconSeconds,
      cached: false,
      error: null,
      cloud_file: `work/${id}/cloud.npz`,
    };
    diagnosis = {
      verdict: isAgentRecon ? 'borderline' : 'failing',
      cause: 'low_overlap',
      evidence: [
        `${isolatedImages.length} of ${n} photos have fewer than 20 feature matches with any neighbor (${isolatedImages.join(', ')}).`,
        `Only ${registered} of ${n} cameras (${Math.round(recon.registered_fraction * 100)}%) registered in sparse reconstruction.`,
        `Detected ${quality.near_duplicate_pairs} near-duplicate pair where the camera barely moved between shots.`,
        `Partial point cloud contains ${recon.points3D.toLocaleString()} points with a visible coverage gap on one side.`,
      ],
      advice: isAgentRecon
        ? `The core subject partially reconstructed, but ${isolatedImages.length} viewpoints sit across a wide angular jump. Retake those ${isolatedImages.length} angles with 2–3 intermediate stepping shots (aim for 60–70% overlap between adjacent frames).`
        : `Not enough overlap between consecutive angles. Retake the ${isolatedImages.length} isolated photos and add intermediate viewpoints so each shot shares at least 60% of the scene with its neighbor.`,
      retake_images: retakeImages,
      tools_used: isAgentRecon
        ? ['quality_check', 'run_reconstruction', 'llm_diagnosis']
        : ['quality_check', 'run_reconstruction', 'rule_engine'],
      system,
    };
  }

  const totalSeconds = round1(
    (skipRecon ? 2.4 : (recon?.seconds ?? 12.0) + 2.8) + (isAgentRecon ? 1.9 : 0.4)
  );

  const stepDurationsMs = skipRecon
    ? [550, 1250, 600, 0, 700]
    : [600, 1300, 650, isAgentRecon ? 2700 : 2100, isAgentRecon ? 1100 : 700];

  const pointCloud =
    recon && recon.cloud_file
      ? generateFakePointCloud(fileNames, effectiveScenario, new Set(retakeImages))
      : null;

  return {
    id,
    createdAt: Date.now(),
    fileNames,
    system,
    scenario: effectiveScenario,
    retakenNames: retakenSet,
    stepDurationsMs,
    skipRecon,
    skipReason,
    result: {
      quality,
      recon,
      diagnosis,
      total_seconds: totalSeconds,
    },
    pointCloud,
  };
}

export async function mockGetHealth(): Promise<HealthResponse> {
  await delay(120);
  return { ok: true };
}

export async function mockGetSystems(): Promise<SystemInfo[]> {
  await delay(160);
  return [
    { id: 'baseline', label: 'Rules only', available: true },
    { id: 'agent_checks', label: 'AI + quick checks', available: false },
    { id: 'agent_recon', label: 'AI + reconstruction', available: true },
  ];
}

export async function mockCreateJob(
  files: File[],
  system = 'baseline',
  options?: { scenarioHint?: MockScenarioId; retakenNames?: string[] }
): Promise<CreateJobResponse> {
  await delay(260);
  if (files.length < 3) {
    throw new ApiError('Please upload at least 3 images to run diagnostics.', 400);
  }
  if (files.length > 40) {
    throw new ApiError('Too many images: please upload at most 40 images per job.', 400);
  }

  const fileNames = files.map((f) => f.name);
  const scenario = inferScenario(fileNames, options?.scenarioHint);
  jobCounter += 1;
  const jobId = `mock_${jobCounter}`;

  const record = buildMockRecord(
    jobId,
    fileNames,
    system,
    scenario,
    options?.retakenNames ?? []
  );
  mockJobs.set(jobId, record);

  return { job_id: jobId };
}

export async function mockGetJob(jobId: string): Promise<JobStatus> {
  await delay(140);
  const record = mockJobs.get(jobId);
  if (!record) {
    throw new ApiError(`Job "${jobId}" was not found.`, 404);
  }

  const elapsed = Date.now() - record.createdAt;
  const defs: { id: string; label: string }[] = [
    { id: 'validate', label: 'Checking uploads' },
    { id: 'quality', label: 'Quick quality checks' },
    { id: 'router', label: 'Deciding next step' },
    { id: 'reconstruction', label: '3D reconstruction' },
    { id: 'diagnose', label: 'Writing diagnosis' },
  ];

  const summaries: Record<string, string> = {
    validate: `${record.fileNames.length} images accepted`,
    quality: `Median sharpness ${record.result.quality.blur_median}, overlap ${record.result.quality.overlap_median}`,
    router: record.skipRecon
      ? 'Early stop triggered by quality gate'
      : 'Proceeding to sparse 3D reconstruction',
    reconstruction: record.result.recon
      ? `${record.result.recon.registered}/${record.result.recon.total} cameras registered (${record.result.recon.points3D.toLocaleString()} pts)`
      : 'No model produced',
    diagnose: `Verdict: ${record.result.diagnosis.verdict}`,
  };

  let cursor = 0;
  let allDone = true;
  const steps: JobStep[] = defs.map((def, idx) => {
    const dur = record.stepDurationsMs[idx];

    if (def.id === 'reconstruction' && record.skipRecon) {
      if (elapsed >= cursor) {
        return {
          id: def.id,
          label: def.label,
          status: 'skipped',
          seconds: 0,
          summary: record.skipReason,
        };
      }
      allDone = false;
      return { id: def.id, label: def.label, status: 'pending' };
    }

    const stepStart = cursor;
    const stepEnd = cursor + dur;
    cursor = stepEnd;

    if (elapsed >= stepEnd) {
      const displaySec =
        def.id === 'reconstruction' && record.result.recon
          ? record.result.recon.seconds
          : round1(dur / 1000);
      return {
        id: def.id,
        label: def.label,
        status: 'done',
        seconds: displaySec,
        summary: summaries[def.id],
      };
    }

    allDone = false;
    if (elapsed >= stepStart) {
      return {
        id: def.id,
        label: def.label,
        status: 'running',
        seconds: round1((elapsed - stepStart) / 1000),
      };
    }

    return {
      id: def.id,
      label: def.label,
      status: 'pending',
    };
  });

  return {
    job_id: record.id,
    status: allDone ? 'done' : 'running',
    steps,
    result: allDone ? record.result : null,
    error: null,
  };
}

export async function mockGetPointCloud(jobId: string): Promise<PointCloud | null> {
  await delay(320);
  const record = mockJobs.get(jobId);
  if (!record || !record.pointCloud) {
    return null;
  }
  return record.pointCloud;
}

const MOCK_DEMOS: DemoInfo[] = [
  {
    id: 'good_vessel',
    label: 'Ceramic Vessel (Good set)',
    description: '12 crisp, evenly spaced photos with full 3D point cloud reconstruction.',
    n_images: 12,
    verdict: 'good',
    cause: 'none',
    scenario: 'good',
  },
  {
    id: 'low_overlap_vessel',
    label: 'Coverage Gap (Low overlap)',
    description: '11 photos with 3 isolated angles and a partial 3D reconstruction.',
    n_images: 11,
    verdict: 'borderline',
    cause: 'low_overlap',
    scenario: 'low_overlap',
  },
  {
    id: 'blurry_vessel',
    label: 'Motion Blur (Failing set)',
    description: '10 photos where 4 frames have motion blur and 1 is underexposed.',
    n_images: 10,
    verdict: 'failing',
    cause: 'blur',
    scenario: 'blurry',
  },
];

function demoFileNames(scenario: MockScenarioId, count: number): string[] {
  const names: string[] = [];
  for (let i = 0; i < count; i++) {
    const num = String(i + 1).padStart(2, '0');
    let name = `IMG_${num}.jpg`;
    if (scenario === 'blurry') {
      if (i === 2 || i === 4 || i === 6 || i === 8) name = `IMG_${num}_blur.jpg`;
      else if (i === 5) name = `IMG_${num}_dark.jpg`;
    } else if (scenario === 'low_overlap') {
      if (i === 3 || i === 7 || i === 9) name = `IMG_${num}_gap.jpg`;
    }
    names.push(name);
  }
  return names;
}

export async function mockGetDemos(): Promise<DemoInfo[]> {
  await delay(140);
  return MOCK_DEMOS;
}

export async function mockCreateDemoJob(
  demoId: string,
  system = 'baseline'
): Promise<CreateJobResponse> {
  await delay(180);
  const demo = MOCK_DEMOS.find((d) => d.id === demoId);
  if (!demo) {
    throw new ApiError(`Demo "${demoId}" was not found.`, 404);
  }
  const scenario: MockScenarioId = demo.scenario ?? 'good';
  const count = demo.n_images ?? 12;
  const fileNames = demoFileNames(scenario, count);
  jobCounter += 1;
  const jobId = `demo_${jobCounter}`;

  const record = buildMockRecord(jobId, fileNames, system, scenario, []);
  // Keep mock demo transitions snappy so the auto-loaded first demo reveals quickly
  record.stepDurationsMs = record.skipRecon
    ? [280, 520, 300, 0, 350]
    : [260, 480, 280, 900, 380];
  mockJobs.set(jobId, record);

  return { job_id: jobId };
}
