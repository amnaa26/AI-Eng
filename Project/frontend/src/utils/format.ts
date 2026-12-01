import { Cause, ImageStat, JobResult, Verdict } from '../api';

export function formatCause(cause: Cause): string {
  switch (cause) {
    case 'none':
      return 'No issues';
    case 'blur':
      return 'Blurry';
    case 'dark':
      return 'Too dark';
    case 'low_overlap':
      return 'Not enough overlap';
    case 'duplicates':
      return 'Duplicates';
    case 'other':
      return 'Other issue';
  }
}

export function formatVerdict(verdict: Verdict): string {
  switch (verdict) {
    case 'good':
      return 'Good';
    case 'borderline':
      return 'Borderline';
    case 'failing':
      return 'Failing';
  }
}

export function formatCauseSentence(
  cause: Cause,
  verdict: Verdict,
  retakeCount: number
): string {
  switch (cause) {
    case 'none':
      return verdict === 'good'
        ? 'Your photos look sharp, evenly lit, and ready for 3D.'
        : 'Most photos look solid, with only minor rough spots.';
    case 'blur':
      return retakeCount > 0
        ? `${retakeCount} ${retakeCount === 1 ? 'photo is' : 'photos are'} too soft or shaky for clean 3D matching.`
        : 'Several photos have motion blur or soft focus.';
    case 'dark':
      return retakeCount > 0
        ? `${retakeCount} ${retakeCount === 1 ? 'photo is' : 'photos are'} too dim to pick up reliable surface detail.`
        : 'The lighting is too dark for reliable 3D alignment.';
    case 'low_overlap':
      return retakeCount > 0
        ? `${retakeCount} ${retakeCount === 1 ? 'angle sits' : 'angles sit'} too far apart with too little shared overlap.`
        : 'Some camera viewpoints do not share enough overlap.';
    case 'duplicates':
      return 'Several photos were taken from almost the exact same spot.';
    case 'other':
      return 'The photo set ran into alignment trouble during checking.';
  }
}

export function describeConfidence(result: JobResult): string {
  if (result.note) {
    return 'Moderate confidence — checked with quick rules';
  }
  const { recon, diagnosis } = result;
  if (recon && recon.status === 'ok') {
    if (recon.registered_fraction >= 0.9 && diagnosis.verdict === 'good') {
      return 'High confidence — verified with a 3D test run';
    }
    if (recon.registered_fraction >= 0.7) {
      return 'Good confidence — verified with a 3D test run';
    }
    return 'Moderate confidence — partial 3D test alignment';
  }
  if (recon && recon.status !== 'ok') {
    return 'High confidence — 3D test run could not align';
  }
  if (diagnosis.tools_used.includes('llm_diagnosis')) {
    return 'Good confidence — reviewed by AI & quick checks';
  }
  return 'Good confidence — clear from quick image checks';
}

export function shortPhotoNote(
  stat: ImageStat,
  flags: { isBlurry: boolean; isDark: boolean; isIsolated: boolean; isRetake: boolean }
): string {
  if (flags.isBlurry && flags.isDark) {
    return 'Too dim and soft — retake steadily in brighter light.';
  }
  if (flags.isBlurry) {
    return 'Soft focus or motion blur — hold steady and retake.';
  }
  if (flags.isDark) {
    return 'Underexposed — retake with more light on the subject.';
  }
  if (flags.isIsolated) {
    return `Only ${stat.best_matches} shared matches — add a closer stepping shot.`;
  }
  if (flags.isRetake) {
    return 'Flagged to retake for a cleaner 3D model.';
  }
  return `Crisp and well-linked (${stat.best_matches} matches with neighbors).`;
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0.0s';
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const rem = (seconds % 60).toFixed(0).padStart(2, '0');
  return `${mins}m ${rem}s`;
}

export function formatToolName(tool: string): string {
  const map: Record<string, string> = {
    quality_check: 'Quick checks',
    run_reconstruction: '3D test run',
    rule_engine: 'Rules engine',
    router_gate: 'Smart router',
    llm_diagnosis: 'AI agent',
  };
  return map[tool] ?? tool.replace(/_/g, ' ');
}

export interface MetricExplanation {
  label: string;
  valueText: string;
  status: 'good' | 'warn' | 'bad';
  percent: number;
  explanation: string;
}

export function explainImageMetrics(stat: ImageStat): {
  sharpness: MetricExplanation;
  brightness: MetricExplanation;
  overlap: MetricExplanation;
} {
  const sharpnessStatus: 'good' | 'warn' | 'bad' =
    stat.blur < 75 ? 'bad' : stat.blur < 130 ? 'warn' : 'good';
  const sharpnessExplanation =
    stat.blur < 75
      ? 'Soft focus or motion blur detected. Feature matching will struggle on this frame.'
      : stat.blur < 130
        ? 'Moderately sharp. Usable, though crisper focus improves 3D point accuracy.'
        : 'Crisp and in focus. Plenty of fine edge detail for feature extraction.';

  const brightnessStatus: 'good' | 'warn' | 'bad' =
    stat.brightness < 55
      ? 'bad'
      : stat.brightness < 80 || stat.brightness > 225
        ? 'warn'
        : 'good';
  const brightnessExplanation =
    stat.brightness < 55
      ? 'Underexposed and noisy. Shadow detail is too dim for reliable keypoints.'
      : stat.brightness > 225
        ? 'Very bright or washed out. Highlights may lose surface texture.'
        : 'Well-exposed lighting with clear tonal contrast.';

  const overlapStatus: 'good' | 'warn' | 'bad' =
    stat.best_matches < 20 ? 'bad' : stat.best_matches < 45 ? 'warn' : 'good';
  const overlapExplanation =
    stat.best_matches < 20
      ? 'Barely shares visual features with any other shot. Likely taken from an isolated angle.'
      : stat.best_matches < 45
        ? 'Moderate overlap with its closest neighbor. Adding a stepping shot helps stability.'
        : 'Strong shared visual landmarks with neighboring viewpoints.';

  return {
    sharpness: {
      label: 'Sharpness',
      valueText: `${Math.round(stat.blur)}`,
      status: sharpnessStatus,
      percent: Math.min(100, Math.max(6, Math.round((stat.blur / 260) * 100))),
      explanation: sharpnessExplanation,
    },
    brightness: {
      label: 'Brightness',
      valueText: `${Math.round(stat.brightness)} / 255`,
      status: brightnessStatus,
      percent: Math.min(100, Math.max(4, Math.round((stat.brightness / 255) * 100))),
      explanation: brightnessExplanation,
    },
    overlap: {
      label: 'Overlap',
      valueText: `${stat.best_matches} matches`,
      status: overlapStatus,
      percent: Math.min(100, Math.max(4, Math.round((stat.best_matches / 130) * 100))),
      explanation: overlapExplanation,
    },
  };
}
