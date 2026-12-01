import React, { useMemo, useRef, useState } from 'react';
import { ImageStat, JobResult, JobStep, thumbnailUrl } from '../api';
import {
  describeConfidence,
  formatCauseSentence,
  formatDuration,
  formatToolName,
  shortPhotoNote,
} from '../utils/format';
import { ArrowLeftIcon, CameraIcon, CheckIcon, MinusCircleIcon } from './Icons';
import { PhotoInspector } from './PhotoInspector';
import { PointCloudViewer } from './PointCloudViewer';
import { UploadedPhoto } from './UploadScreen';
import { CauseChip, VerdictPill } from './VerdictBadge';

type FilterKind = 'all' | 'retake' | 'blurry' | 'dark' | 'isolated';

interface ResultScreenProps {
  jobId: string | null;
  result: JobResult | null;
  jobSteps?: JobStep[];
  isJobRunning?: boolean;
  runningStepLabel?: string;
  previousResult: JobResult | null;
  photos: UploadedPhoto[];
  photoUrls?: Record<string, string>;
  /** Demo set id: lets the viewer offer an optional Gaussian splat preview */
  splatDemoId?: string | null;
  embedded?: boolean;
  hideRetakeCta?: boolean;
  /** Optional demo-set pill row rendered directly beneath the hero 3D viewer */
  demoPillsSlot?: React.ReactNode;
  /** Optional live progress or error panel shown when a job is running or errored */
  runningSlot?: React.ReactNode;
  onStartRetake: () => void;
  onNewCheck: () => void;
}

interface DecisionTimelineItem {
  id: string;
  label: string;
  status: 'done' | 'skipped';
  seconds: number | null;
  detail: string;
  accentBg: string;
  accentText: string;
}

function buildDecisionTimeline(
  result: JobResult,
  jobSteps?: JobStep[]
): DecisionTimelineItem[] {
  const stepById = new Map((jobSteps ?? []).map((s) => [s.id, s]));
  const { quality, recon, diagnosis } = result;

  const qualityStep = stepById.get('quality');
  const reconStep = stepById.get('reconstruction');
  const diagnoseStep = stepById.get('diagnose');
  const routerStep = stepById.get('router');

  const items: DecisionTimelineItem[] = [];

  // 1. Quick checks
  const quickSec =
    qualityStep?.seconds != null
      ? qualityStep.seconds
      : Math.max(0.2, Number((result.total_seconds - (recon?.seconds ?? 0)).toFixed(1)));
  items.push({
    id: 'quick',
    label: 'Quick checks',
    status: 'done',
    seconds: quickSec,
    detail:
      qualityStep?.summary ||
      `Measured sharpness (${quality.blur_median}), brightness (${quality.brightness_median}), and overlap (${quality.overlap_median} matches) across ${quality.n_images} photos.`,
    accentBg: 'bg-[#CFEFE4]',
    accentText: 'text-[#17503F]',
  });

  // 2. 3D test run
  if (recon) {
    items.push({
      id: 'recon',
      label: '3D test run',
      status: 'done',
      seconds: recon.seconds,
      detail:
        recon.status === 'ok'
          ? `Aligned ${recon.registered} of ${recon.total} photos into ${recon.points3D.toLocaleString()} 3D points${
              recon.mean_reproj_error != null
                ? ` (${recon.mean_reproj_error.toFixed(2)} px error)`
                : ''
            }.`
          : recon.error ||
            `Could not form a stable 3D model (${recon.registered} of ${recon.total} photos aligned).`,
      accentBg: 'bg-[#D8E8F8]',
      accentText: 'text-[#204568]',
    });
  } else {
    items.push({
      id: 'recon',
      label: '3D test run',
      status: 'skipped',
      seconds: 0,
      detail:
        reconStep?.summary ||
        routerStep?.summary ||
        'Skipped because quick checks already caught clear photo issues.',
      accentBg: 'bg-[#F3EDE4]',
      accentText: 'text-[#6F6A7D]',
    });
  }

  // 3. AI agent or Rules diagnosis
  const usesAi =
    diagnosis.tools_used.includes('llm_diagnosis') ||
    diagnosis.system.startsWith('agent');
  items.push({
    id: 'diagnose',
    label: usesAi ? 'AI agent' : 'Rules diagnosis',
    status: 'done',
    seconds: diagnoseStep?.seconds != null ? diagnoseStep.seconds : null,
    detail:
      diagnoseStep?.summary ||
      (usesAi
        ? 'Combined measurements and reconstruction results into plain-language retake advice.'
        : 'Applied calibrated quality and alignment thresholds to decide the verdict.'),
    accentBg: 'bg-[#E3DDF7]',
    accentText: 'text-[#2E2A3B]',
  });

  return items;
}

export const ResultScreen: React.FC<ResultScreenProps> = ({
  jobId,
  result,
  jobSteps,
  isJobRunning = false,
  runningStepLabel,
  previousResult,
  photos,
  photoUrls,
  splatDemoId = null,
  embedded = false,
  hideRetakeCta = false,
  demoPillsSlot,
  runningSlot,
  onStartRetake,
  onNewCheck,
}) => {
  const [filter, setFilter] = useState<FilterKind>('all');
  const [pinnedPhotoName, setPinnedPhotoName] = useState<string | null>(null);
  const [hoveredPhotoName, setHoveredPhotoName] = useState<string | null>(null);

  const photoCardRefs = useRef<Map<string, HTMLButtonElement>>(new Map());

  const diagnosis = result?.diagnosis ?? null;
  const quality = result?.quality ?? null;
  const recon = result?.recon ?? null;

  const photoUrlMap = useMemo(() => {
    const map = new Map<string, string>();
    if (photoUrls) {
      for (const [name, url] of Object.entries(photoUrls)) {
        map.set(name, url);
      }
    }
    for (const p of photos) {
      map.set(p.file.name, p.url);
    }
    if (jobId && quality) {
      for (const stat of quality.per_image) {
        if (!map.has(stat.name)) {
          const url = thumbnailUrl(jobId, stat.name);
          if (url) map.set(stat.name, url);
        }
      }
    }
    return map;
  }, [photos, photoUrls, jobId, quality]);

  const retakeSet = useMemo(
    () => new Set(diagnosis?.retake_images ?? []),
    [diagnosis?.retake_images]
  );
  const blurrySet = useMemo(
    () => new Set(quality?.blurry_images ?? []),
    [quality?.blurry_images]
  );
  const darkSet = useMemo(
    () => new Set(quality?.dark_images ?? []),
    [quality?.dark_images]
  );
  const isolatedSet = useMemo(
    () => new Set(quality?.isolated_images ?? []),
    [quality?.isolated_images]
  );

  const perImageList: ImageStat[] = useMemo(() => {
    if (!quality) return [];
    if (quality.per_image.length > 0) return quality.per_image;
    return photos.map((p) => ({
      name: p.file.name,
      blur: quality.blur_median,
      brightness: quality.brightness_median,
      best_matches: Math.round(quality.overlap_median),
    }));
  }, [quality, photos]);

  const statByName = useMemo(
    () => new Map(perImageList.map((s) => [s.name, s])),
    [perImageList]
  );

  const filteredImages = useMemo(() => {
    return perImageList.filter((item) => {
      if (filter === 'retake') return retakeSet.has(item.name);
      if (filter === 'blurry') return blurrySet.has(item.name);
      if (filter === 'dark') return darkSet.has(item.name);
      if (filter === 'isolated') return isolatedSet.has(item.name);
      return true;
    });
  }, [perImageList, filter, retakeSet, blurrySet, darkSet, isolatedSet]);

  const inspectedName = pinnedPhotoName ?? hoveredPhotoName;
  const inspectedStat = inspectedName ? statByName.get(inspectedName) ?? null : null;

  const focusAndScrollPhoto = (name: string) => {
    setFilter('all');
    setPinnedPhotoName(name);
    window.requestAnimationFrame(() => {
      const el = photoCardRefs.current.get(name);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    });
  };

  const filterChips: { id: FilterKind; label: string; count: number }[] = [
    { id: 'all', label: 'All', count: perImageList.length },
    { id: 'retake', label: 'Retake only', count: retakeSet.size },
    { id: 'blurry', label: 'Blurry', count: blurrySet.size },
    { id: 'dark', label: 'Dark', count: darkSet.size },
    { id: 'isolated', label: 'Isolated', count: isolatedSet.size },
  ];

  const showRetakeCta =
    !hideRetakeCta &&
    Boolean(diagnosis && (diagnosis.retake_images.length > 0 || diagnosis.verdict !== 'good'));

  const decisionSteps = useMemo(
    () => (result ? buildDecisionTimeline(result, jobSteps) : []),
    [result, jobSteps]
  );

  // Floating Verdict Card rendered over the top-left of the 3D Hero Viewer
  const floatingVerdictCard =
    result && diagnosis ? (
      <div className="animate-fade-in-up rounded-[24px] border border-[#EAE2D7] bg-[#FFFDF9] p-5 shadow-soft-lg">
        <div className="flex flex-wrap items-center gap-2">
          <VerdictPill verdict={diagnosis.verdict} size="lg" />
          <CauseChip cause={diagnosis.cause} />
        </div>
        <p className="mt-3 text-base font-medium leading-snug text-[#2E2A3B]">
          {formatCauseSentence(
            diagnosis.cause,
            diagnosis.verdict,
            diagnosis.retake_images.length
          )}
        </p>
        <p className="mt-2 text-sm text-[#6F6A7D]">{describeConfidence(result)}</p>
      </div>
    ) : undefined;

  return (
    <div className="space-y-8">
      {/* Top back link for non-embedded user upload runs */}
      {!embedded && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            onClick={onNewCheck}
            className="inline-flex items-center gap-2 rounded-full border border-[#E6DDD1] bg-[#FFFDF9] px-4 py-2 text-sm font-semibold text-[#2E2A3B] shadow-soft transition-all duration-200 hover:-translate-y-0.5 hover:border-[#6A5ACD]/40 hover:text-[#6A5ACD]"
          >
            <ArrowLeftIcon className="h-4 w-4" />
            <span>Back to home</span>
          </button>

          {jobId && result && (
            <span className="text-sm text-[#6F6A7D]">
              Finished in {formatDuration(result.total_seconds)}
            </span>
          )}
        </div>
      )}

      {/* 1. HERO 3D VIEWER AT THE VERY TOP (~60vh) WITH FLOATING VERDICT CARD */}
      <PointCloudViewer
        jobId={jobId}
        splatDemoId={splatDemoId}
        hasCloud={Boolean(recon?.cloud_file)}
        isJobRunning={isJobRunning}
        runningStepLabel={runningStepLabel}
        retakeImages={diagnosis?.retake_images ?? []}
        selectedPhotoName={pinnedPhotoName}
        onSelectCamera={focusAndScrollPhoto}
        verdictOverlay={floatingVerdictCard}
        emptyCloudMessage={
          diagnosis?.advice ||
          'We did not build a 3D preview for this set because quick photo checks found issues first.'
        }
      />

      {/* 2. DEMO-SET PILLS DIRECTLY UNDER THE VIEWER */}
      {demoPillsSlot}

      {/* Running progress timeline or error state when active job is still in flight */}
      {runningSlot}

      {/* Everything below renders once a result is available */}
      {result && diagnosis && quality && (
        <div className="animate-fade-in-up space-y-10">
          {/* Fallback note if an AI system fell back to rules */}
          {result.note && (
            <div
              role="status"
              className="rounded-[20px] bg-[#FBEFC3] px-5 py-3.5 text-base font-medium text-[#6B4E00]"
            >
              {result.note}
            </div>
          )}

          {/* Before / After comparison banner (after user retakes) */}
          {previousResult && (
            <section
              aria-label="Before and after retake comparison"
              className="rounded-[28px] border border-[#CFEFE4] bg-[#FFFDF9] p-6 shadow-soft"
            >
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <h2 className="font-display text-xl font-extrabold text-[#2E2A3B]">
                  Before &amp; after your retakes
                </h2>
                <span className="rounded-full bg-[#CFEFE4] px-3.5 py-1 text-sm font-semibold text-[#17503F]">
                  Flagged photos: {previousResult.diagnosis.retake_images.length} →{' '}
                  {diagnosis.retake_images.length}
                </span>
              </div>

              <div className="grid gap-4 md:grid-cols-2">
                <div className="rounded-[22px] bg-[#FBF7F1] p-5">
                  <p className="text-xs font-semibold uppercase tracking-wider text-[#6F6A7D]">
                    Previous check
                  </p>
                  <div className="mt-2.5 flex flex-wrap items-center gap-2">
                    <VerdictPill verdict={previousResult.diagnosis.verdict} size="md" />
                    <CauseChip cause={previousResult.diagnosis.cause} />
                  </div>
                  <p className="mt-3 text-base leading-relaxed text-[#6F6A7D]">
                    {previousResult.diagnosis.advice}
                  </p>
                </div>

                <div className="rounded-[22px] border-2 border-[#CFEFE4] bg-[#FFFDF9] p-5">
                  <p className="text-xs font-semibold uppercase tracking-wider text-[#17503F]">
                    New check
                  </p>
                  <div className="mt-2.5 flex flex-wrap items-center gap-2">
                    <VerdictPill verdict={diagnosis.verdict} size="md" />
                    <CauseChip cause={diagnosis.cause} />
                  </div>
                  <p className="mt-3 text-base leading-relaxed text-[#2E2A3B]">
                    {diagnosis.advice}
                  </p>
                </div>
              </div>
            </section>
          )}

          {/* 3. "WHAT TO RETAKE" CHIPS + PLAIN-LANGUAGE ADVICE & EVIDENCE */}
          <section
            aria-label="What to retake and advice"
            className="rounded-[28px] border border-[#EAE2D7] bg-[#FFFDF9] p-6 shadow-soft sm:p-8"
          >
            <div className="flex flex-col gap-5 lg:flex-row lg:items-start lg:justify-between">
              <div className="max-w-3xl space-y-3">
                <h2 className="font-display text-2xl font-extrabold text-[#2E2A3B]">
                  What to retake
                </h2>
                <p className="text-base leading-relaxed text-[#2E2A3B] sm:text-lg">
                  {diagnosis.advice}
                </p>
              </div>

              {showRetakeCta && (
                <div className="shrink-0">
                  <button
                    type="button"
                    onClick={onStartRetake}
                    className="inline-flex items-center gap-2 rounded-full bg-[#6A5ACD] px-6 py-3 text-base font-semibold text-white shadow-soft transition-all duration-200 hover:-translate-y-0.5 hover:bg-[#5A4BB8] hover:shadow-soft-lift"
                  >
                    <CameraIcon className="h-4 w-4" />
                    <span>I retook those photos</span>
                  </button>
                </div>
              )}
            </div>

            {/* Interactive Retake Chips */}
            <div className="mt-5">
              {diagnosis.retake_images.length > 0 ? (
                <div className="space-y-2.5">
                  <p className="text-sm font-medium text-[#6F6A7D]">
                    Click a chip to highlight its camera in the 3D view and jump to the photo:
                  </p>
                  <div className="flex flex-wrap gap-2.5">
                    {diagnosis.retake_images.map((name) => {
                      const active = pinnedPhotoName === name;
                      return (
                        <button
                          key={name}
                          type="button"
                          onClick={() => focusAndScrollPhoto(name)}
                          aria-pressed={active}
                          className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-sm font-semibold transition-all duration-200 hover:-translate-y-0.5 ${
                            active
                              ? 'bg-[#6A5ACD] text-white shadow-soft'
                              : 'bg-[#F8D4DC] text-[#8A1F3A] hover:shadow-soft'
                          }`}
                        >
                          <span
                            aria-hidden="true"
                            className={`h-2 w-2 rounded-full ${
                              active ? 'bg-white' : 'bg-[#8A1F3A]'
                            }`}
                          />
                          <span>{name}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : (
                <div className="inline-flex items-center gap-2.5 rounded-full bg-[#CFEFE4] px-4 py-2 text-base font-semibold text-[#17503F]">
                  <CheckIcon className="h-4 w-4" />
                  <span>No retakes needed — every photo looks ready to keep.</span>
                </div>
              )}
            </div>

            {/* Evidence list */}
            {diagnosis.evidence.length > 0 && (
              <div className="mt-7 border-t border-[#EFE8DE] pt-6">
                <h3 className="font-display text-base font-bold text-[#2E2A3B]">
                  What we noticed
                </h3>
                <ul className="mt-3 grid gap-3 sm:grid-cols-2">
                  {diagnosis.evidence.map((item, idx) => (
                    <li
                      key={idx}
                      className="flex items-start gap-3 rounded-[20px] bg-[#FBF7F1] px-4 py-3 text-base text-[#2E2A3B]"
                    >
                      <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-[#6A5ACD]" />
                      <span className="leading-relaxed">{item}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          {/* 4. PHOTO-BY-PHOTO GRID */}
          <section aria-label="Photo-by-photo breakdown" className="space-y-5">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
              <div>
                <h2 className="font-display text-2xl font-extrabold text-[#2E2A3B]">
                  Photo-by-photo breakdown
                </h2>
                <p className="mt-1 text-base text-[#6F6A7D]">
                  Hover a photo for a quick note, or click it to see full sharpness, brightness, and overlap details.
                </p>
              </div>

              {/* Filter pills */}
              <div
                role="tablist"
                aria-label="Filter photos"
                className="flex flex-wrap gap-2"
              >
                {filterChips.map((chip) => {
                  const active = filter === chip.id;
                  return (
                    <button
                      key={chip.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setFilter(chip.id)}
                      className={`inline-flex items-center gap-2 rounded-full border px-4 py-1.5 text-sm font-semibold transition-all duration-200 ${
                        active
                          ? 'border-[#6A5ACD] bg-[#6A5ACD] text-white shadow-soft'
                          : 'border-[#E6DDD1] bg-[#FFFDF9] text-[#6F6A7D] hover:border-[#6A5ACD]/40 hover:text-[#2E2A3B]'
                      }`}
                    >
                      <span>{chip.label}</span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-xs ${
                          active
                            ? 'bg-white/20 text-white'
                            : 'bg-[#FBF7F1] text-[#6F6A7D]'
                        }`}
                      >
                        {chip.count}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="grid items-start gap-6 lg:grid-cols-12">
              <div className={inspectedStat ? 'lg:col-span-8' : 'lg:col-span-12'}>
                {filteredImages.length === 0 ? (
                  <div className="rounded-[24px] border border-[#EAE2D7] bg-[#FFFDF9] px-6 py-12 text-center shadow-soft">
                    <p className="font-display text-lg font-bold text-[#2E2A3B]">
                      No photos in this filter
                    </p>
                    <p className="mt-1 text-base text-[#6F6A7D]">
                      None of the photos were flagged with this issue.
                    </p>
                    <button
                      type="button"
                      onClick={() => setFilter('all')}
                      className="mt-4 rounded-full bg-[#6A5ACD] px-5 py-2 text-sm font-semibold text-white transition-colors duration-200 hover:bg-[#5A4BB8]"
                    >
                      Show all {perImageList.length} photos
                    </button>
                  </div>
                ) : (
                  <div
                    className={`grid grid-cols-1 gap-4 sm:grid-cols-2 ${
                      inspectedStat
                        ? 'md:grid-cols-3'
                        : 'md:grid-cols-3 lg:grid-cols-4'
                    }`}
                  >
                    {filteredImages.map((stat) => {
                      const isRetake = retakeSet.has(stat.name);
                      const isBlurry = blurrySet.has(stat.name);
                      const isDark = darkSet.has(stat.name);
                      const isIsolated = isolatedSet.has(stat.name);
                      const isPinned = pinnedPhotoName === stat.name;
                      const url = photoUrlMap.get(stat.name);
                      const hoverNote = shortPhotoNote(stat, {
                        isBlurry,
                        isDark,
                        isIsolated,
                        isRetake,
                      });

                      return (
                        <button
                          key={stat.name}
                          ref={(el) => {
                            if (el) {
                              photoCardRefs.current.set(stat.name, el);
                            } else {
                              photoCardRefs.current.delete(stat.name);
                            }
                          }}
                          type="button"
                          onClick={() =>
                            setPinnedPhotoName((prev) =>
                              prev === stat.name ? null : stat.name
                            )
                          }
                          onMouseEnter={() => setHoveredPhotoName(stat.name)}
                          onMouseLeave={() =>
                            setHoveredPhotoName((prev) =>
                              prev === stat.name ? null : prev
                            )
                          }
                          aria-pressed={isPinned}
                          className={`group flex flex-col overflow-hidden rounded-[22px] border bg-[#FFFDF9] p-2.5 text-left shadow-soft transition-all duration-200 hover:-translate-y-1 hover:shadow-soft-lift ${
                            isPinned
                              ? 'border-[#6A5ACD] ring-2 ring-[#6A5ACD]/35'
                              : isRetake
                                ? 'border-[#E89BA8] ring-2 ring-[#F8D4DC]'
                                : 'border-[#EAE2D7]'
                          }`}
                        >
                          <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[16px] bg-[#F3EDE4]">
                            {url ? (
                              <img
                                src={url}
                                alt={stat.name}
                                loading="lazy"
                                className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                              />
                            ) : (
                              <div className="flex h-full w-full items-center justify-center px-3 text-center text-sm text-[#6F6A7D]">
                                Preview unavailable
                              </div>
                            )}

                            {/* Small pastel badges */}
                            <div className="absolute left-2 top-2 flex flex-wrap gap-1.5">
                              {isRetake && (
                                <span className="rounded-full bg-[#F8D4DC] px-2.5 py-0.5 text-xs font-bold text-[#8A1F3A] shadow-soft">
                                  Retake
                                </span>
                              )}
                              {isBlurry && (
                                <span className="rounded-full bg-[#FCDCCB] px-2.5 py-0.5 text-xs font-semibold text-[#6B3719] shadow-soft">
                                  Blurry
                                </span>
                              )}
                              {isDark && (
                                <span className="rounded-full bg-[#E3DDF7] px-2.5 py-0.5 text-xs font-semibold text-[#2E2A3B] shadow-soft">
                                  Dark
                                </span>
                              )}
                              {isIsolated && (
                                <span className="rounded-full bg-[#FBEFC3] px-2.5 py-0.5 text-xs font-semibold text-[#6B4E00] shadow-soft">
                                  Isolated
                                </span>
                              )}
                            </div>

                            {/* Short plain-language note revealed on hover/focus */}
                            <div className="pointer-events-none absolute inset-x-2 bottom-2 translate-y-1 rounded-2xl border border-[#EAE2D7] bg-[#FFFDF9] px-3 py-2 text-xs font-medium leading-snug text-[#2E2A3B] opacity-0 shadow-soft transition-all duration-200 group-hover:translate-y-0 group-hover:opacity-100 group-focus-visible:translate-y-0 group-focus-visible:opacity-100">
                              {hoverNote}
                            </div>
                          </div>

                          <div className="mt-2.5 flex items-center justify-between gap-2 px-1 pb-0.5">
                            <span
                              className="truncate text-sm font-semibold text-[#2E2A3B]"
                              title={stat.name}
                            >
                              {stat.name}
                            </span>
                            <span className="shrink-0 rounded-full bg-[#FBF7F1] px-2 py-0.5 text-xs font-medium text-[#6F6A7D]">
                              {stat.best_matches} matches
                            </span>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              {inspectedStat && (
                <div className="lg:col-span-4">
                  <PhotoInspector
                    stat={inspectedStat}
                    imageUrl={photoUrlMap.get(inspectedStat.name)}
                    isBlurry={blurrySet.has(inspectedStat.name)}
                    isDark={darkSet.has(inspectedStat.name)}
                    isIsolated={isolatedSet.has(inspectedStat.name)}
                    isRetake={retakeSet.has(inspectedStat.name)}
                    onClose={() => {
                      setPinnedPhotoName(null);
                      setHoveredPhotoName(null);
                    }}
                  />
                </div>
              )}
            </div>
          </section>

          {/* 5. "HOW WE DECIDED" SIMPLE VERTICAL TIMELINE */}
          <section
            aria-label="How we decided"
            className="rounded-[28px] border border-[#EAE2D7] bg-[#FFFDF9] p-6 shadow-soft sm:p-8"
          >
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#EFE8DE] pb-5">
              <div>
                <h2 className="font-display text-2xl font-extrabold text-[#2E2A3B]">
                  How we decided
                </h2>
                <p className="mt-1 text-base text-[#6F6A7D]">
                  Total check time: <span className="font-semibold text-[#2E2A3B]">{formatDuration(result.total_seconds)}</span> using{' '}
                  <span className="font-semibold text-[#2E2A3B]">{diagnosis.system}</span>
                </p>
              </div>

              {recon?.cached && (
                <span className="rounded-full bg-[#CFEFE4] px-3.5 py-1 text-sm font-semibold text-[#17503F]">
                  Cached 3D run
                </span>
              )}
            </div>

            <div className="mt-6 grid gap-8 lg:grid-cols-12">
              {/* Simple vertical timeline */}
              <ol className="space-y-0 lg:col-span-7" aria-label="Decision steps">
                {decisionSteps.map((step, idx) => {
                  const isLast = idx === decisionSteps.length - 1;
                  return (
                    <li key={step.id} className="relative flex gap-4 pb-6 last:pb-0">
                      {!isLast && (
                        <span
                          aria-hidden="true"
                          className="absolute left-[15px] top-8 h-[calc(100%-24px)] w-0.5 bg-[#EAE2D7]"
                        />
                      )}

                      <span
                        className={`relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full ${step.accentBg} ${step.accentText}`}
                      >
                        {step.status === 'skipped' ? (
                          <MinusCircleIcon className="h-4 w-4" />
                        ) : (
                          <CheckIcon className="h-4 w-4" />
                        )}
                      </span>

                      <div className="min-w-0 flex-1 pt-0.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span
                            className={`font-display text-lg font-bold ${
                              step.status === 'skipped'
                                ? 'text-[#6F6A7D]'
                                : 'text-[#2E2A3B]'
                            }`}
                          >
                            {step.label}
                          </span>
                          <span className="rounded-full bg-[#FBF7F1] px-3 py-0.5 text-sm font-semibold text-[#6F6A7D]">
                            {step.status === 'skipped'
                              ? 'Skipped'
                              : step.seconds != null
                                ? formatDuration(step.seconds)
                                : 'Done'}
                          </span>
                        </div>
                        <p className="mt-1 text-base leading-relaxed text-[#6F6A7D]">
                          {step.detail}
                        </p>
                      </div>
                    </li>
                  );
                })}
              </ol>

              {/* Tools used & reconstruction numbers */}
              <div className="space-y-5 rounded-[22px] bg-[#FBF7F1] p-5 lg:col-span-5">
                <div>
                  <p className="text-xs font-semibold uppercase tracking-wider text-[#6F6A7D]">
                    Tools used
                  </p>
                  <div className="mt-2.5 flex flex-wrap gap-2">
                    {diagnosis.tools_used.length > 0 ? (
                      diagnosis.tools_used.map((tool) => (
                        <span
                          key={tool}
                          className="rounded-full border border-[#E6DDD1] bg-[#FFFDF9] px-3 py-1 text-sm font-medium text-[#2E2A3B]"
                        >
                          {formatToolName(tool)}
                        </span>
                      ))
                    ) : (
                      <span className="text-sm text-[#6F6A7D]">None recorded</span>
                    )}
                  </div>
                </div>

                {recon && (
                  <div className="border-t border-[#EAE2D7] pt-4">
                    <p className="text-xs font-semibold uppercase tracking-wider text-[#6F6A7D]">
                      3D test numbers
                    </p>
                    <dl className="mt-3 grid grid-cols-2 gap-3">
                      <div className="rounded-2xl bg-[#FFFDF9] px-3.5 py-2.5">
                        <dt className="text-xs text-[#6F6A7D]">Aligned photos</dt>
                        <dd className="mt-0.5 font-display text-lg font-extrabold text-[#2E2A3B]">
                          {recon.registered} / {recon.total}
                        </dd>
                      </div>
                      <div className="rounded-2xl bg-[#FFFDF9] px-3.5 py-2.5">
                        <dt className="text-xs text-[#6F6A7D]">3D points</dt>
                        <dd className="mt-0.5 font-display text-lg font-extrabold text-[#2E2A3B]">
                          {recon.points3D.toLocaleString()}
                        </dd>
                      </div>
                      <div className="rounded-2xl bg-[#FFFDF9] px-3.5 py-2.5">
                        <dt className="text-xs text-[#6F6A7D]">Reproj. error</dt>
                        <dd className="mt-0.5 font-display text-lg font-extrabold text-[#2E2A3B]">
                          {recon.mean_reproj_error != null
                            ? `${recon.mean_reproj_error.toFixed(2)} px`
                            : 'N/A'}
                        </dd>
                      </div>
                      <div className="rounded-2xl bg-[#FFFDF9] px-3.5 py-2.5">
                        <dt className="text-xs text-[#6F6A7D]">3D time</dt>
                        <dd className="mt-0.5 font-display text-lg font-extrabold text-[#2E2A3B]">
                          {formatDuration(recon.seconds)}
                        </dd>
                      </div>
                    </dl>
                  </div>
                )}
              </div>
            </div>
          </section>
        </div>
      )}
    </div>
  );
};
