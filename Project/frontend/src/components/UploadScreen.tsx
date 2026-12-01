import React, { useRef, useState } from 'react';
import { MockScenarioId, SystemInfo } from '../api';
import { SAMPLE_SCENARIOS } from '../sampleData';
import { AppMode } from './Header';
import {
  AlertTriangleIcon,
  CameraIcon,
  CheckIcon,
  Spinner,
  UploadCloudIcon,
  XIcon,
} from './Icons';

export interface UploadedPhoto {
  id: string;
  file: File;
  url: string;
}

interface UploadScreenProps {
  mode: AppMode;
  embedded?: boolean;
  photos: UploadedPhoto[];
  onAddFiles: (files: FileList | File[]) => void;
  onRemovePhoto: (id: string) => void;
  onClearPhotos: () => void;
  onLoadScenario: (scenario: MockScenarioId) => Promise<void>;
  activeScenario: MockScenarioId | null;
  systems: SystemInfo[];
  systemsLoading: boolean;
  systemsError: string | null;
  selectedSystem: string;
  onSelectSystem: (id: string) => void;
  compareSystemA: string;
  compareSystemB: string;
  onSelectCompareA: (id: string) => void;
  onSelectCompareB: (id: string) => void;
  onSubmit: () => void;
  isSubmitting: boolean;
  submitError: string | null;
}

const MIN_IMAGES = 3;
const MAX_IMAGES = 40;

const SYSTEM_CARD_META: Record<
  string,
  { tag: string; description: string; tint: string; pill: string }
> = {
  baseline: {
    tag: 'Fastest',
    description: 'Uses calibrated sharpness, brightness, and overlap rules to flag weak photos quickly.',
    tint: 'bg-[#CFEFE4]/45',
    pill: 'bg-[#CFEFE4] text-[#17503F]',
  },
  agent_checks: {
    tag: 'Guided',
    description: 'Pairs quick image measurements with an AI assistant to write tailored retake advice.',
    tint: 'bg-[#D8E8F8]/55',
    pill: 'bg-[#D8E8F8] text-[#204568]',
  },
  agent_recon: {
    tag: 'Thorough',
    description: 'Runs a real 3D test reconstruction and uses an AI assistant to explain exact gaps.',
    tint: 'bg-[#E3DDF7]/55',
    pill: 'bg-[#E3DDF7] text-[#2E2A3B]',
  },
};

export const UploadScreen: React.FC<UploadScreenProps> = ({
  mode,
  embedded = false,
  photos,
  onAddFiles,
  onRemovePhoto,
  onClearPhotos,
  onLoadScenario,
  activeScenario,
  systems,
  systemsLoading,
  systemsError,
  selectedSystem,
  onSelectSystem,
  compareSystemA,
  compareSystemB,
  onSelectCompareA,
  onSelectCompareB,
  onSubmit,
  isSubmitting,
  submitError,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [loadingScenario, setLoadingScenario] = useState<MockScenarioId | null>(null);
  const [sampleMenuOpen, setSampleMenuOpen] = useState(false);

  const count = photos.length;
  const tooFew = count > 0 && count < MIN_IMAGES;
  const tooMany = count > MAX_IMAGES;
  const availableSystems = systems.filter((s) => s.available);

  const compareInvalid =
    mode === 'compare' &&
    (availableSystems.length < 2 ||
      !compareSystemA ||
      !compareSystemB ||
      compareSystemA === compareSystemB);

  const canSubmit =
    count >= MIN_IMAGES &&
    count <= MAX_IMAGES &&
    !isSubmitting &&
    !loadingScenario &&
    (mode === 'single' ? Boolean(selectedSystem) : !compareInvalid);

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onAddFiles(e.dataTransfer.files);
    }
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    if (e.currentTarget.contains(e.relatedTarget as Node)) return;
    setIsDragging(false);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      onAddFiles(e.target.files);
    }
    e.target.value = '';
  };

  const triggerScenario = async (scenario: MockScenarioId) => {
    setSampleMenuOpen(false);
    setLoadingScenario(scenario);
    try {
      await onLoadScenario(scenario);
    } finally {
      setLoadingScenario(null);
    }
  };

  return (
    <section
      aria-label={mode === 'compare' ? 'Compare systems upload' : 'Check your own photos'}
      className="animate-fade-in-up space-y-8"
    >
      {/* Section Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-2xl space-y-2">
          {embedded ? (
            <h2 className="font-display text-2xl font-extrabold tracking-tight text-[#2E2A3B] sm:text-3xl">
              {mode === 'compare'
                ? 'Compare two systems side by side'
                : 'Check your own photos'}
            </h2>
          ) : (
            <h1 className="font-display text-3xl font-extrabold tracking-tight text-[#2E2A3B] sm:text-4xl">
              {mode === 'compare'
                ? 'Compare two systems side by side'
                : 'Check your own photos'}
            </h1>
          )}
          <p className="text-base leading-relaxed text-[#6F6A7D]">
            {mode === 'compare'
              ? 'Drop 3 to 40 photos and run two diagnostic systems at once to see how their verdicts, advice, and timing compare.'
              : 'Drop 3 to 40 photos of your subject. We check sharpness, lighting, and overlap, then show you exactly which photos to retake.'}
          </p>
        </div>

        {/* Try a sample scenario menu */}
        <div className="relative shrink-0">
          <button
            type="button"
            onClick={() => setSampleMenuOpen((v) => !v)}
            disabled={loadingScenario !== null}
            aria-expanded={sampleMenuOpen}
            aria-haspopup="menu"
            className="inline-flex items-center gap-2 rounded-full border border-[#E6DDD1] bg-[#FFFDF9] px-5 py-2.5 text-sm font-semibold text-[#2E2A3B] shadow-soft transition-all duration-200 hover:-translate-y-0.5 hover:border-[#6A5ACD]/45 hover:text-[#6A5ACD] disabled:opacity-60"
          >
            {loadingScenario ? (
              <>
                <Spinner className="h-4 w-4 text-[#6A5ACD]" />
                <span>Preparing sample...</span>
              </>
            ) : (
              <>
                <CameraIcon className="h-4 w-4 text-[#6A5ACD]" />
                <span>Load a sample set</span>
              </>
            )}
          </button>

          {sampleMenuOpen && (
            <div
              role="menu"
              className="absolute right-0 z-20 mt-2 w-80 rounded-[24px] border border-[#EAE2D7] bg-[#FFFDF9] p-2.5 shadow-soft-lg"
            >
              <p className="px-3 py-1.5 text-xs font-semibold uppercase tracking-wider text-[#6F6A7D]">
                Sample photo sets
              </p>
              {SAMPLE_SCENARIOS.map((sc) => {
                const isSelected = activeScenario === sc.id;
                return (
                  <button
                    key={sc.id}
                    type="button"
                    role="menuitem"
                    onClick={() => triggerScenario(sc.id)}
                    className={`flex w-full flex-col rounded-[18px] px-3.5 py-2.5 text-left transition-colors duration-150 ${
                      isSelected ? 'bg-[#E3DDF7] text-[#2E2A3B]' : 'hover:bg-[#FBF7F1]'
                    }`}
                  >
                    <span className="font-display text-base font-bold text-[#2E2A3B]">
                      {sc.title}
                    </span>
                    <span className="mt-0.5 text-sm text-[#6F6A7D]">{sc.subtitle}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Big, friendly drop area */}
      <div className="space-y-5">
        <div
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          role="button"
          tabIndex={0}
          aria-label="Upload photos by dragging and dropping or clicking to browse"
          className={`group flex cursor-pointer flex-col items-center justify-center rounded-[28px] border-2 border-dashed px-6 py-14 text-center shadow-soft transition-all duration-200 ${
            isDragging
              ? 'border-[#6A5ACD] bg-[#E3DDF7]/45'
              : 'border-[#D9CEEC] bg-[#FFFDF9] hover:-translate-y-0.5 hover:border-[#6A5ACD]/70 hover:bg-[#FAF6FF] hover:shadow-soft-lift'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            multiple
            onChange={handleFileChange}
            className="hidden"
            aria-hidden="true"
          />
          <div className="mb-4 text-[#6A5ACD] transition-transform duration-200 group-hover:-translate-y-0.5">
            <UploadCloudIcon className="h-10 w-10" />
          </div>
          <p className="font-display text-xl font-extrabold text-[#2E2A3B]">
            Drop your photos right here, or{' '}
            <span className="text-[#6A5ACD] underline decoration-[#6A5ACD]/40 underline-offset-4">
              choose files
            </span>
          </p>
          <p className="mt-2 text-base text-[#6F6A7D]">
            JPG, PNG, or WebP · Between 3 and 40 photos (15–30 works best)
          </p>
        </div>

        {/* Count & Warnings bar */}
        {count > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-[22px] border border-[#EAE2D7] bg-[#FFFDF9] px-5 py-3.5 shadow-soft">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center rounded-full bg-[#E3DDF7] px-3.5 py-1 text-sm font-bold text-[#2E2A3B]">
                {count} {count === 1 ? 'photo' : 'photos'} selected
              </span>

              {tooFew && (
                <span
                  role="alert"
                  className="inline-flex items-center gap-1.5 rounded-full bg-[#FBEFC3] px-3.5 py-1 text-sm font-semibold text-[#6B4E00]"
                >
                  <AlertTriangleIcon className="h-4 w-4" />
                  Add at least {MIN_IMAGES - count} more{' '}
                  {MIN_IMAGES - count === 1 ? 'photo' : 'photos'} (minimum {MIN_IMAGES}).
                </span>
              )}

              {tooMany && (
                <span
                  role="alert"
                  className="inline-flex items-center gap-1.5 rounded-full bg-[#F8D4DC] px-3.5 py-1 text-sm font-semibold text-[#8A1F3A]"
                >
                  <AlertTriangleIcon className="h-4 w-4" />
                  Remove {count - MAX_IMAGES} {count - MAX_IMAGES === 1 ? 'photo' : 'photos'} (maximum {MAX_IMAGES}).
                </span>
              )}

              {!tooFew && !tooMany && (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#CFEFE4] px-3.5 py-1 text-sm font-semibold text-[#17503F]">
                  <CheckIcon className="h-4 w-4" />
                  Ready to check
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={onClearPhotos}
              className="text-sm font-semibold text-[#6F6A7D] transition-colors duration-150 hover:text-[#8A1F3A]"
            >
              Clear all
            </button>
          </div>
        )}

        {/* Uploaded thumbnails or clear empty state */}
        {count > 0 ? (
          <div
            aria-label="Uploaded photos"
            className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5"
          >
            {photos.map((photo) => (
              <div
                key={photo.id}
                className="group relative overflow-hidden rounded-[20px] border border-[#EAE2D7] bg-[#FFFDF9] p-2 shadow-soft transition-transform duration-200 hover:-translate-y-0.5"
              >
                <div className="aspect-[4/3] w-full overflow-hidden rounded-[14px] bg-[#F3EDE4]">
                  <img
                    src={photo.url}
                    alt={photo.file.name}
                    loading="lazy"
                    className="h-full w-full object-cover"
                  />
                </div>
                <p
                  className="mt-2 truncate px-1 text-sm font-medium text-[#2E2A3B]"
                  title={photo.file.name}
                >
                  {photo.file.name}
                </p>
                <button
                  type="button"
                  onClick={() => onRemovePhoto(photo.id)}
                  aria-label={`Remove ${photo.file.name}`}
                  className="absolute right-3 top-3 flex h-7 w-7 items-center justify-center rounded-full bg-[#FFFDF9] text-[#2E2A3B] shadow-soft transition-colors duration-150 hover:bg-[#F8D4DC] hover:text-[#8A1F3A]"
                >
                  <XIcon className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded-[24px] border border-[#EFE8DE] bg-[#FFFDF9] px-6 py-6 text-center">
            <p className="text-base font-medium text-[#2E2A3B]">No photos added yet</p>
            <p className="mt-1 text-base text-[#6F6A7D]">
              Drop a batch of photos above or click &ldquo;Load a sample set&rdquo; to try it out.
            </p>
          </div>
        )}
      </div>

      {/* System Choice: Three Soft Cards (or two selects in Compare mode) */}
      <div className="space-y-4">
        <div>
          <h3 className="font-display text-xl font-extrabold text-[#2E2A3B]">
            {mode === 'compare' ? 'Pick two systems to compare' : 'Choose how to check them'}
          </h3>
          <p className="mt-1 text-base text-[#6F6A7D]">
            {mode === 'compare'
              ? 'We will run the same photos through both systems side by side.'
              : 'Pick a faster rule-based check or a deeper AI + 3D test run.'}
          </p>
        </div>

        {systemsLoading ? (
          <div className="grid gap-4 md:grid-cols-3">
            {[0, 1, 2].map((i) => (
              <div
                key={i}
                className="h-36 animate-soft-pulse rounded-[24px] border border-[#EAE2D7] bg-[#FFFDF9]"
              />
            ))}
          </div>
        ) : systemsError ? (
          <div
            role="alert"
            className="rounded-[20px] bg-[#F8D4DC] px-5 py-4 text-base text-[#8A1F3A]"
          >
            {systemsError}
          </div>
        ) : mode === 'single' ? (
          <fieldset className="grid gap-4 md:grid-cols-3">
            <legend className="sr-only">Diagnostic system</legend>
            {systems.map((sys) => {
              const checked = selectedSystem === sys.id;
              const meta = SYSTEM_CARD_META[sys.id] ?? {
                tag: 'Pipeline',
                description: 'Runs this diagnostic pipeline on your uploaded photos.',
                tint: 'bg-[#FCDCCB]/45',
                pill: 'bg-[#FCDCCB] text-[#6B3719]',
              };

              return (
                <label
                  key={sys.id}
                  className={`flex flex-col justify-between rounded-[24px] border p-5 transition-all duration-200 ${
                    !sys.available
                      ? 'cursor-not-allowed border-[#EAE2D7] bg-[#FFFDF9]/75 opacity-70'
                      : checked
                        ? `cursor-pointer border-[#6A5ACD] ${meta.tint} shadow-soft-lift ring-2 ring-[#6A5ACD]/25`
                        : 'cursor-pointer border-[#EAE2D7] bg-[#FFFDF9] shadow-soft hover:-translate-y-0.5 hover:border-[#6A5ACD]/45 hover:shadow-soft-lift'
                  }`}
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`rounded-full px-3 py-0.5 text-xs font-bold ${
                          !sys.available ? 'bg-[#FBEFC3] text-[#6B4E00]' : meta.pill
                        }`}
                      >
                        {!sys.available ? 'Coming soon' : meta.tag}
                      </span>

                      <input
                        type="radio"
                        name="diagnostic-system"
                        value={sys.id}
                        checked={checked}
                        disabled={!sys.available}
                        onChange={() => onSelectSystem(sys.id)}
                        className="h-4 w-4 accent-[#6A5ACD]"
                      />
                    </div>

                    <p className="mt-3.5 font-display text-lg font-extrabold text-[#2E2A3B]">
                      {sys.label}
                    </p>
                    <p className="mt-1.5 text-base leading-relaxed text-[#6F6A7D]">
                      {meta.description}
                    </p>
                  </div>
                </label>
              );
            })}
          </fieldset>
        ) : (
          <div className="grid gap-4 rounded-[24px] border border-[#EAE2D7] bg-[#FFFDF9] p-6 shadow-soft sm:grid-cols-2">
            <div>
              <label
                htmlFor="compare-sys-a"
                className="mb-2 block font-display text-base font-bold text-[#2E2A3B]"
              >
                First system
              </label>
              <select
                id="compare-sys-a"
                value={compareSystemA}
                onChange={(e) => onSelectCompareA(e.target.value)}
                className="w-full rounded-[16px] border border-[#E6DDD1] bg-[#FBF7F1] px-4 py-3 text-base font-medium text-[#2E2A3B] focus:border-[#6A5ACD]"
              >
                {systems.map((s) => (
                  <option key={s.id} value={s.id} disabled={!s.available}>
                    {s.label}
                    {!s.available ? ' (Coming soon)' : ''}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="compare-sys-b"
                className="mb-2 block font-display text-base font-bold text-[#2E2A3B]"
              >
                Second system
              </label>
              <select
                id="compare-sys-b"
                value={compareSystemB}
                onChange={(e) => onSelectCompareB(e.target.value)}
                className="w-full rounded-[16px] border border-[#E6DDD1] bg-[#FBF7F1] px-4 py-3 text-base font-medium text-[#2E2A3B] focus:border-[#6A5ACD]"
              >
                {systems.map((s) => (
                  <option key={s.id} value={s.id} disabled={!s.available}>
                    {s.label}
                    {!s.available ? ' (Coming soon)' : ''}
                  </option>
                ))}
              </select>
            </div>

            {availableSystems.length < 2 && (
              <p className="rounded-[18px] bg-[#FBEFC3] px-4 py-3 text-sm font-medium text-[#6B4E00] sm:col-span-2">
                Compare mode needs at least two available systems. Right now only one system is enabled on this backend.
              </p>
            )}

            {availableSystems.length >= 2 && compareSystemA === compareSystemB && (
              <p className="text-sm font-semibold text-[#6B4E00] sm:col-span-2">
                Pick two different systems to compare.
              </p>
            )}
          </div>
        )}
      </div>

      {/* Submit Error & Primary CTA */}
      {submitError && (
        <div
          role="alert"
          className="rounded-[20px] bg-[#F8D4DC] px-5 py-3.5 text-base font-medium text-[#8A1F3A]"
        >
          {submitError}
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-4">
        <p className="text-sm text-[#6F6A7D]">
          Your photos stay local to this server and are only used for this check.
        </p>

        <button
          type="button"
          onClick={onSubmit}
          disabled={!canSubmit}
          className="inline-flex items-center justify-center gap-2.5 rounded-full bg-[#6A5ACD] px-8 py-3.5 text-base font-semibold text-white shadow-soft transition-all duration-200 hover:-translate-y-0.5 hover:bg-[#5A4BB8] hover:shadow-soft-lift disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:translate-y-0"
        >
          {isSubmitting ? (
            <>
              <Spinner className="h-5 w-5" />
              <span>Uploading photos...</span>
            </>
          ) : mode === 'compare' ? (
            <span>Compare both systems</span>
          ) : (
            <span>Check my photos</span>
          )}
        </button>
      </div>
    </section>
  );
};
