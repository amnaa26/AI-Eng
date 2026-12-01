import React from 'react';
import { JobStatus, JobStep } from '../api';
import { formatDuration } from '../utils/format';
import {
  AlertTriangleIcon,
  ArrowLeftIcon,
  CheckIcon,
  MinusCircleIcon,
  RefreshIcon,
  Spinner,
} from './Icons';

interface ProgressTimelineProps {
  title?: string;
  subtitle?: string;
  job: JobStatus | null;
  error: string | null;
  elapsedSeconds: number;
  onRetry: () => void;
  onBack?: () => void;
  compact?: boolean;
}

const DEFAULT_STEPS: JobStep[] = [
  { id: 'validate', label: 'Checking uploads', status: 'running' },
  { id: 'quality', label: 'Quick checks', status: 'pending' },
  { id: 'router', label: 'Choosing next step', status: 'pending' },
  { id: 'reconstruction', label: '3D test run', status: 'pending' },
  { id: 'diagnose', label: 'Writing diagnosis', status: 'pending' },
];

export const ProgressTimeline: React.FC<ProgressTimelineProps> = ({
  title = 'Checking your photos',
  subtitle = 'Updating live every second.',
  job,
  error,
  elapsedSeconds,
  onRetry,
  onBack,
  compact = false,
}) => {
  const steps = job && job.steps.length > 0 ? job.steps : DEFAULT_STEPS;
  const isError = Boolean(error) || job?.status === 'error';

  return (
    <div
      className={`animate-fade-in-up rounded-[28px] border border-[#EAE2D7] bg-[#FFFDF9] shadow-soft ${
        compact ? 'p-6' : 'mx-auto max-w-2xl p-6 sm:p-8'
      }`}
    >
      {/* Header row with running timer */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#EFE8DE] pb-5">
        <div>
          <h2 className="font-display text-xl font-extrabold text-[#2E2A3B]">{title}</h2>
          <p className="mt-1 text-base text-[#6F6A7D]">{subtitle}</p>
        </div>

        <div
          aria-live="polite"
          className="inline-flex items-center gap-2 rounded-full bg-[#E3DDF7] px-4 py-1.5 text-sm font-semibold text-[#2E2A3B]"
        >
          {!isError && job?.status !== 'done' && (
            <span className="h-2 w-2 animate-soft-pulse rounded-full bg-[#6A5ACD]" />
          )}
          <span>{formatDuration(elapsedSeconds)}</span>
        </div>
      </div>

      {/* Skeleton shimmer hint while actively running */}
      {!isError && job?.status !== 'done' && (
        <div className="mt-5 grid grid-cols-3 gap-3" aria-hidden="true">
          <div className="h-2 animate-soft-pulse rounded-full bg-[#E3DDF7]" />
          <div className="h-2 animate-soft-pulse rounded-full bg-[#CFEFE4]" />
          <div className="h-2 animate-soft-pulse rounded-full bg-[#FCDCCB]" />
        </div>
      )}

      {/* Vertical timeline */}
      <ol className="mt-6 space-y-0" aria-label="Diagnostic steps">
        {steps.map((step, index) => {
          const isLast = index === steps.length - 1;
          const isSkipped = step.status === 'skipped';
          const isDone = step.status === 'done';
          const isRunning = step.status === 'running';
          const isStepError = step.status === 'error';

          return (
            <li key={step.id} className="relative flex gap-4 pb-6 last:pb-0">
              {!isLast && (
                <span
                  aria-hidden="true"
                  className={`absolute left-[15px] top-8 h-[calc(100%-24px)] w-0.5 transition-colors duration-200 ${
                    isDone ? 'bg-[#CFEFE4]' : 'bg-[#EAE2D7]'
                  }`}
                />
              )}

              <div className="relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full">
                {isDone && (
                  <span className="flex h-8 w-8 items-center justify-center rounded-full bg-[#CFEFE4] text-[#17503F]">
                    <CheckIcon className="h-4 w-4" />
                  </span>
                )}
                {isRunning && (
                  <span className="flex h-8 w-8 items-center justify-center rounded-full bg-[#E3DDF7] text-[#6A5ACD]">
                    <Spinner className="h-4 w-4" />
                  </span>
                )}
                {step.status === 'pending' && (
                  <span className="flex h-8 w-8 items-center justify-center rounded-full border border-[#E6DDD1] bg-[#FBF7F1]">
                    <span className="h-2 w-2 rounded-full bg-[#C9C1B5]" />
                  </span>
                )}
                {isSkipped && (
                  <span className="flex h-8 w-8 items-center justify-center rounded-full bg-[#F3EDE4] text-[#6F6A7D]">
                    <MinusCircleIcon className="h-4 w-4" />
                  </span>
                )}
                {isStepError && (
                  <span className="flex h-8 w-8 items-center justify-center rounded-full bg-[#F8D4DC] text-[#8A1F3A]">
                    <AlertTriangleIcon className="h-4 w-4" />
                  </span>
                )}
              </div>

              <div className="min-w-0 flex-1 pt-0.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span
                    className={`text-base font-semibold ${
                      isSkipped
                        ? 'text-[#6F6A7D] line-through decoration-[#C9C1B5]'
                        : isStepError
                          ? 'text-[#8A1F3A]'
                          : isRunning
                            ? 'text-[#6A5ACD]'
                            : isDone
                              ? 'text-[#2E2A3B]'
                              : 'text-[#6F6A7D]'
                    }`}
                  >
                    {step.label}
                  </span>

                  <span className="rounded-full bg-[#FBF7F1] px-2.5 py-0.5 text-sm font-medium text-[#6F6A7D]">
                    {isDone && step.seconds != null
                      ? formatDuration(step.seconds)
                      : isRunning
                        ? 'Working...'
                        : isSkipped
                          ? 'Skipped'
                          : isStepError
                            ? 'Error'
                            : 'Queued'}
                  </span>
                </div>

                {step.summary && (
                  <p
                    className={`mt-1 text-sm leading-relaxed ${
                      isStepError ? 'text-[#8A1F3A]' : 'text-[#6F6A7D]'
                    }`}
                  >
                    {step.summary}
                  </p>
                )}
              </div>
            </li>
          );
        })}
      </ol>

      {/* Error banner & recovery actions */}
      {isError && (
        <div role="alert" className="mt-6 rounded-[20px] bg-[#F8D4DC] p-5 text-[#8A1F3A]">
          <div className="flex items-start gap-3">
            <AlertTriangleIcon className="mt-1 h-5 w-5 shrink-0" />
            <div className="flex-1 space-y-3">
              <div>
                <p className="font-display text-base font-bold">
                  Something went wrong during checking
                </p>
                <p className="mt-1 text-base">
                  {error ?? job?.error ?? 'An unexpected error occurred.'}
                </p>
              </div>
              <div className="flex flex-wrap gap-2.5">
                <button
                  type="button"
                  onClick={onRetry}
                  className="inline-flex items-center gap-2 rounded-full bg-[#6A5ACD] px-4 py-2 text-sm font-semibold text-white shadow-soft transition-all duration-200 hover:-translate-y-0.5 hover:bg-[#5A4BB8]"
                >
                  <RefreshIcon className="h-4 w-4" />
                  <span>Try again</span>
                </button>
                {onBack && (
                  <button
                    type="button"
                    onClick={onBack}
                    className="inline-flex items-center gap-2 rounded-full bg-[#FFFDF9] px-4 py-2 text-sm font-semibold text-[#2E2A3B] shadow-soft transition-all duration-200 hover:-translate-y-0.5"
                  >
                    <ArrowLeftIcon className="h-4 w-4" />
                    <span>Back to photos</span>
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
