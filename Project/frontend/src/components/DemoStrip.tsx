import React from 'react';
import { DemoInfo, Verdict } from '../api';
import { Spinner } from './Icons';

interface DemoStripProps {
  demos: DemoInfo[];
  loading: boolean;
  error: string | null;
  activeDemoId: string | null;
  runningDemoId: string | null;
  onSelectDemo: (demo: DemoInfo) => void;
  onScrollToUpload: () => void;
}

function getDemoTitle(demo: DemoInfo): string {
  return demo.label || demo.title || demo.name || demo.id;
}

function getDemoCount(demo: DemoInfo): number | null {
  if (typeof demo.n_images === 'number') return demo.n_images;
  if (typeof demo.count === 'number') return demo.count;
  if (Array.isArray(demo.images)) return demo.images.length;
  return null;
}

function dotColor(verdict?: Verdict): string {
  switch (verdict) {
    case 'good':
      return 'bg-[#17503F]';
    case 'borderline':
      return 'bg-[#9A7000]';
    case 'failing':
      return 'bg-[#8A1F3A]';
    default:
      return 'bg-[#6A5ACD]';
  }
}

export const DemoStrip: React.FC<DemoStripProps> = ({
  demos,
  loading,
  error,
  activeDemoId,
  runningDemoId,
  onSelectDemo,
  onScrollToUpload,
}) => {
  if (!loading && !error && demos.length === 0) {
    return null;
  }

  return (
    <section aria-label="Sample demo photo sets" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="font-display text-base font-bold text-[#2E2A3B]">
          Try a sample photo set
        </p>
        <button
          type="button"
          onClick={onScrollToUpload}
          className="text-sm font-semibold text-[#6A5ACD] underline decoration-[#6A5ACD]/35 underline-offset-4 transition-colors duration-200 hover:text-[#5A4BB8]"
        >
          Or check your own photos
        </button>
      </div>

      {loading ? (
        <div className="flex gap-3 overflow-x-auto pb-1 no-scrollbar">
          {[0, 1, 2].map((i) => (
            <div
              key={i}
              className="h-12 w-48 shrink-0 animate-soft-pulse rounded-full border border-[#EAE2D7] bg-[#FFFDF9]"
            />
          ))}
        </div>
      ) : error ? (
        <div
          role="alert"
          className="rounded-[20px] bg-[#FBEFC3] px-5 py-3.5 text-base text-[#6B4E00]"
        >
          {error}
        </div>
      ) : (
        <div className="-mx-4 flex flex-nowrap items-center gap-3 overflow-x-auto px-4 pb-2 no-scrollbar sm:mx-0 sm:flex-wrap sm:px-0">
          {demos.map((demo) => {
            const isActive = activeDemoId === demo.id;
            const isRunning = runningDemoId === demo.id;
            const count = getDemoCount(demo);
            const verdict = demo.verdict ?? demo.expected_verdict;

            return (
              <button
                key={demo.id}
                type="button"
                onClick={() => onSelectDemo(demo)}
                aria-pressed={isActive}
                className={`inline-flex shrink-0 items-center gap-2.5 rounded-full border px-5 py-2.5 text-base font-semibold transition-all duration-200 hover:-translate-y-0.5 ${
                  isActive
                    ? 'border-[#6A5ACD] bg-[#6A5ACD] text-white shadow-soft'
                    : 'border-[#E6DDD1] bg-[#FFFDF9] text-[#2E2A3B] shadow-soft hover:border-[#6A5ACD]/45 hover:shadow-soft-lift'
                }`}
              >
                {isRunning ? (
                  <Spinner className="h-4 w-4 shrink-0" />
                ) : (
                  <span
                    aria-hidden="true"
                    className={`h-2.5 w-2.5 shrink-0 rounded-full ${
                      isActive ? 'bg-white' : dotColor(verdict)
                    }`}
                  />
                )}
                <span className="whitespace-nowrap">{getDemoTitle(demo)}</span>
                {count !== null && (
                  <span
                    className={`rounded-full px-2 py-0.5 text-xs font-semibold ${
                      isActive
                        ? 'bg-white/20 text-white'
                        : 'bg-[#FBF7F1] text-[#6F6A7D]'
                    }`}
                  >
                    {count}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
};
