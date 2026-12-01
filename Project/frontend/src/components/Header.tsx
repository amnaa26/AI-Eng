import React from 'react';
import { IS_MOCK } from '../api';
import { ColumnsIcon, LogoMark } from './Icons';

export type AppMode = 'single' | 'compare';

interface HeaderProps {
  mode: AppMode;
  onModeChange: (mode: AppMode) => void;
  onGoHome: () => void;
  canReset: boolean;
}

export const Header: React.FC<HeaderProps> = ({
  mode,
  onModeChange,
  onGoHome,
  canReset,
}) => {
  return (
    <header className="border-b border-[#EAE2D7] bg-[#FBF7F1]">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6 lg:px-8">
        <button
          type="button"
          onClick={onGoHome}
          className="group flex items-center gap-3 rounded-2xl py-1 pr-2 text-left transition-transform duration-200 hover:-translate-y-0.5"
          aria-label="SFM-Triage home"
        >
          <span className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#E3DDF7] text-[#6A5ACD] shadow-soft transition-colors duration-200 group-hover:bg-[#6A5ACD] group-hover:text-white">
            <LogoMark className="h-5 w-5" />
          </span>
          <div>
            <div className="flex items-center gap-2.5">
              <span className="font-display text-xl font-extrabold tracking-tight text-[#2E2A3B]">
                SFM-Triage
              </span>
              {IS_MOCK && (
                <span className="rounded-full bg-[#E3DDF7] px-2.5 py-0.5 text-xs font-semibold text-[#2E2A3B]">
                  Sample mode
                </span>
              )}
            </div>
            <p className="hidden text-sm text-[#6F6A7D] sm:block">
              Photo checkup before 3D reconstruction
            </p>
          </div>
        </button>

        <div className="flex items-center gap-3">
          <nav
            aria-label="View mode"
            className="flex rounded-full border border-[#E6DDD1] bg-[#FFFDF9] p-1 shadow-soft"
          >
            <button
              type="button"
              onClick={() => onModeChange('single')}
              aria-pressed={mode === 'single'}
              className={`rounded-full px-4 py-2 text-sm font-semibold transition-all duration-200 ${
                mode === 'single'
                  ? 'bg-[#6A5ACD] text-white shadow-soft'
                  : 'text-[#6F6A7D] hover:text-[#2E2A3B]'
              }`}
            >
              Diagnose
            </button>
            <button
              type="button"
              onClick={() => onModeChange('compare')}
              aria-pressed={mode === 'compare'}
              className={`inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-sm font-semibold transition-all duration-200 ${
                mode === 'compare'
                  ? 'bg-[#6A5ACD] text-white shadow-soft'
                  : 'text-[#6F6A7D] hover:text-[#2E2A3B]'
              }`}
            >
              <ColumnsIcon className="h-4 w-4" />
              <span>Compare</span>
            </button>
          </nav>

          {canReset && (
            <button
              type="button"
              onClick={onGoHome}
              className="hidden rounded-full border border-[#E6DDD1] bg-[#FFFDF9] px-4 py-2 text-sm font-semibold text-[#2E2A3B] shadow-soft transition-all duration-200 hover:-translate-y-0.5 hover:border-[#6A5ACD]/40 hover:text-[#6A5ACD] sm:inline-flex"
            >
              Back to home
            </button>
          )}
        </div>
      </div>
    </header>
  );
};
