import React from 'react';
import { Cause, Verdict } from '../api';
import { formatCause, formatVerdict } from '../utils/format';

export const verdictPillClasses = (verdict: Verdict): string => {
  switch (verdict) {
    case 'good':
      return 'bg-[#CFEFE4] text-[#17503F]';
    case 'borderline':
      return 'bg-[#FBEFC3] text-[#6B4E00]';
    case 'failing':
      return 'bg-[#F8D4DC] text-[#8A1F3A]';
  }
};

export const verdictDotColor = (verdict: Verdict): string => {
  switch (verdict) {
    case 'good':
      return 'bg-[#17503F]';
    case 'borderline':
      return 'bg-[#9A7000]';
    case 'failing':
      return 'bg-[#8A1F3A]';
  }
};

export const verdictTextColor = (verdict: Verdict): string => {
  switch (verdict) {
    case 'good':
      return 'text-[#17503F]';
    case 'borderline':
      return 'text-[#6B4E00]';
    case 'failing':
      return 'text-[#8A1F3A]';
  }
};

export const verdictSurfaceBorder = (verdict: Verdict): string => {
  switch (verdict) {
    case 'good':
      return 'border-[#CFEFE4]';
    case 'borderline':
      return 'border-[#FBEFC3]';
    case 'failing':
      return 'border-[#F8D4DC]';
  }
};

interface VerdictPillProps {
  verdict: Verdict;
  size?: 'sm' | 'md' | 'lg';
}

export const VerdictPill: React.FC<VerdictPillProps> = ({ verdict, size = 'lg' }) => {
  const sizeClasses =
    size === 'lg'
      ? 'px-4 py-1.5 text-base font-extrabold gap-2.5'
      : size === 'md'
        ? 'px-3.5 py-1 text-sm font-bold gap-2'
        : 'px-3 py-0.5 text-xs font-bold gap-1.5';

  const dotSize = size === 'lg' ? 'h-2.5 w-2.5' : 'h-2 w-2';

  return (
    <span
      className={`inline-flex items-center rounded-full font-display tracking-tight ${sizeClasses} ${verdictPillClasses(
        verdict
      )}`}
    >
      <span className={`${dotSize} rounded-full ${verdictDotColor(verdict)}`} aria-hidden="true" />
      <span>{formatVerdict(verdict)}</span>
    </span>
  );
};

interface CauseChipProps {
  cause: Cause;
}

export const CauseChip: React.FC<CauseChipProps> = ({ cause }) => {
  const styles =
    cause === 'none'
      ? 'bg-[#CFEFE4] text-[#17503F]'
      : cause === 'blur' || cause === 'other'
        ? 'bg-[#F8D4DC] text-[#8A1F3A]'
        : cause === 'dark'
          ? 'bg-[#E3DDF7] text-[#2E2A3B]'
          : cause === 'low_overlap'
            ? 'bg-[#FBEFC3] text-[#6B4E00]'
            : 'bg-[#FCDCCB] text-[#6B3719]';

  return (
    <span
      className={`inline-flex items-center rounded-full px-3.5 py-1 text-sm font-semibold ${styles}`}
    >
      {formatCause(cause)}
    </span>
  );
};
