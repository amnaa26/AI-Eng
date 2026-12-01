import React, { useEffect } from 'react';
import { ImageStat } from '../api';
import { explainImageMetrics, MetricExplanation } from '../utils/format';
import { XIcon } from './Icons';

interface PhotoInspectorProps {
  stat: ImageStat | null;
  imageUrl?: string;
  isBlurry: boolean;
  isDark: boolean;
  isIsolated: boolean;
  isRetake: boolean;
  onClose: () => void;
}

const MetricCard: React.FC<{ metric: MetricExplanation }> = ({ metric }) => {
  const barColor =
    metric.status === 'good'
      ? 'bg-[#42987C]'
      : metric.status === 'warn'
        ? 'bg-[#C49222]'
        : 'bg-[#C94A5B]';

  const pillColor =
    metric.status === 'good'
      ? 'bg-[#CFEFE4] text-[#17503F]'
      : metric.status === 'warn'
        ? 'bg-[#FBEFC3] text-[#6B4E00]'
        : 'bg-[#F8D4DC] text-[#8A1F3A]';

  return (
    <div className="rounded-[20px] bg-[#FBF7F1] p-4">
      <div className="flex items-center justify-between gap-2">
        <span className="font-display text-sm font-bold text-[#2E2A3B]">{metric.label}</span>
        <span className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${pillColor}`}>
          {metric.valueText}
        </span>
      </div>
      <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-[#EAE2D7]">
        <div
          className={`h-full rounded-full transition-all duration-200 ${barColor}`}
          style={{ width: `${metric.percent}%` }}
        />
      </div>
      <p className="mt-2.5 text-sm leading-relaxed text-[#6F6A7D]">{metric.explanation}</p>
    </div>
  );
};

export const PhotoInspector: React.FC<PhotoInspectorProps> = ({
  stat,
  imageUrl,
  isBlurry,
  isDark,
  isIsolated,
  isRetake,
  onClose,
}) => {
  useEffect(() => {
    if (!stat) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [stat, onClose]);

  if (!stat) return null;

  const explained = explainImageMetrics(stat);

  return (
    <aside
      aria-label={`Photo inspection for ${stat.name}`}
      className="animate-slide-in-right sticky top-6 rounded-[28px] border border-[#EAE2D7] bg-[#FFFDF9] p-6 shadow-soft"
    >
      <div className="flex items-start justify-between gap-3 pb-4">
        <div className="min-w-0">
          <p className="text-xs font-semibold uppercase tracking-wider text-[#6F6A7D]">
            Photo details
          </p>
          <h3
            className="mt-0.5 truncate font-display text-lg font-extrabold text-[#2E2A3B]"
            title={stat.name}
          >
            {stat.name}
          </h3>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close photo inspector"
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#FBF7F1] text-[#6F6A7D] transition-colors duration-200 hover:bg-[#E3DDF7] hover:text-[#2E2A3B]"
        >
          <XIcon className="h-4 w-4" />
        </button>
      </div>

      {imageUrl && (
        <div className="overflow-hidden rounded-[20px] border border-[#EAE2D7] bg-[#FBF7F1]">
          <img src={imageUrl} alt={stat.name} className="aspect-[4/3] w-full object-cover" />
        </div>
      )}

      <div className="mt-4 flex flex-wrap gap-2">
        {isRetake && (
          <span className="rounded-full bg-[#F8D4DC] px-3 py-1 text-xs font-bold text-[#8A1F3A]">
            Retake
          </span>
        )}
        {isBlurry && (
          <span className="rounded-full bg-[#F8D4DC] px-3 py-1 text-xs font-semibold text-[#8A1F3A]">
            Blurry
          </span>
        )}
        {isDark && (
          <span className="rounded-full bg-[#E3DDF7] px-3 py-1 text-xs font-semibold text-[#2E2A3B]">
            Dark
          </span>
        )}
        {isIsolated && (
          <span className="rounded-full bg-[#FBEFC3] px-3 py-1 text-xs font-semibold text-[#6B4E00]">
            Isolated
          </span>
        )}
        {!isRetake && !isBlurry && !isDark && !isIsolated && (
          <span className="rounded-full bg-[#CFEFE4] px-3 py-1 text-xs font-semibold text-[#17503F]">
            Looks good
          </span>
        )}
      </div>

      <div className="mt-4 space-y-3">
        <MetricCard metric={explained.sharpness} />
        <MetricCard metric={explained.brightness} />
        <MetricCard metric={explained.overlap} />
      </div>
    </aside>
  );
};
