import React from 'react';
import { JobResult, SystemInfo } from '../api';
import { UseJobResult } from '../hooks/useJob';
import {
  formatCause,
  formatDuration,
  formatToolName,
  formatVerdict,
} from '../utils/format';
import { ArrowLeftIcon } from './Icons';
import { ProgressTimeline } from './ProgressTimeline';
import { CauseChip, VerdictPill } from './VerdictBadge';

interface CompareViewProps {
  systemA: SystemInfo | undefined;
  systemB: SystemInfo | undefined;
  jobA: UseJobResult;
  jobB: UseJobResult;
  onBack: () => void;
}

const DiffBadge: React.FC<{ differs: boolean }> = ({ differs }) => {
  if (!differs) return null;
  return (
    <span className="rounded-full bg-[#FBEFC3] px-2.5 py-0.5 text-xs font-bold text-[#6B4E00]">
      Differs
    </span>
  );
};

interface CompareColumnProps {
  label: string;
  systemId: string;
  result: JobResult;
  other: JobResult;
}

const CompareColumn: React.FC<CompareColumnProps> = ({
  label,
  systemId,
  result,
  other,
}) => {
  const { diagnosis, recon, total_seconds } = result;
  const verdictDiff = diagnosis.verdict !== other.diagnosis.verdict;
  const causeDiff = diagnosis.cause !== other.diagnosis.cause;
  const adviceDiff = diagnosis.advice !== other.diagnosis.advice;
  const timeDiff = Math.abs(total_seconds - other.total_seconds) >= 0.5;
  const faster = total_seconds < other.total_seconds;

  return (
    <article className="flex flex-col rounded-[28px] border border-[#EAE2D7] bg-[#FFFDF9] p-6 shadow-soft sm:p-7">
      {/* System header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#EFE8DE] pb-4">
        <div>
          <h2 className="font-display text-xl font-extrabold text-[#2E2A3B]">{label}</h2>
          <p className="text-sm text-[#6F6A7D]">{systemId}</p>
        </div>

        <div className="flex items-center gap-2">
          {timeDiff && faster && (
            <span className="rounded-full bg-[#CFEFE4] px-3 py-1 text-xs font-bold text-[#17503F]">
              Faster
            </span>
          )}
          <span
            className={`rounded-full px-3 py-1 text-sm font-semibold ${
              timeDiff
                ? 'bg-[#FBEFC3] text-[#6B4E00]'
                : 'bg-[#FBF7F1] text-[#6F6A7D]'
            }`}
          >
            {formatDuration(total_seconds)}
          </span>
        </div>
      </div>

      {/* Verdict */}
      <div
        className={`mt-5 rounded-[20px] p-4 ${
          verdictDiff ? 'bg-[#FBEFC3]/55' : 'bg-[#FBF7F1]'
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-[#6F6A7D]">
            Verdict
          </span>
          <DiffBadge differs={verdictDiff} />
        </div>
        <div className="mt-2.5">
          <VerdictPill verdict={diagnosis.verdict} size="lg" />
        </div>
      </div>

      {/* Cause */}
      <div
        className={`mt-3.5 rounded-[20px] p-4 ${
          causeDiff ? 'bg-[#FBEFC3]/55' : 'bg-[#FBF7F1]'
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-[#6F6A7D]">
            Main cause
          </span>
          <DiffBadge differs={causeDiff} />
        </div>
        <div className="mt-2.5 flex flex-wrap items-center gap-2.5">
          <CauseChip cause={diagnosis.cause} />
          <span className="text-sm text-[#6F6A7D]">
            {diagnosis.retake_images.length} flagged to retake
          </span>
        </div>
      </div>

      {/* Advice */}
      <div
        className={`mt-3.5 flex-1 rounded-[20px] p-4 ${
          adviceDiff ? 'bg-[#FBEFC3]/55' : 'bg-[#FBF7F1]'
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-[#6F6A7D]">
            Advice
          </span>
          <DiffBadge differs={adviceDiff} />
        </div>
        <p className="mt-2 text-base leading-relaxed text-[#2E2A3B]">
          {diagnosis.advice}
        </p>
        {result.note && (
          <p
            role="status"
            className="mt-3 rounded-2xl bg-[#FBEFC3] px-3.5 py-2 text-sm font-medium text-[#6B4E00]"
          >
            {result.note}
          </p>
        )}
      </div>

      {/* Evidence */}
      <div className="mt-5 border-t border-[#EFE8DE] pt-5">
        <p className="text-xs font-semibold uppercase tracking-wider text-[#6F6A7D]">
          Evidence
        </p>
        <ul className="mt-2.5 space-y-2">
          {diagnosis.evidence.map((line, i) => (
            <li
              key={i}
              className="flex items-start gap-2.5 text-base leading-relaxed text-[#2E2A3B]"
            >
              <span className="mt-2 h-2 w-2 shrink-0 rounded-full bg-[#6A5ACD]" />
              <span>{line}</span>
            </li>
          ))}
        </ul>
      </div>

      {/* Tools & Recon summary */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-2 border-t border-[#EFE8DE] pt-4 text-sm text-[#6F6A7D]">
        <div className="flex flex-wrap gap-1.5">
          {diagnosis.tools_used.map((t) => (
            <span
              key={t}
              className="rounded-full bg-[#FBF7F1] px-3 py-1 text-xs font-semibold text-[#2E2A3B]"
            >
              {formatToolName(t)}
            </span>
          ))}
        </div>
        {recon ? (
          <span className="font-medium text-[#2E2A3B]">
            {recon.registered}/{recon.total} aligned · {recon.points3D.toLocaleString()} pts
          </span>
        ) : (
          <span>No 3D test run</span>
        )}
      </div>
    </article>
  );
};

export const CompareView: React.FC<CompareViewProps> = ({
  systemA,
  systemB,
  jobA,
  jobB,
  onBack,
}) => {
  const resultA = jobA.job?.result ?? null;
  const resultB = jobB.job?.result ?? null;
  const bothDone = Boolean(resultA && resultB);

  const labelA = systemA?.label ?? 'First system';
  const labelB = systemB?.label ?? 'Second system';

  const summaryDiffs: string[] = [];
  if (resultA && resultB) {
    if (resultA.diagnosis.verdict !== resultB.diagnosis.verdict) {
      summaryDiffs.push(
        `Verdict differs (${formatVerdict(resultA.diagnosis.verdict)} vs ${formatVerdict(
          resultB.diagnosis.verdict
        )})`
      );
    }
    if (resultA.diagnosis.cause !== resultB.diagnosis.cause) {
      summaryDiffs.push(
        `Cause differs (${formatCause(resultA.diagnosis.cause)} vs ${formatCause(
          resultB.diagnosis.cause
        )})`
      );
    }
    const dt = Math.abs(resultA.total_seconds - resultB.total_seconds);
    if (dt >= 0.5) {
      summaryDiffs.push(`Time difference: ${formatDuration(dt)}`);
    }
  }

  return (
    <div className="animate-fade-in-up space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          onClick={onBack}
          className="inline-flex items-center gap-2 rounded-full border border-[#E6DDD1] bg-[#FFFDF9] px-4 py-2 text-sm font-semibold text-[#2E2A3B] shadow-soft transition-all duration-200 hover:-translate-y-0.5 hover:border-[#6A5ACD]/45 hover:text-[#6A5ACD]"
        >
          <ArrowLeftIcon className="h-4 w-4" />
          <span>Back to photos</span>
        </button>

        {bothDone && (
          <div className="flex flex-wrap items-center gap-2">
            {summaryDiffs.length > 0 ? (
              summaryDiffs.map((d) => (
                <span
                  key={d}
                  className="rounded-full bg-[#FBEFC3] px-4 py-1.5 text-sm font-semibold text-[#6B4E00]"
                >
                  {d}
                </span>
              ))
            ) : (
              <span className="rounded-full bg-[#CFEFE4] px-4 py-1.5 text-sm font-semibold text-[#17503F]">
                Both systems agreed on the verdict and cause
              </span>
            )}
          </div>
        )}
      </div>

      {!bothDone ? (
        <div className="grid gap-6 lg:grid-cols-2">
          <ProgressTimeline
            compact
            title={labelA}
            subtitle={`Running ${systemA?.id ?? 'first system'}`}
            job={jobA.job}
            error={jobA.error}
            elapsedSeconds={jobA.elapsedSeconds}
            onRetry={jobA.retry}
          />
          <ProgressTimeline
            compact
            title={labelB}
            subtitle={`Running ${systemB?.id ?? 'second system'}`}
            job={jobB.job}
            error={jobB.error}
            elapsedSeconds={jobB.elapsedSeconds}
            onRetry={jobB.retry}
          />
        </div>
      ) : (
        resultA &&
        resultB && (
          <div className="grid gap-6 lg:grid-cols-2">
            <CompareColumn
              label={labelA}
              systemId={resultA.diagnosis.system}
              result={resultA}
              other={resultB}
            />
            <CompareColumn
              label={labelB}
              systemId={resultB.diagnosis.system}
              result={resultB}
              other={resultA}
            />
          </div>
        )
      )}
    </div>
  );
};
