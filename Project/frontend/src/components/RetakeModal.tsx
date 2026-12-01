import React, { useEffect, useState } from 'react';
import { IS_MOCK } from '../api';
import { generateCleanRetakeFile } from '../sampleData';
import { CameraIcon, CheckIcon, Spinner, UploadCloudIcon, XIcon } from './Icons';
import { UploadedPhoto } from './UploadScreen';

interface RetakeModalProps {
  open: boolean;
  retakeNames: string[];
  photos: UploadedPhoto[];
  onCancel: () => void;
  onConfirmRetakes: (replacements: Map<string, File>) => void;
}

export const RetakeModal: React.FC<RetakeModalProps> = ({
  open,
  retakeNames,
  photos,
  onCancel,
  onConfirmRetakes,
}) => {
  const [replacements, setReplacements] = useState<Map<string, File>>(new Map());
  const [simulating, setSimulating] = useState(false);

  useEffect(() => {
    if (!open) {
      setReplacements(new Map());
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCancel();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onCancel]);

  if (!open) return null;

  const photoMap = new Map(photos.map((p) => [p.file.name, p]));
  const targets =
    retakeNames.length > 0 ? retakeNames : photos.slice(0, 3).map((p) => p.file.name);

  const handleReplaceSingle = (targetName: string, file: File | undefined) => {
    if (!file) return;
    setReplacements((prev) => {
      const next = new Map(prev);
      next.set(targetName, file);
      return next;
    });
  };

  const handleSimulateAll = async () => {
    setSimulating(true);
    try {
      const next = new Map<string, File>();
      for (const name of targets) {
        const cleanFile = await generateCleanRetakeFile(name);
        next.set(name, cleanFile);
      }
      setReplacements(next);
    } finally {
      setSimulating(false);
    }
  };

  const replacedCount = replacements.size;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="retake-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#2E2A3B]/35 p-4"
    >
      <div className="animate-fade-in-up flex max-h-[88vh] w-full max-w-2xl flex-col overflow-hidden rounded-[28px] border border-[#EAE2D7] bg-[#FFFDF9] shadow-soft-lg">
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-[#EFE8DE] px-6 py-5">
          <div>
            <h2
              id="retake-modal-title"
              className="font-display text-xl font-extrabold text-[#2E2A3B]"
            >
              Swap in your retaken photos
            </h2>
            <p className="mt-1 text-base text-[#6F6A7D]">
              Replace the flagged shots below and we will compare your before and after results.
            </p>
          </div>
          <button
            type="button"
            onClick={onCancel}
            aria-label="Close replace photos dialog"
            className="flex h-9 w-9 items-center justify-center rounded-full bg-[#FBF7F1] text-[#6F6A7D] transition-colors duration-150 hover:bg-[#E3DDF7] hover:text-[#2E2A3B]"
          >
            <XIcon className="h-4 w-4" />
          </button>
        </div>

        {/* Mock helper bar */}
        {IS_MOCK && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E6DDD1] bg-[#E3DDF7]/50 px-6 py-3.5">
            <span className="text-sm font-medium text-[#2E2A3B]">
              In sample mode? Generate sharp replacement shots automatically.
            </span>
            <button
              type="button"
              onClick={handleSimulateAll}
              disabled={simulating}
              className="inline-flex items-center gap-1.5 rounded-full bg-[#6A5ACD] px-4 py-1.5 text-sm font-semibold text-white transition-colors duration-150 hover:bg-[#5A4BB8] disabled:opacity-60"
            >
              {simulating ? (
                <>
                  <Spinner className="h-4 w-4" />
                  <span>Generating...</span>
                </>
              ) : (
                <>
                  <CameraIcon className="h-4 w-4" />
                  <span>Simulate clean retakes</span>
                </>
              )}
            </button>
          </div>
        )}

        {/* List of flagged photos */}
        <div className="flex-1 space-y-3 overflow-y-auto px-6 py-5">
          {targets.map((name) => {
            const existing = photoMap.get(name);
            const replacement = replacements.get(name);
            return (
              <div
                key={name}
                className="flex flex-wrap items-center justify-between gap-3 rounded-[20px] bg-[#FBF7F1] p-3.5"
              >
                <div className="flex min-w-0 items-center gap-3.5">
                  <div className="h-14 w-20 shrink-0 overflow-hidden rounded-2xl border border-[#EAE2D7] bg-[#F3EDE4]">
                    {existing && (
                      <img
                        src={existing.url}
                        alt={name}
                        className="h-full w-full object-cover"
                      />
                    )}
                  </div>
                  <div className="min-w-0">
                    <p className="truncate text-base font-semibold text-[#2E2A3B]">{name}</p>
                    {replacement ? (
                      <p className="mt-0.5 inline-flex items-center gap-1 text-sm font-semibold text-[#17503F]">
                        <CheckIcon className="h-4 w-4" />
                        Replaced with {replacement.name}
                      </p>
                    ) : (
                      <p className="mt-0.5 text-sm text-[#6F6A7D]">
                        Waiting for a replacement shot
                      </p>
                    )}
                  </div>
                </div>

                <label className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-[#E6DDD1] bg-[#FFFDF9] px-4 py-2 text-sm font-semibold text-[#2E2A3B] shadow-soft transition-all duration-150 hover:-translate-y-0.5 hover:border-[#6A5ACD]/50 hover:text-[#6A5ACD]">
                  <UploadCloudIcon className="h-4 w-4" />
                  <span>{replacement ? 'Change file' : 'Choose file'}</span>
                  <input
                    type="file"
                    accept="image/*"
                    onChange={(e) => handleReplaceSingle(name, e.target.files?.[0])}
                    className="sr-only"
                  />
                </label>
              </div>
            );
          })}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between gap-3 border-t border-[#EFE8DE] px-6 py-4">
          <span className="text-sm font-medium text-[#6F6A7D]">
            {replacedCount} of {targets.length} replaced
          </span>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={onCancel}
              className="rounded-full border border-[#E6DDD1] bg-[#FFFDF9] px-5 py-2 text-sm font-semibold text-[#2E2A3B] transition-colors duration-150 hover:bg-[#FBF7F1]"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={replacedCount === 0}
              onClick={() => onConfirmRetakes(replacements)}
              className="rounded-full bg-[#6A5ACD] px-6 py-2 text-sm font-semibold text-white shadow-soft transition-all duration-200 hover:-translate-y-0.5 hover:bg-[#5A4BB8] disabled:cursor-not-allowed disabled:opacity-45"
            >
              Re-check photos
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
