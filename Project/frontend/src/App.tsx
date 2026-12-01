import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  API_BASE_URL,
  ApiError,
  createDemoJob,
  createJob,
  DemoInfo,
  getDemos,
  getSystems,
  IS_MOCK,
  JobResult,
  MockScenarioId,
  SystemInfo,
} from './api';
import { CompareView } from './components/CompareView';
import { DemoStrip } from './components/DemoStrip';
import { AppMode, Header } from './components/Header';
import { ProgressTimeline } from './components/ProgressTimeline';
import { ResultScreen } from './components/ResultScreen';
import { RetakeModal } from './components/RetakeModal';
import { UploadedPhoto, UploadScreen } from './components/UploadScreen';
import { useJob } from './hooks/useJob';
import { generateSampleFiles } from './sampleData';

type ViewStage = 'upload' | 'running' | 'compare';

let photoIdCounter = 0;

function makeUploadedPhoto(file: File): UploadedPhoto {
  photoIdCounter += 1;
  return {
    id: `photo_${photoIdCounter}_${file.name}`,
    file,
    url: URL.createObjectURL(file),
  };
}

function resolveMediaUrl(url: string): string {
  if (/^(https?:|blob:|data:)/i.test(url)) return url;
  return `${API_BASE_URL}${url.startsWith('/') ? '' : '/'}${url}`;
}

export const App: React.FC = () => {
  const [mode, setMode] = useState<AppMode>('single');
  const [stage, setStage] = useState<ViewStage>('upload');

  // Uploaded photos state with URL cleanup tracking
  const [photos, setPhotos] = useState<UploadedPhoto[]>([]);
  const photosRef = useRef<UploadedPhoto[]>([]);
  photosRef.current = photos;

  const [activeScenario, setActiveScenario] = useState<MockScenarioId | null>(null);

  // Systems state from GET /api/systems
  const [systems, setSystems] = useState<SystemInfo[]>([]);
  const [systemsLoading, setSystemsLoading] = useState(true);
  const [systemsError, setSystemsError] = useState<string | null>(null);
  const [selectedSystem, setSelectedSystem] = useState('baseline');
  const selectedSystemRef = useRef(selectedSystem);
  selectedSystemRef.current = selectedSystem;
  const [compareSystemA, setCompareSystemA] = useState('baseline');
  const [compareSystemB, setCompareSystemB] = useState('agent_recon');

  // Demos state from GET /api/demos (auto-loads first demo on Home page)
  const [demos, setDemos] = useState<DemoInfo[]>([]);
  const [demosLoading, setDemosLoading] = useState(true);
  const [demosError, setDemosError] = useState<string | null>(null);
  const [activeDemoId, setActiveDemoId] = useState<string | null>(null);
  const [demoJobId, setDemoJobId] = useState<string | null>(null);
  const [demoStartError, setDemoStartError] = useState<string | null>(null);
  const [demoPhotoUrls, setDemoPhotoUrls] = useState<Record<string, string>>({});
  const demoBlobUrlsRef = useRef<string[]>([]);
  const didAutoLoadDemoRef = useRef(false);
  const uploadSectionRef = useRef<HTMLDivElement | null>(null);

  // Submission & job state for user uploads
  const [isSubmitting, setIsSubmitting] = useState(false);
  // Set synchronously, so a fast double click cannot start a second upload before the button re-renders disabled.
  const submittingRef = useRef(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const [singleJobId, setSingleJobId] = useState<string | null>(null);
  const [previousResult, setPreviousResult] = useState<JobResult | null>(null);
  const [retakeOpen, setRetakeOpen] = useState(false);

  const [compareJobIdA, setCompareJobIdA] = useState<string | null>(null);
  const [compareJobIdB, setCompareJobIdB] = useState<string | null>(null);

  const demoJob = useJob(demoJobId);
  const singleJob = useJob(singleJobId);
  const compareJobA = useJob(compareJobIdA);
  const compareJobB = useJob(compareJobIdB);

  // Revoke all object URLs on unmount
  useEffect(() => {
    return () => {
      for (const p of photosRef.current) {
        URL.revokeObjectURL(p.url);
      }
      for (const url of demoBlobUrlsRef.current) {
        URL.revokeObjectURL(url);
      }
    };
  }, []);

  // Load available diagnostic systems
  useEffect(() => {
    const controller = new AbortController();
    setSystemsLoading(true);
    setSystemsError(null);

    getSystems(controller.signal)
      .then((list) => {
        if (controller.signal.aborted) return;
        setSystems(list);
        const available = list.filter((s) => s.available);
        if (available.length > 0) {
          setSelectedSystem(available[0].id);
          setCompareSystemA(available[0].id);
        }
        if (available.length > 1) {
          setCompareSystemB(available[1].id);
        } else if (list.length > 1) {
          setCompareSystemB(list[1].id);
        }
        setSystemsLoading(false);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setSystemsError(
          err instanceof Error ? err.message : 'Could not load available systems.'
        );
        setSystemsLoading(false);
      });

    return () => controller.abort();
  }, []);

  const runDemo = useCallback(async (demo: DemoInfo, systemId?: string) => {
    setActiveDemoId(demo.id);
    setDemoStartError(null);
    setDemoJobId(null);

    for (const url of demoBlobUrlsRef.current) {
      URL.revokeObjectURL(url);
    }
    demoBlobUrlsRef.current = [];

    if (demo.images && demo.images.length > 0) {
      const mapped: Record<string, string> = {};
      for (const img of demo.images) {
        mapped[img.name] = resolveMediaUrl(img.url);
      }
      setDemoPhotoUrls(mapped);
    } else if (IS_MOCK && demo.scenario) {
      setDemoPhotoUrls({});
      generateSampleFiles(demo.scenario)
        .then((files) => {
          const mapped: Record<string, string> = {};
          const created: string[] = [];
          for (const f of files) {
            const url = URL.createObjectURL(f);
            mapped[f.name] = url;
            created.push(url);
          }
          demoBlobUrlsRef.current = created;
          setDemoPhotoUrls(mapped);
        })
        .catch(() => {
          // Non-fatal: grid still renders metrics without thumbnails
        });
    } else {
      setDemoPhotoUrls({});
    }

    try {
      const res = await createDemoJob(demo.id, systemId ?? selectedSystemRef.current);
      setDemoJobId(res.job_id);
    } catch (err) {
      setDemoStartError(
        err instanceof ApiError ? err.message : 'Could not start the selected demo.'
      );
    }
  }, []);

  // Load demos from GET /api/demos and auto-run the first demo on initial mount
  useEffect(() => {
    const controller = new AbortController();
    setDemosLoading(true);
    setDemosError(null);

    getDemos(controller.signal)
      .then((list) => {
        if (controller.signal.aborted) return;
        setDemos(list);
        setDemosLoading(false);
        if (list.length > 0 && !didAutoLoadDemoRef.current) {
          didAutoLoadDemoRef.current = true;
          void runDemo(list[0], 'baseline');
        }
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setDemosError(
          err instanceof Error ? err.message : 'Could not load demo photo sets.'
        );
        setDemosLoading(false);
      });

    return () => controller.abort();
  }, [runDemo]);

  const handleAddFiles = useCallback((incoming: FileList | File[]) => {
    const arr = Array.from(incoming).filter(
      (f) =>
        f.type.startsWith('image/') || /\.(jpe?g|png|webp|bmp|tiff?)$/i.test(f.name)
    );
    if (arr.length === 0) return;
    setActiveScenario(null);
    setSubmitError(null);
    setPhotos((prev) => [...prev, ...arr.map(makeUploadedPhoto)]);
  }, []);

  const handleRemovePhoto = useCallback((id: string) => {
    setPhotos((prev) => {
      const target = prev.find((p) => p.id === id);
      if (target) URL.revokeObjectURL(target.url);
      return prev.filter((p) => p.id !== id);
    });
  }, []);

  const handleClearPhotos = useCallback(() => {
    setPhotos((prev) => {
      for (const p of prev) URL.revokeObjectURL(p.url);
      return [];
    });
    setActiveScenario(null);
    setSubmitError(null);
  }, []);

  const handleLoadScenario = useCallback(async (scenario: MockScenarioId) => {
    setSubmitError(null);
    const files = await generateSampleFiles(scenario);
    setPhotos((prev) => {
      for (const p of prev) URL.revokeObjectURL(p.url);
      return files.map(makeUploadedPhoto);
    });
    setActiveScenario(scenario);
  }, []);

  const handleGoHome = useCallback(() => {
    setStage('upload');
    setSingleJobId(null);
    setCompareJobIdA(null);
    setCompareJobIdB(null);
    setPreviousResult(null);
    setSubmitError(null);
    setRetakeOpen(false);
  }, []);

  const handleModeChange = useCallback(
    (nextMode: AppMode) => {
      setMode(nextMode);
      if (stage !== 'upload') {
        handleGoHome();
      }
    },
    [stage, handleGoHome]
  );

  const handleScrollToUpload = useCallback(() => {
    uploadSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, []);

  const handleSubmit = useCallback(async () => {
    if (photos.length < 3 || photos.length > 40) return;
    if (submittingRef.current) return;
    submittingRef.current = true;
    setIsSubmitting(true);
    setSubmitError(null);
    const files = photos.map((p) => p.file);

    try {
      if (mode === 'single') {
        setPreviousResult(null);
        const res = await createJob(files, selectedSystem, {
          scenarioHint: activeScenario ?? undefined,
        });
        setSingleJobId(res.job_id);
        setStage('running');
        window.scrollTo({ top: 0, behavior: 'smooth' });
      } else {
        const [resA, resB] = await Promise.all([
          createJob(files, compareSystemA, {
            scenarioHint: activeScenario ?? undefined,
          }),
          createJob(files, compareSystemB, {
            scenarioHint: activeScenario ?? undefined,
          }),
        ]);
        setCompareJobIdA(resA.job_id);
        setCompareJobIdB(resB.job_id);
        setStage('compare');
        window.scrollTo({ top: 0, behavior: 'smooth' });
      }
    } catch (err) {
      setSubmitError(
        err instanceof ApiError
          ? err.message
          : 'Failed to submit photos. Please try again.'
      );
    } finally {
      submittingRef.current = false;
      setIsSubmitting(false);
    }
  }, [
    photos,
    mode,
    selectedSystem,
    compareSystemA,
    compareSystemB,
    activeScenario,
  ]);

  const handleConfirmRetakes = useCallback(
    async (replacements: Map<string, File>) => {
      if (submittingRef.current) return;
      submittingRef.current = true;
      setRetakeOpen(false);
      const currentResult = singleJob.job?.result ?? null;
      if (currentResult) {
        setPreviousResult(currentResult);
      }

      const updatedPhotos: UploadedPhoto[] = photos.map((photo) => {
        const replacement = replacements.get(photo.file.name);
        if (!replacement) return photo;
        URL.revokeObjectURL(photo.url);
        return makeUploadedPhoto(replacement);
      });
      setPhotos(updatedPhotos);

      setIsSubmitting(true);
      setSubmitError(null);
      try {
        const res = await createJob(
          updatedPhotos.map((p) => p.file),
          selectedSystem,
          {
            scenarioHint: activeScenario ?? undefined,
            retakenNames: Array.from(replacements.keys()),
          }
        );
        setSingleJobId(res.job_id);
        setStage('running');
        window.scrollTo({ top: 0, behavior: 'smooth' });
      } catch (err) {
        setSubmitError(
          err instanceof ApiError
            ? err.message
            : 'Could not start retake analysis. Please try again.'
        );
        setStage('upload');
      } finally {
        submittingRef.current = false;
        setIsSubmitting(false);
      }
    },
    [photos, selectedSystem, activeScenario, singleJob.job]
  );

  const singleResult = singleJob.job?.status === 'done' ? singleJob.job.result : null;
  const demoResult = demoJob.job?.status === 'done' ? demoJob.job.result : null;
  const activeDemo = demos.find((d) => d.id === activeDemoId) ?? null;

  const activeDemoRunning =
    Boolean(activeDemoId) &&
    !demoResult &&
    !demoStartError &&
    !demoJob.error &&
    demoJob.job?.status !== 'error';

  const activeDemoCurrentStep = demoJob.job?.steps.find((s) => s.status === 'running')?.label;
  const singleCurrentStep = singleJob.job?.steps.find((s) => s.status === 'running')?.label;
  const activeSystemInfo = systems.find((s) => s.id === selectedSystem);

  const showHomeDemoHero = mode === 'single' && (demosLoading || demos.length > 0 || Boolean(demosError));

  return (
    <div className="flex min-h-screen flex-col bg-[#FBF7F1] text-[#2E2A3B]">
      <Header
        mode={mode}
        onModeChange={handleModeChange}
        onGoHome={handleGoHome}
        canReset={stage !== 'upload'}
      />

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6 sm:py-10 lg:px-8">
        {stage === 'upload' && (
          <div className="space-y-14">
            {/* Top-to-bottom Home layout: Hero 3D viewer -> Demo pills -> Retakes -> Photos -> How we decided */}
            {showHomeDemoHero && (
              <ResultScreen
                jobId={demoJobId}
                result={demoResult}
                jobSteps={demoJob.job?.steps}
                isJobRunning={demosLoading || activeDemoRunning}
                runningStepLabel={
                  demosLoading
                    ? 'Loading sample scenes...'
                    : activeDemoCurrentStep
                      ? `Currently: ${activeDemoCurrentStep}`
                      : undefined
                }
                previousResult={null}
                photos={[]}
                photoUrls={demoPhotoUrls}
                splatDemoId={activeDemoId}
                embedded
                hideRetakeCta
                onStartRetake={() => {}}
                onNewCheck={handleScrollToUpload}
                demoPillsSlot={
                  <DemoStrip
                    demos={demos}
                    loading={demosLoading}
                    error={demosError}
                    activeDemoId={activeDemoId}
                    runningDemoId={activeDemoRunning ? activeDemoId : null}
                    onSelectDemo={(demo) => void runDemo(demo)}
                    onScrollToUpload={handleScrollToUpload}
                  />
                }
                runningSlot={
                  activeDemo && !demoResult && (demoStartError || demoJob.error || activeDemoRunning) ? (
                    <ProgressTimeline
                      title={`Checking sample: ${
                        activeDemo.label || activeDemo.title || activeDemo.name || activeDemo.id
                      }`}
                      subtitle="Building diagnosis and 3D point cloud..."
                      job={demoJob.job}
                      error={demoStartError ?? demoJob.error}
                      elapsedSeconds={demoJob.elapsedSeconds}
                      onRetry={() => {
                        if (demoStartError) {
                          void runDemo(activeDemo);
                        } else {
                          demoJob.retry();
                        }
                      }}
                    />
                  ) : undefined
                }
              />
            )}

            {showHomeDemoHero && (
              <hr className="border-[#EAE2D7]" />
            )}

            {/* "Check your own photos" drop zone + 3 soft system cards */}
            <div ref={uploadSectionRef} id="upload-own" className="scroll-mt-10">
              <UploadScreen
                mode={mode}
                embedded={showHomeDemoHero}
                photos={photos}
                onAddFiles={handleAddFiles}
                onRemovePhoto={handleRemovePhoto}
                onClearPhotos={handleClearPhotos}
                onLoadScenario={handleLoadScenario}
                activeScenario={activeScenario}
                systems={systems}
                systemsLoading={systemsLoading}
                systemsError={systemsError}
                selectedSystem={selectedSystem}
                onSelectSystem={setSelectedSystem}
                compareSystemA={compareSystemA}
                compareSystemB={compareSystemB}
                onSelectCompareA={setCompareSystemA}
                onSelectCompareB={setCompareSystemB}
                onSubmit={handleSubmit}
                isSubmitting={isSubmitting}
                submitError={submitError}
              />
            </div>
          </div>
        )}

        {stage === 'running' && (
          <ResultScreen
            jobId={singleJobId}
            result={singleResult}
            jobSteps={singleJob.job?.steps}
            isJobRunning={!singleResult && !singleJob.error && singleJob.job?.status !== 'error'}
            runningStepLabel={
              singleCurrentStep ? `Currently: ${singleCurrentStep}` : undefined
            }
            previousResult={previousResult}
            photos={photos}
            onStartRetake={() => setRetakeOpen(true)}
            onNewCheck={handleGoHome}
            runningSlot={
              !singleResult ? (
                <ProgressTimeline
                  title={
                    previousResult
                      ? 'Re-checking your updated photos'
                      : 'Checking your photo set'
                  }
                  subtitle={`${activeSystemInfo?.label ?? selectedSystem} · ${photos.length} photos`}
                  job={singleJob.job}
                  error={singleJob.error}
                  elapsedSeconds={singleJob.elapsedSeconds}
                  onRetry={singleJob.retry}
                  onBack={handleGoHome}
                />
              ) : undefined
            }
          />
        )}

        {stage === 'compare' && (
          <CompareView
            systemA={systems.find((s) => s.id === compareSystemA)}
            systemB={systems.find((s) => s.id === compareSystemB)}
            jobA={compareJobA}
            jobB={compareJobB}
            onBack={handleGoHome}
          />
        )}
      </main>

      <footer className="border-t border-[#EAE2D7] py-6 text-center text-sm text-[#6F6A7D]">
        SFM-Triage · Friendly pre-flight checkup for 3D photo sets
      </footer>

      <RetakeModal
        open={retakeOpen}
        retakeNames={singleResult?.diagnosis.retake_images ?? []}
        photos={photos}
        onCancel={() => setRetakeOpen(false)}
        onConfirmRetakes={handleConfirmRetakes}
      />
    </div>
  );
};

export default App;
