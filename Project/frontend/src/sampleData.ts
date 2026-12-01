import { MockScenarioId } from './api';

export interface SampleScenarioMeta {
  id: MockScenarioId;
  title: string;
  subtitle: string;
  count: number;
}

export const SAMPLE_SCENARIOS: SampleScenarioMeta[] = [
  {
    id: 'good',
    title: 'Good photo set',
    subtitle: '12 sharp, evenly spaced shots around a ceramic vessel',
    count: 12,
  },
  {
    id: 'blurry',
    title: 'Blurry photo set',
    subtitle: '10 shots with 4 motion-blurred frames and 1 dark exposure',
    count: 10,
  },
  {
    id: 'low_overlap',
    title: 'Low-overlap photo set',
    subtitle: '11 shots with 3 isolated angles and a coverage gap',
    count: 11,
  },
];

interface RenderOptions {
  angleDeg: number;
  blurPx: number;
  brightness: number;
  isolated: boolean;
  label: string;
}

/**
 * Generates a lightweight photographic-style canvas JPEG File so sample scenarios
 * behave identically to real user uploads (object URLs, thumbnails, FormData).
 */
async function renderSamplePhoto(fileName: string, opts: RenderOptions): Promise<File> {
  const width = 480;
  const height = 360;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  if (!ctx) {
    return new File([new Uint8Array([255, 216, 255, 217])], fileName, {
      type: 'image/jpeg',
    });
  }

  const rad = (opts.angleDeg * Math.PI) / 180;
  const lightShift = Math.cos(rad) * 28;

  // Apply blur / brightness filters when supported
  const filterParts: string[] = [];
  if (opts.blurPx > 0) filterParts.push(`blur(${opts.blurPx}px)`);
  if (opts.brightness !== 1) filterParts.push(`brightness(${opts.brightness})`);
  if (filterParts.length > 0 && 'filter' in ctx) {
    ctx.filter = filterParts.join(' ');
  }

  // Studio backdrop gradient
  const bg = ctx.createLinearGradient(0, 0, width, height);
  bg.addColorStop(0, opts.isolated ? '#3b4856' : '#d6dce2');
  bg.addColorStop(0.62, opts.isolated ? '#242e38' : '#b8c3cd');
  bg.addColorStop(1, opts.isolated ? '#1c242c' : '#8d99a6');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);

  // Tabletop plane
  ctx.fillStyle = opts.isolated ? '#2c353f' : '#96a1ad';
  ctx.fillRect(0, height * 0.66, width, height * 0.34);

  // Subject center shifts subtly with viewing angle
  const cx = width * 0.5 + Math.sin(rad) * (opts.isolated ? 92 : 24);
  const cy = height * 0.56;

  // Soft cast shadow
  ctx.save();
  ctx.fillStyle = 'rgba(15, 23, 42, 0.22)';
  ctx.beginPath();
  ctx.ellipse(cx + lightShift * 0.4, cy + 72, 68, 18, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Pedestal
  const pedGrad = ctx.createLinearGradient(cx - 56, cy + 28, cx + 56, cy + 72);
  pedGrad.addColorStop(0, '#c8c4bc');
  pedGrad.addColorStop(0.5, '#a8a39a');
  pedGrad.addColorStop(1, '#7f7b73');
  ctx.fillStyle = pedGrad;
  ctx.fillRect(cx - 54, cy + 26, 108, 46);

  // Terracotta amphora silhouette
  const bodyGrad = ctx.createLinearGradient(cx - 52 + lightShift * 0.5, cy - 80, cx + 52, cy + 30);
  bodyGrad.addColorStop(0, '#d88c66');
  bodyGrad.addColorStop(0.55, '#b86846');
  bodyGrad.addColorStop(1, '#7a4028');
  ctx.fillStyle = bodyGrad;
  ctx.beginPath();
  ctx.moveTo(cx - 26, cy + 26);
  ctx.bezierCurveTo(cx - 60, cy - 6, cx - 52, cy - 66, cx - 22, cy - 92);
  ctx.lineTo(cx - 28, cy - 110);
  ctx.lineTo(cx + 28, cy - 110);
  ctx.lineTo(cx + 22, cy - 92);
  ctx.bezierCurveTo(cx + 52, cy - 66, cx + 60, cy - 6, cx + 26, cy + 26);
  ctx.closePath();
  ctx.fill();

  // Glazed teal band
  ctx.fillStyle = '#0f766e';
  ctx.fillRect(cx - 46, cy - 42, 92, 22);
  ctx.fillStyle = 'rgba(255,255,255,0.18)';
  ctx.fillRect(cx - 42, cy - 38, 84, 4);

  // Reset filter for clean subtle angle watermark
  if ('filter' in ctx) {
    ctx.filter = 'none';
  }
  ctx.fillStyle = 'rgba(15, 23, 42, 0.55)';
  ctx.fillRect(14, height - 34, 150, 22);
  ctx.fillStyle = '#f8fafc';
  ctx.font = '500 11px monospace';
  ctx.fillText(opts.label, 22, height - 19);

  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob(resolve, 'image/jpeg', 0.85)
  );
  return new File([blob ?? new Uint8Array()], fileName, { type: 'image/jpeg' });
}

export async function generateSampleFiles(scenario: MockScenarioId): Promise<File[]> {
  const meta = SAMPLE_SCENARIOS.find((s) => s.id === scenario) ?? SAMPLE_SCENARIOS[0];
  const files: File[] = [];

  for (let i = 0; i < meta.count; i++) {
    const num = String(i + 1).padStart(2, '0');
    const angleDeg = Math.round((i / meta.count) * 360);
    let fileName = `IMG_${num}.jpg`;
    let blurPx = 0;
    let brightness = 1;
    let isolated = false;

    if (scenario === 'blurry') {
      if (i === 2 || i === 4 || i === 6 || i === 8) {
        fileName = `IMG_${num}_blur.jpg`;
        blurPx = 5.5;
      } else if (i === 5) {
        fileName = `IMG_${num}_dark.jpg`;
        brightness = 0.34;
      }
    } else if (scenario === 'low_overlap') {
      if (i === 3 || i === 7 || i === 9) {
        fileName = `IMG_${num}_gap.jpg`;
        isolated = true;
      }
    }

    const file = await renderSamplePhoto(fileName, {
      angleDeg,
      blurPx,
      brightness,
      isolated,
      label: `${fileName} · ${angleDeg}°`,
    });
    files.push(file);
  }

  return files;
}

export async function generateCleanRetakeFile(originalName: string): Promise<File> {
  const cleanName = originalName.replace(/_(blur|dark|gap)/gi, '_retake');
  return renderSamplePhoto(cleanName, {
    angleDeg: Math.floor(Math.random() * 360),
    blurPx: 0,
    brightness: 1.04,
    isolated: false,
    label: `${cleanName} · retake`,
  });
}
