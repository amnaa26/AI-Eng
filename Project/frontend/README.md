# SFM-Triage Frontend

Interactive single-page diagnostic web app for **SFM-Triage** — checks whether a photo set will work for 3D reconstruction, explains why not, tells you which photos to retake, and renders the resulting 3D sparse point cloud and camera poses.

Built with **React 18 + TypeScript + Vite + Tailwind CSS + Three.js**.

## Quick Start

```bash
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite (default `http://localhost:5173`).

## Switching Between Mock Mode and Real API

The frontend reads two Vite environment variables (see `.env.example`):

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_MOCK` | `0` (unset) | Set to `1` to run completely offline with simulated delayed API responses, sample photo sets, Compare mode, Before/After retakes, and procedural 3D point clouds. |
| `VITE_API_URL` | `http://localhost:8000` | Base URL of the FastAPI backend (all endpoints are called under `/api`). |

### Run in Mock Mode (no backend required)

**Option A — `.env.local` (recommended for development):**
```bash
cp .env.example .env.local
# .env.local contains:
# VITE_API_URL=http://localhost:8000
# VITE_MOCK=1
npm run dev
```

**Option B — Inline environment variable:**
- **PowerShell (Windows):**
  ```powershell
  $env:VITE_MOCK="1"; npm run dev
  ```
- **macOS / Linux:**
  ```bash
  VITE_MOCK=1 npm run dev
  ```

### Run Against the Real Backend

Unset `VITE_MOCK` (or set `VITE_MOCK=0` in `.env.local`) and point `VITE_API_URL` to your FastAPI server:

```bash
VITE_API_URL=http://localhost:8000
VITE_MOCK=0
```

Then run `npm run dev`.

## Production Build

```bash
npm run build
npm run preview
```

## Project Structure

- `src/api.ts` — Typed API client mirroring `src/sfm_triage/schemas.py` and `API_CONTRACT.md`
- `src/mockApi.ts` — Realistic delayed mock backend (`good`, `blurry`, `low_overlap` scenarios + procedural 3D point cloud)
- `src/sampleData.ts` — Canvas-generated sample photo sets for the "Try a sample scenario" loader
- `src/hooks/useJob.ts` — 1-second job polling hook with `AbortController` cleanup and running timer
- `src/hooks/useTheme.ts` — System-aware dark/light theme hook with persistence
- `src/components/DemoStrip.tsx` — Demo cards fetched from `GET /api/demos`; home page auto-runs the first demo via `POST /api/demos/{id}/jobs`
- `src/components/UploadScreen.tsx` — Drag-and-drop uploader, thumbnail grid, warnings, sample loader, system selector
- `src/components/ProgressTimeline.tsx` — Animated vertical pipeline timeline with retry/error handling
- `src/components/ResultScreen.tsx` — Verdict hero card, evidence list, annotated photo grid with filter chips, "How we decided" telemetry, Before/After banner
- `src/components/PointCloudViewer.tsx` — Three.js + `OrbitControls` 3D point cloud & camera frustum viewer
- `src/components/PhotoInspector.tsx` — Side panel explaining per-image blur, brightness, and overlap metrics in plain language
- `src/components/CompareView.tsx` — Side-by-side comparison of two diagnostic systems with difference highlighting
- `src/components/RetakeModal.tsx` — Guided replacement flow for flagged retake photos
