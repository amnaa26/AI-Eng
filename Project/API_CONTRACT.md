API CONTRACT (all JSON, all under /api)

GET  /api/health                  -> {"ok": true}
GET  /api/systems                 -> [{"id":"baseline","label":"Rules only","available":true},
                                      {"id":"agent_checks","label":"AI + quick checks","available":true},
                                      {"id":"agent_recon","label":"AI + reconstruction","available":true}]

GET  /api/demos                   -> entries from demo/manifest.json
POST /api/demos/{id}/jobs?system=baseline|agent_checks|agent_recon -> 202 {"job_id":"abc123"}
                                    Runs on the manifest folder without copying or renaming images;
                                    reconstruction uses demo/cache/recon. AI systems replay the answer saved in
                                    demo/agent/<id>.json (no live LLM call); if none is saved -> rules only + note.

GET  /api/jobs/{job_id}/thumb/{image_name} -> 200 image/jpeg (longest side 320 px) | 404

POST /api/jobs   multipart/form-data: files[] (3-40 images), system (string, default "baseline")
                 -> 202 {"job_id": "abc123"}
                 -> 400 {"error": "..."} for bad input (not images, too many/large, fewer than 3)

GET  /api/jobs/{job_id}           -> {
   "job_id": "abc123",
   "status": "queued" | "running" | "done" | "error",
   "steps": [ {"id":"validate","label":"Checking uploads","status":"done|running|pending|skipped|error",
               "seconds":0.2,"summary":"12 images accepted"},
              {"id":"quality","label":"Quick quality checks",...},
              {"id":"router","label":"Deciding next step",...},
              {"id":"reconstruction","label":"3D reconstruction",...},
              {"id":"diagnose","label":"Writing diagnosis",...} ],
   "result": null | {
      "quality":  QualityReport,
      "recon":    ReconResult | null,
      "diagnosis": Diagnosis,
      "total_seconds": 41.3,
      "note": null | "AI unavailable, showing rules only"   (an AI system failed; diagnosis is the rules one)
   },
   "error": null | "message"
}

Types (exactly as in src/sfm_triage/schemas.py):
 Diagnosis   {verdict:"good"|"borderline"|"failing", cause:"none"|"blur"|"dark"|"low_overlap"|"duplicates"|"other",
              evidence:string[], advice:string, retake_images:string[], tools_used:string[], system:string}
 QualityReport {n_images, blur_median, blur_low_fraction, brightness_median, dark_fraction, near_duplicate_pairs,
              overlap_median, isolated_images:string[], blurry_images:string[], dark_images:string[],
              per_image:[{name,blur,brightness,best_matches}]}
 ReconResult {status:"ok"|"no_model"|"error", registered, total, registered_fraction, points3D,
              mean_reproj_error:number|null, seconds, cached:boolean, error:string|null}
Image names in the API are the original upload file names.

GET /api/jobs/{job_id}/pointcloud -> 200 PointCloud | 404 if the job has no reconstruction
PointCloud {points: [[x,y,z,r,g,b], ...] (r,g,b are 0-255), cameras: [{name: string, center: [x,y,z]}]}
Add to the Result screen, if recon.cloud_file is set: a Three.js viewer (OrbitControls) showing the colored
points, and each camera as a small frustum or marker. Clicking a camera highlights its photo in the grid; photos in
retake_images are marked red. Auto-center and scale to the cloud, a reset-view button, point-size slider,
smooth loading state. Mock mode: generate a plausible fake cloud.