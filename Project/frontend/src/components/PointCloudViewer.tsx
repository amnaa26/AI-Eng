import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { getDemoSplat, getPointCloud, PointCloud, SplatInfo } from '../api';
import type { SparkRenderer, SplatMesh } from '@sparkjsdev/spark'; // types only: Spark itself loads on demand
import { AlertTriangleIcon, RefreshIcon } from './Icons';

interface PointCloudViewerProps {
  jobId: string | null;
  /** Demo set id; when the API has a Gaussian splat for it, a "Splat preview" toggle appears */
  splatDemoId?: string | null;
  hasCloud: boolean;
  isJobRunning?: boolean;
  runningStepLabel?: string;
  retakeImages: string[];
  selectedPhotoName: string | null;
  onSelectCamera: (name: string) => void;
  /** Floating verdict card rendered in the top-left corner of the hero frame */
  verdictOverlay?: React.ReactNode;
  /** Plain-language explanation shown when a completed job has no 3D point cloud */
  emptyCloudMessage?: string;
}

interface HoveredCamera {
  name: string;
  isRetake: boolean;
  x: number;
  y: number;
}

interface CameraMeshEntry {
  name: string;
  isRetake: boolean;
  position: THREE.Vector3;
  group: THREE.Group;
  hitMesh: THREE.Mesh;
  solidMat: THREE.MeshStandardMaterial;
  lineMat: THREE.LineBasicMaterial;
  pulseRing?: THREE.Mesh;
  pulseMat?: THREE.MeshBasicMaterial;
}

interface CameraTween {
  startTime: number;
  durationMs: number;
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  fromTarget: THREE.Vector3;
  toTarget: THREE.Vector3;
}

const VIEWER_BG_HEX = 0xf4eff8; // Soft cream-lavender canvas
const COLOR_CORAL = 0xe87b6c; // Soft coral for normal camera pyramids
const COLOR_RETAKE = 0xc94a5b; // Warm rose-red for retake cameras
const COLOR_SELECTED = 0x6a5acd; // Deep lavender for active/selected camera
const CAMERA_MOVE_MS = 400;
const DEFAULT_POINT_SIZE = 0.19; // ~3x the old 0.062; the clouds are sparse (a few thousand points)
const CAMERA_OUTLINE_SCALE = 0.16;
const AUTO_ROTATE_SPEED = 0.7;
const FIT_DIRECTION = new THREE.Vector3(1, 0.55, 1.1).normalize();

function easeOutCubic(t: number): number {
  return 1 - Math.pow(1 - t, 3);
}

/** Round, soft-edged sprite so each point draws as a small glowing dot instead of a hard square. */
let softDotTexture: THREE.Texture | null = null;
function getSoftDotTexture(): THREE.Texture {
  if (softDotTexture) return softDotTexture;
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.45, 'rgba(255,255,255,0.9)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
  }
  softDotTexture = new THREE.CanvasTexture(canvas);
  softDotTexture.colorSpace = THREE.SRGBColorSpace;
  return softDotTexture;
}

/**
 * Put a splat in the same upright, centred, unit-sized frame as the point cloud:
 * viewer position = rotation · (scale · (p − centre)). Without a transform, only flip
 * COLMAP's y-down axes to three.js y-up (180° about X, as in Spark's own example).
 */
function applySplatTransform(obj: THREE.Object3D, t: SplatInfo['transform']): void {
  if (!t) {
    obj.quaternion.set(1, 0, 0, 0);
    return;
  }
  const r = t.rotation;
  const m = new THREE.Matrix4().set(
    r[0][0], r[0][1], r[0][2], 0,
    r[1][0], r[1][1], r[1][2], 0,
    r[2][0], r[2][1], r[2][2], 0,
    0, 0, 0, 1
  );
  obj.quaternion.setFromRotationMatrix(m);
  obj.scale.setScalar(t.scale);
  obj.position.copy(
    new THREE.Vector3(t.centre[0], t.centre[1], t.centre[2]).multiplyScalar(t.scale).applyMatrix4(m).negate()
  );
}

/** Camera distance that fits a sphere of this radius in view, for both the vertical and horizontal angle. */
function fitDistance(camera: THREE.PerspectiveCamera, radius: number): number {
  const vFov = THREE.MathUtils.degToRad(camera.fov);
  const hFov = 2 * Math.atan(Math.tan(vFov / 2) * camera.aspect);
  return (radius / Math.sin(Math.min(vFov, hFov) / 2)) * 1.05;
}

/**
 * Builds a small 3D camera pyramid (wireframe frustum + apex marker)
 * in soft coral, plus a gently pulsing ring if the photo should be retaken.
 */
function createCameraFrustum(
  name: string,
  center: THREE.Vector3,
  lookTarget: THREE.Vector3,
  scale: number,
  isRetake: boolean
): CameraMeshEntry {
  const group = new THREE.Group();
  group.position.copy(center);
  group.lookAt(lookTarget);

  const color = isRetake ? COLOR_RETAKE : COLOR_CORAL;

  // Invisible click target: cameras are drawn as thin outlines only, but stay easy to click
  const hitGeom = new THREE.SphereGeometry(scale * 0.6, 10, 10);
  const solidMat = new THREE.MeshStandardMaterial({ color });
  const hitMesh = new THREE.Mesh(hitGeom, solidMat);
  hitMesh.visible = false;
  hitMesh.userData = { cameraName: name };
  group.add(hitMesh);

  // Soft coral wireframe pyramid pointing along +Z toward lookTarget
  const depth = scale * 0.58;
  const hw = scale * 0.34;
  const hh = scale * 0.24;

  const apex = new THREE.Vector3(0, 0, 0);
  const tl = new THREE.Vector3(-hw, hh, depth);
  const tr = new THREE.Vector3(hw, hh, depth);
  const br = new THREE.Vector3(hw, -hh, depth);
  const bl = new THREE.Vector3(-hw, -hh, depth);

  const linePositions = new Float32Array([
    apex.x, apex.y, apex.z, tl.x, tl.y, tl.z,
    apex.x, apex.y, apex.z, tr.x, tr.y, tr.z,
    apex.x, apex.y, apex.z, br.x, br.y, br.z,
    apex.x, apex.y, apex.z, bl.x, bl.y, bl.z,
    tl.x, tl.y, tl.z, tr.x, tr.y, tr.z,
    tr.x, tr.y, tr.z, br.x, br.y, br.z,
    br.x, br.y, br.z, bl.x, bl.y, bl.z,
    bl.x, bl.y, bl.z, tl.x, tl.y, tl.z,
  ]);
  const lineGeom = new THREE.BufferGeometry();
  lineGeom.setAttribute('position', new THREE.BufferAttribute(linePositions, 3));
  const lineMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.7 });
  const frustumLines = new THREE.LineSegments(lineGeom, lineMat);
  group.add(frustumLines);

  let pulseRing: THREE.Mesh | undefined;
  let pulseMat: THREE.MeshBasicMaterial | undefined;
  if (isRetake) {
    const ringGeom = new THREE.RingGeometry(scale * 0.36, scale * 0.48, 28);
    pulseMat = new THREE.MeshBasicMaterial({
      color: COLOR_RETAKE,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.72,
    });
    pulseRing = new THREE.Mesh(ringGeom, pulseMat);
    group.add(pulseRing);
  }

  return {
    name,
    isRetake,
    position: center.clone(),
    group,
    hitMesh,
    solidMat,
    lineMat,
    pulseRing,
    pulseMat,
  };
}

function disposeGroup(group: THREE.Group): void {
  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.Points || obj instanceof THREE.LineSegments) {
      obj.geometry.dispose();
      if (Array.isArray(obj.material)) {
        obj.material.forEach((m) => m.dispose());
      } else {
        obj.material.dispose();
      }
    }
  });
  while (group.children.length > 0) {
    group.remove(group.children[0]);
  }
}

export const PointCloudViewer: React.FC<PointCloudViewerProps> = ({
  jobId,
  splatDemoId = null,
  hasCloud,
  isJobRunning = false,
  runningStepLabel,
  retakeImages,
  selectedPhotoName,
  onSelectCamera,
  verdictOverlay,
  emptyCloudMessage,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const pointMaterialRef = useRef<THREE.PointsMaterial | null>(null);
  const cameraEntriesRef = useRef<CameraMeshEntry[]>([]);
  const hitMeshesRef = useRef<THREE.Mesh[]>([]);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const contentGroupRef = useRef<THREE.Group | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const initialPosRef = useRef<THREE.Vector3>(new THREE.Vector3(3.4, 2.4, 3.6));
  const tweenRef = useRef<CameraTween | null>(null);
  const hasInitializedCameraRef = useRef(false);
  const pointSizeRef = useRef(DEFAULT_POINT_SIZE);
  const showCamerasRef = useRef(false);
  const fitTargetRef = useRef<THREE.Vector3>(new THREE.Vector3(0, 0, 0));
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sparkRef = useRef<SparkRenderer | null>(null);
  const splatMeshRef = useRef<SplatMesh | null>(null);
  // Removes the splat AND Spark's renderer: left in the scene, the renderer keeps updating every frame
  // (measured: the machine stayed several times slower after the preview was switched off)
  const removeSplatRef = useRef<() => void>(() => {
    const mesh = splatMeshRef.current;
    if (mesh) {
      mesh.parent?.remove(mesh);
      mesh.dispose();
      splatMeshRef.current = null;
    }
    const spark = sparkRef.current;
    if (spark) {
      spark.parent?.remove(spark);
      spark.dispose();
      sparkRef.current = null;
    }
  });
  const selectedPhotoRef = useRef<string | null>(selectedPhotoName);
  selectedPhotoRef.current = selectedPhotoName;
  const onSelectCameraRef = useRef(onSelectCamera);
  onSelectCameraRef.current = onSelectCamera;

  const [cloud, setCloud] = useState<PointCloud | null>(null);
  const [loadingCloud, setLoadingCloud] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pointSize, setPointSize] = useState(DEFAULT_POINT_SIZE);
  const [showCameras, setShowCameras] = useState(false);
  const [splatInfo, setSplatInfo] = useState<SplatInfo | null>(null);
  const [splatOn, setSplatOn] = useState(false);
  const [splatReady, setSplatReady] = useState(false);
  const [splatFailed, setSplatFailed] = useState(false);
  const [hovered, setHovered] = useState<HoveredCamera | null>(null);
  const [webglUnavailable, setWebglUnavailable] = useState(false);

  pointSizeRef.current = pointSize;
  showCamerasRef.current = showCameras;

  const startCameraTween = (toPos: THREE.Vector3, toTarget: THREE.Vector3, durationMs = CAMERA_MOVE_MS) => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reducedMotion || durationMs <= 0) {
      tweenRef.current = null;
      cam.position.copy(toPos);
      ctrl.target.copy(toTarget);
      ctrl.update();
      return;
    }
    tweenRef.current = {
      startTime: performance.now(),
      durationMs,
      fromPos: cam.position.clone(),
      toPos: toPos.clone(),
      fromTarget: ctrl.target.clone(),
      toTarget: toTarget.clone(),
    };
  };

  // Fetch point cloud whenever jobId or hasCloud changes
  useEffect(() => {
    if (!jobId || !hasCloud) {
      setCloud(null);
      setLoadingCloud(false);
      setError(null);
      return;
    }

    const controller = new AbortController();
    setLoadingCloud(true);
    setError(null);

    getPointCloud(jobId, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setCloud(data);
          setLoadingCloud(false);
        }
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setError(err instanceof Error ? err.message : 'Could not load 3D point cloud.');
        setLoadingCloud(false);
      });

    return () => controller.abort();
  }, [jobId, hasCloud]);

  // Persistent Three.js renderer + camera + OrbitControls so swapping models animates cleanly over 400ms
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      // antialias off: required by Spark's splat renderer (the optional splat preview)
      renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
    } catch {
      setWebglUnavailable(true);
      return;
    }

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 480;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(VIEWER_BG_HEX, 1);
    container.innerHTML = '';
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(VIEWER_BG_HEX);
    sceneRef.current = scene;

    const ambient = new THREE.AmbientLight(0xffffff, 0.95);
    scene.add(ambient);
    const dirLight = new THREE.DirectionalLight(0xfffdf9, 0.65);
    dirLight.position.set(5, 8, 6);
    scene.add(dirLight);

    const contentGroup = new THREE.Group();
    scene.add(contentGroup);
    contentGroupRef.current = contentGroup;

    const camera = new THREE.PerspectiveCamera(44, width / height, 0.05, 200);
    camera.position.copy(initialPosRef.current);
    cameraRef.current = camera;

    const reducedMotionQuery = window.matchMedia?.('(prefers-reduced-motion: reduce)');

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 0.5;
    controls.maxDistance = 30;
    controls.autoRotate = !(reducedMotionQuery?.matches ?? false);   // slow turn until the user touches it
    controls.autoRotateSpeed = AUTO_ROTATE_SPEED;
    controls.target.set(0, 0, 0);
    controls.update();
    controlsRef.current = controls;

    // The user grabbed the canvas: stop any camera move and stop rotating for good
    const onUserStart = () => {
      tweenRef.current = null;
      controls.autoRotate = false;
    };
    controls.addEventListener('start', onUserStart);

    // Raycasting for hover tooltip and click-to-select
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const getHitCamera = (clientX: number, clientY: number): CameraMeshEntry | null => {
      const hitMeshes = hitMeshesRef.current;
      if (hitMeshes.length === 0 || !showCamerasRef.current) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(hitMeshes, false);
      if (hits.length === 0) return null;
      const hitName = hits[0].object.userData?.cameraName as string | undefined;
      return cameraEntriesRef.current.find((e) => e.name === hitName) ?? null;
    };

    const handlePointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };

    const handlePointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - downX, e.clientY - downY);
      if (dist > 5) return;
      const hit = getHitCamera(e.clientX, e.clientY);
      if (hit) {
        onSelectCameraRef.current(hit.name);
      }
    };

    const handlePointerMove = (e: PointerEvent) => {
      const hit = getHitCamera(e.clientX, e.clientY);
      if (hit) {
        const rect = renderer.domElement.getBoundingClientRect();
        renderer.domElement.style.cursor = 'pointer';
        setHovered({
          name: hit.name,
          isRetake: hit.isRetake,
          x: e.clientX - rect.left,
          y: e.clientY - rect.top,
        });
      } else {
        renderer.domElement.style.cursor = 'grab';
        setHovered(null);
      }
    };

    const handlePointerLeave = () => {
      setHovered(null);
    };

    renderer.domElement.addEventListener('pointerdown', handlePointerDown);
    renderer.domElement.addEventListener('pointerup', handlePointerUp);
    renderer.domElement.addEventListener('pointermove', handlePointerMove);
    renderer.domElement.addEventListener('pointerleave', handlePointerLeave);

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    resizeObserver.observe(container);

    // setAnimationLoop (not a hand-made requestAnimationFrame loop) so Spark can update itself each frame
    const animate = (now: number) => {
      // Smooth 400ms camera move when swapping models or focusing a camera
      const tween = tweenRef.current;
      if (tween) {
        const elapsed = now - tween.startTime;
        const progress = Math.min(1, elapsed / tween.durationMs);
        const eased = easeOutCubic(progress);
        camera.position.lerpVectors(tween.fromPos, tween.toPos, eased);
        controls.target.lerpVectors(tween.fromTarget, tween.toTarget, eased);
        if (progress >= 1) {
          tweenRef.current = null;
        }
      }

      // Gently pulsing ring on retake cameras
      const reduceMotion = reducedMotionQuery?.matches ?? false;
      const pulsePhase = reduceMotion ? 0.5 : (Math.sin(now * 0.0032) + 1) * 0.5;
      for (const entry of cameraEntriesRef.current) {
        if (entry.pulseRing && entry.pulseMat) {
          const ringScale = 1 + pulsePhase * 0.42;
          entry.pulseRing.scale.setScalar(ringScale);
          entry.pulseRing.lookAt(camera.position);
          entry.pulseMat.opacity = 0.72 - pulsePhase * 0.42;
        }
      }

      // Auto-rotation would fight the camera move, so it waits until the move is finished
      const wasRotating = controls.autoRotate;
      if (tweenRef.current) controls.autoRotate = false;
      controls.update();
      controls.autoRotate = wasRotating;
      renderer.render(scene, camera);
    };
    renderer.setAnimationLoop(animate);

    return () => {
      renderer.setAnimationLoop(null);
      removeSplatRef.current();
      sparkRef.current = null;
      rendererRef.current = null;
      resizeObserver.disconnect();
      controls.removeEventListener('start', onUserStart);
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown);
      renderer.domElement.removeEventListener('pointerup', handlePointerUp);
      renderer.domElement.removeEventListener('pointermove', handlePointerMove);
      renderer.domElement.removeEventListener('pointerleave', handlePointerLeave);
      disposeGroup(contentGroup);
      controls.dispose();
      renderer.dispose();
      sceneRef.current = null;
      contentGroupRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      cameraEntriesRef.current = [];
      hitMeshesRef.current = [];
      pointMaterialRef.current = null;
    };
  }, []);

  // Populate/swap point cloud & camera frustums inside the persistent scene
  useEffect(() => {
    const contentGroup = contentGroupRef.current;
    const controls = controlsRef.current;
    if (!contentGroup) return;

    disposeGroup(contentGroup);
    cameraEntriesRef.current = [];
    hitMeshesRef.current = [];
    pointMaterialRef.current = null;

    if (!cloud || cloud.points.length === 0) return;

    const n = cloud.points.length;
    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    const box = new THREE.Box3();
    const tmpVec = new THREE.Vector3();

    for (let i = 0; i < n; i++) {
      const [x, y, z, r, g, b] = cloud.points[i];
      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
      colors[i * 3] = r / 255;
      colors[i * 3 + 1] = g / 255;
      colors[i * 3 + 2] = b / 255;
      tmpVec.set(x, y, z);
      box.expandByPoint(tmpVec);
    }

    const center = new THREE.Vector3();
    box.getCenter(center);

    const sphere = new THREE.Sphere();
    box.getBoundingSphere(sphere);
    const cloudRadius = Math.max(sphere.radius, 0.001);
    const normScale = 2.0 / cloudRadius;

    for (let i = 0; i < n; i++) {
      positions[i * 3] = (positions[i * 3] - center.x) * normScale;
      positions[i * 3 + 1] = (positions[i * 3 + 1] - center.y) * normScale;
      positions[i * 3 + 2] = (positions[i * 3 + 2] - center.z) * normScale;
    }

    const pointsGeom = new THREE.BufferGeometry();
    pointsGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    pointsGeom.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const pointsMat = new THREE.PointsMaterial({
      size: pointSizeRef.current,
      vertexColors: true,
      sizeAttenuation: true,
      map: getSoftDotTexture(),
      transparent: true,
      alphaTest: 0.08,
      depthWrite: false,
    });
    pointMaterialRef.current = pointsMat;

    const pointCloudObj = new THREE.Points(pointsGeom, pointsMat);
    contentGroup.add(pointCloudObj);

    // Soft lavender-cream ground grid
    const grid = new THREE.GridHelper(7, 14, 0xd8cee6, 0xeae3f2);
    grid.position.y = -((center.y - box.min.y) * normScale) - 0.14;
    contentGroup.add(grid);

    // Camera frustums in soft coral (+ pulsing ring for retakes)
    const retakeSet = new Set(retakeImages);
    const entries: CameraMeshEntry[] = [];
    const hitMeshes: THREE.Mesh[] = [];
    // Fit the view to the points only: cameras stand far around the object and would make it look tiny
    const pointsSphere = new THREE.Sphere();
    new THREE.Box3()
      .setFromBufferAttribute(pointsGeom.getAttribute('position') as THREE.BufferAttribute)
      .getBoundingSphere(pointsSphere);

    for (const cam of cloud.cameras) {
      const pos = new THREE.Vector3(
        (cam.center[0] - center.x) * normScale,
        (cam.center[1] - center.y) * normScale,
        (cam.center[2] - center.z) * normScale
      );
      const isRetake = retakeSet.has(cam.name);
      const entry = createCameraFrustum(
        cam.name,
        pos,
        pointsSphere.center,
        CAMERA_OUTLINE_SCALE,
        isRetake
      );
      if (cam.name === selectedPhotoRef.current) {
        entry.solidMat.color.setHex(COLOR_SELECTED);
        entry.lineMat.color.setHex(COLOR_SELECTED);
        entry.group.scale.setScalar(1.42);
      }
      entry.group.visible = showCamerasRef.current;
      contentGroup.add(entry.group);
      entries.push(entry);
      hitMeshes.push(entry.hitMesh);
    }
    cameraEntriesRef.current = entries;
    hitMeshesRef.current = hitMeshes;

    // Auto-fit: frame the whole cloud from a slightly raised three-quarter view
    const cam = cameraRef.current;
    const target = pointsSphere.center.clone();
    const dist = cam ? fitDistance(cam, Math.max(pointsSphere.radius, 0.1)) : 6;
    const nextInitialPos = target.clone().addScaledVector(FIT_DIRECTION, dist);
    initialPosRef.current = nextInitialPos;
    fitTargetRef.current = target;

    if (controls) {
      controls.minDistance = dist * 0.15;
      controls.maxDistance = dist * 4;
    }

    // Smooth 400 ms camera move when switching sets (a short glide in on first load)
    if (cam && !hasInitializedCameraRef.current) {
      hasInitializedCameraRef.current = true;
      cam.position.copy(target.clone().addScaledVector(FIT_DIRECTION, dist * 1.2));
    }
    startCameraTween(nextInitialPos, target, CAMERA_MOVE_MS);
  }, [cloud, retakeImages]);

  // Optional splat preview: ask the API whether this demo set has one (never an error if not)
  useEffect(() => {
    setSplatInfo(null);
    setSplatFailed(false);
    if (!splatDemoId) return;
    const controller = new AbortController();
    getDemoSplat(splatDemoId, controller.signal).then((info) => {
      if (!controller.signal.aborted) setSplatInfo(info);
    });
    return () => controller.abort();
  }, [splatDemoId]);

  // Load the splat with Spark when the toggle is on; any failure silently falls back to the point cloud
  useEffect(() => {
    const scene = sceneRef.current;
    const renderer = rendererRef.current;
    const url = splatInfo?.available ? splatInfo.url : undefined;
    setSplatReady(false);
    if (!splatOn || !url || splatFailed || !scene || !renderer) return;

    let cancelled = false;
    (async () => {
      try {
        const { SparkRenderer: Spark, SplatMesh: Mesh } = await import('@sparkjsdev/spark');
        if (cancelled) return;
        if (!sparkRef.current) {
          const spark = new Spark({ renderer });
          scene.add(spark);
          sparkRef.current = spark;
        }
        const mesh = new Mesh({ url });
        applySplatTransform(mesh, splatInfo?.transform ?? null);
        scene.add(mesh);
        splatMeshRef.current = mesh;
        await mesh.initialized;
        if (cancelled) return;
        if (contentGroupRef.current) contentGroupRef.current.visible = false;
        setSplatReady(true);
        const cam = cameraRef.current;
        if (cam && splatInfo?.transform) {
          // the transform makes the object unit-sized around the origin; splats also keep floating
          // blobs outside it, so leave some room
          const dist = fitDistance(cam, 1.4);
          startCameraTween(new THREE.Vector3().addScaledVector(FIT_DIRECTION, dist), new THREE.Vector3(), CAMERA_MOVE_MS);
        }
      } catch {
        if (cancelled) return;
        removeSplatRef.current();
        if (contentGroupRef.current) contentGroupRef.current.visible = true;
        setSplatFailed(true);
        setSplatOn(false);
      }
    })();

    return () => {
      cancelled = true;
      removeSplatRef.current();
      if (contentGroupRef.current) contentGroupRef.current.visible = true;
    };
  }, [splatOn, splatInfo, splatFailed]);

  const handleSplatToggle = (on: boolean) => {
    setSplatOn(on);
    if (!on) startCameraTween(initialPosRef.current, fitTargetRef.current, CAMERA_MOVE_MS);
  };

  // Show / hide the camera outlines
  useEffect(() => {
    for (const entry of cameraEntriesRef.current) {
      entry.group.visible = showCameras;
    }
    if (!showCameras) setHovered(null);
  }, [showCameras]);

  // Update point size live
  useEffect(() => {
    if (pointMaterialRef.current) {
      pointMaterialRef.current.size = pointSize;
      pointMaterialRef.current.needsUpdate = true;
    }
  }, [pointSize]);

  // Highlight selected camera & smoothly glide camera slightly toward it
  useEffect(() => {
    let selectedEntry: CameraMeshEntry | null = null;
    for (const entry of cameraEntriesRef.current) {
      const isSelected = entry.name === selectedPhotoName;
      const targetColor = isSelected
        ? COLOR_SELECTED
        : entry.isRetake
          ? COLOR_RETAKE
          : COLOR_CORAL;
      entry.solidMat.color.setHex(targetColor);
      entry.lineMat.color.setHex(targetColor);
      entry.group.scale.setScalar(isSelected ? 1.42 : 1);
      if (isSelected) selectedEntry = entry;
    }

    if (selectedEntry && cameraRef.current) {
      const target = fitTargetRef.current;
      const dir = selectedEntry.position.clone().sub(target);
      if (dir.lengthSq() > 0.000001) {
        // Look at the object from roughly where that photo was taken, at the current zoom
        if (controlsRef.current) controlsRef.current.autoRotate = false;
        const dist = cameraRef.current.position.distanceTo(target);
        const focusPos = target.clone().addScaledVector(dir.normalize(), dist);
        startCameraTween(focusPos, target, CAMERA_MOVE_MS);
      }
    }
  }, [selectedPhotoName]);

  const showSkeleton = isJobRunning || loadingCloud;
  const showEmpty = !showSkeleton && (!hasCloud || !cloud || cloud.points.length === 0) && !error && !webglUnavailable;

  return (
    <section
      aria-label="3D reconstruction viewer"
      className="relative h-[60vh] min-h-[420px] max-h-[680px] w-full overflow-hidden rounded-[32px] border border-[#E6DFEC] bg-[#F4EFF8] shadow-soft-lg"
    >
      {/* Persistent WebGL Canvas */}
      <div
        ref={containerRef}
        className={`h-full w-full transition-opacity duration-300 ${
          hasCloud && cloud && !error && !webglUnavailable ? 'opacity-100' : 'opacity-0'
        }`}
      />

      {/* Floating Verdict Card (top-left of the hero viewer) */}
      {verdictOverlay && (
        <div className="pointer-events-auto absolute left-4 top-4 z-20 max-w-[calc(100%-2rem)] sm:left-6 sm:top-6 sm:max-w-sm">
          {verdictOverlay}
        </div>
      )}

      {/* Skeleton loader while a job or point cloud is loading */}
      {showSkeleton && (
        <div
          aria-live="polite"
          className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-[#F4EFF8] px-6 text-center"
        >
          {/* Floating skeleton card in top-left if verdict not ready yet */}
          {!verdictOverlay && (
            <div className="absolute left-4 top-4 w-64 space-y-3 rounded-[24px] border border-[#EAE2D7] bg-[#FFFDF9] p-5 text-left shadow-soft sm:left-6 sm:top-6 sm:w-80">
              <div className="h-7 w-28 animate-soft-pulse rounded-full bg-[#E3DDF7]" />
              <div className="h-4 w-full animate-soft-pulse rounded-full bg-[#F2ECE3]" />
              <div className="h-4 w-3/4 animate-soft-pulse rounded-full bg-[#F2ECE3]" />
              <div className="h-3.5 w-1/2 animate-soft-pulse rounded-full bg-[#EFE9F6]" />
            </div>
          )}

          <div className="flex flex-col items-center gap-4">
            <div className="h-24 w-24 animate-soft-pulse rounded-[28px] bg-[#E3DDF7]" />
            <div className="space-y-2">
              <p className="font-display text-lg font-bold text-[#2E2A3B]">
                {isJobRunning ? 'Building your diagnosis...' : 'Loading 3D point cloud...'}
              </p>
              <p className="text-base text-[#6F6A7D]">
                {runningStepLabel || 'Preparing the 3D scene and camera viewpoints'}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Friendly error state */}
      {!showSkeleton && (error || webglUnavailable) && (
        <div className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-3 bg-[#F4EFF8] px-6 text-center">
          <AlertTriangleIcon className="h-7 w-7 text-[#8A1F3A]" />
          <p className="max-w-md font-display text-lg font-bold text-[#2E2A3B]">
            {webglUnavailable
              ? '3D preview is unavailable in this browser'
              : error}
          </p>
          <p className="max-w-md text-base text-[#6F6A7D]">
            You can still inspect the full diagnosis, retake list, and photo-by-photo breakdown below.
          </p>
        </div>
      )}

      {/* Calm empty state when a set has no 3D point cloud */}
      {showEmpty && (
        <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-[#F4EFF8] px-6 pt-32 text-center sm:pt-12">
          <div className="max-w-md rounded-[24px] border border-[#EAE2D7] bg-[#FFFDF9] px-6 py-5 shadow-soft">
            <p className="font-display text-lg font-bold text-[#2E2A3B]">
              No 3D preview for this set
            </p>
            <p className="mt-2 text-base leading-relaxed text-[#6F6A7D]">
              {emptyCloudMessage ||
                'This check finished without building a 3D point cloud. Pick another demo below or check the retake list.'}
            </p>
          </div>
        </div>
      )}

      {/* Hover camera tooltip (solid warm surface, no glass blur) */}
      {hovered && (
        <div
          className="pointer-events-none absolute z-30 -translate-x-1/2 -translate-y-full rounded-2xl border border-[#EAE2D7] bg-[#FFFDF9] px-3.5 py-2 text-sm text-[#2E2A3B] shadow-soft-lg"
          style={{ left: hovered.x, top: Math.max(48, hovered.y - 14) }}
        >
          <div className="font-semibold">{hovered.name}</div>
          <div
            className={`text-xs font-medium ${
              hovered.isRetake ? 'text-[#8A1F3A]' : 'text-[#6F6A7D]'
            }`}
          >
            {hovered.isRetake ? 'Needs retake — click to view photo' : 'Click to inspect photo'}
          </div>
        </div>
      )}

      {/* Bottom-left legend pill */}
      {!showSkeleton && hasCloud && cloud && cloud.points.length > 0 && (
        <div className="pointer-events-none absolute bottom-4 left-4 z-20 hidden flex-wrap items-center gap-3 rounded-full border border-[#EAE2D7] bg-[#FFFDF9] px-4 py-2 text-xs font-medium text-[#6F6A7D] shadow-soft sm:bottom-5 sm:left-6 sm:inline-flex">
          <span className="inline-flex items-center gap-1.5 text-[#2E2A3B]">
            <span className="h-2.5 w-2.5 rounded-full bg-[#E87B6C]" />
            Cameras ({Math.max(0, cloud.cameras.length - retakeImages.length)})
          </span>
          {retakeImages.length > 0 && (
            <span className="inline-flex items-center gap-1.5 text-[#8A1F3A]">
              <span className="h-2.5 w-2.5 rounded-full border-2 border-[#C94A5B] bg-[#F8D4DC]" />
              Retake ({retakeImages.length})
            </span>
          )}
          <span>{cloud.points.length.toLocaleString()} points</span>
          <span className="text-[#6F6A7D]">Drag to orbit · Scroll to zoom</span>
        </div>
      )}

      {/* Bottom-right controls (point size slider + Reset view) */}
      {!showSkeleton && hasCloud && cloud && cloud.points.length > 0 && (
        <div className="absolute bottom-4 right-4 z-20 flex flex-wrap items-center gap-3 rounded-full border border-[#EAE2D7] bg-[#FFFDF9] px-4 py-2 shadow-soft sm:bottom-5 sm:right-6">
          <label className="flex items-center gap-2 text-xs font-semibold text-[#6F6A7D]">
            <span>Point size</span>
            <input
              type="range"
              min={0.06}
              max={0.42}
              step={0.01}
              value={pointSize}
              onChange={(e) => setPointSize(parseFloat(e.target.value))}
              aria-label="Adjust 3D point size"
              className="h-1.5 w-20 cursor-pointer accent-[#6A5ACD]"
            />
          </label>

          <label className="flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-[#6F6A7D]">
            <input
              type="checkbox"
              checked={showCameras}
              onChange={(e) => setShowCameras(e.target.checked)}
              className="h-3.5 w-3.5 cursor-pointer accent-[#6A5ACD]"
            />
            <span>Show cameras</span>
          </label>

          {splatInfo?.available && !splatFailed && (
            <label
              className="flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-[#6F6A7D]"
              title="Gaussian splat preview: a prototype, not part of the evaluation"
            >
              <input
                type="checkbox"
                checked={splatOn}
                onChange={(e) => handleSplatToggle(e.target.checked)}
                className="h-3.5 w-3.5 cursor-pointer accent-[#6A5ACD]"
              />
              <span>{splatOn && !splatReady ? 'Splat preview (loading…)' : 'Splat preview'}</span>
            </label>
          )}

          <button
            type="button"
            onClick={() => startCameraTween(initialPosRef.current, fitTargetRef.current, CAMERA_MOVE_MS)}
            className="inline-flex items-center gap-1.5 rounded-full bg-[#E3DDF7] px-3 py-1 text-xs font-semibold text-[#2E2A3B] transition-colors duration-200 hover:bg-[#6A5ACD] hover:text-white"
          >
            <RefreshIcon className="h-3.5 w-3.5" />
            <span>Reset view</span>
          </button>
        </div>
      )}
    </section>
  );
};
