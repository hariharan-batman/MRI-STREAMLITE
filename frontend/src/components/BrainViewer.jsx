import { Html, Line, OrbitControls } from '@react-three/drei';
import { Canvas, useLoader } from '@react-three/fiber';
import { Suspense, useEffect, useMemo, useState } from 'react';
import * as THREE from 'three';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import { resolveApiUrl } from '../api';

function LoadingState() {
  return (
    <Html center>
      <div className="viewer-loading">Loading 3D mesh...</div>
    </Html>
  );
}

function SurfaceMesh({ url, color, opacity, roughness, metalness, onBoundsReady, offset }) {
  const geometry = useLoader(STLLoader, url);

  useEffect(() => {
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    if (geometry.boundingBox && onBoundsReady) {
      onBoundsReady(geometry.boundingBox.clone());
    }
  }, [geometry, onBoundsReady]);

  const meshPosition = useMemo(() => [offset.x, offset.y, offset.z], [offset]);

  return (
    <mesh geometry={geometry} position={meshPosition} castShadow receiveShadow>
      <meshStandardMaterial
        color={color}
        transparent={opacity < 1}
        opacity={opacity}
        roughness={roughness}
        metalness={metalness}
      />
    </mesh>
  );
}

function AnnotationLayer({ annotations, fallbackBounds, offset }) {
  const lines = useMemo(() => {
    if (annotations && annotations.length > 0) {
      return annotations
        .map((item) => ({
          start: item.start,
          end: item.end,
          label: item.label || 'annotation',
        }))
        .filter((item) => Array.isArray(item.start) && Array.isArray(item.end));
    }

    if (!fallbackBounds) {
      return [];
    }

    const center = fallbackBounds.getCenter(new THREE.Vector3());
    const size = fallbackBounds.getSize(new THREE.Vector3());
    const start = center
      .clone()
      .add(new THREE.Vector3(size.x * 0.75 + 6, size.y * 0.2 + 6, size.z * 0.75 + 6));

    return [{ start: start.toArray(), end: center.toArray(), label: 'suspicious region' }];
  }, [annotations, fallbackBounds]);

  if (!lines.length) {
    return null;
  }

  return (
    <group position={[offset.x, offset.y, offset.z]}>
      {lines.map((line, index) => (
        <group key={`${line.label}-${index}`}>
          <Line points={[line.start, line.end]} color="#FFB14A" lineWidth={2} />
          <mesh position={line.end}>
            <sphereGeometry args={[1.8, 16, 16]} />
            <meshStandardMaterial color="#FFB14A" emissive="#A5611A" emissiveIntensity={0.35} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

function BrainViewer({ brainMeshUrl, maskMeshUrl, renderImageUrl, annotations, showMask }) {
  const [brainBounds, setBrainBounds] = useState(null);
  const [maskBounds, setMaskBounds] = useState(null);

  const resolvedBrainMeshUrl = resolveApiUrl(brainMeshUrl);
  const resolvedMaskMeshUrl = resolveApiUrl(maskMeshUrl);
  const resolvedRenderUrl = resolveApiUrl(renderImageUrl);

  const sceneOffset = useMemo(() => {
    if (!brainBounds) {
      return new THREE.Vector3(0, 0, 0);
    }
    return brainBounds.getCenter(new THREE.Vector3()).multiplyScalar(-1);
  }, [brainBounds]);

  if (!resolvedBrainMeshUrl) {
    if (resolvedRenderUrl) {
      return (
        <div className="viewer-fallback">
          <img src={resolvedRenderUrl} alt="rendered reconstruction" />
        </div>
      );
    }

    return (
      <div className="viewer-fallback">
        <p>3D mesh unavailable. Slice views and report are still available.</p>
      </div>
    );
  }

  return (
    <div className="viewer-canvas-wrap">
      <Canvas camera={{ position: [145, 105, 145], fov: 42 }} shadows>
        <color attach="background" args={['#0E1622']} />
        <ambientLight intensity={0.55} />
        <directionalLight position={[120, 100, 60]} intensity={0.85} castShadow />
        <directionalLight position={[-90, -40, 70]} intensity={0.35} />

        <Suspense fallback={<LoadingState />}>
          <SurfaceMesh
            url={resolvedBrainMeshUrl}
            color="#CCD4DD"
            opacity={1}
            roughness={0.4}
            metalness={0.18}
            onBoundsReady={setBrainBounds}
            offset={sceneOffset}
          />

          {showMask && resolvedMaskMeshUrl && (
            <SurfaceMesh
              url={resolvedMaskMeshUrl}
              color="#FF6170"
              opacity={0.45}
              roughness={0.18}
              metalness={0.06}
              onBoundsReady={setMaskBounds}
              offset={sceneOffset}
            />
          )}

          <AnnotationLayer
            annotations={annotations}
            fallbackBounds={maskBounds}
            offset={sceneOffset}
          />
        </Suspense>

        <OrbitControls enablePan enableZoom enableRotate dampingFactor={0.08} />
      </Canvas>
    </div>
  );
}

export default BrainViewer;
