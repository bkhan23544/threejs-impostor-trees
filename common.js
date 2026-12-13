import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export const GRID = 12;      // 12 x 12 = 144 views
export const FRAME = 512;    // pixels per view in the baked master atlases
export const WEB_FRAME = 4096 / GRID;   // pixels per view in the page (see WEB sizes in build.py)

// Hemi-octahedral mapping: grid uv in [0,1]^2 <-> direction from tree to camera (y >= 0)
export function gridToDir(u, v) {
  const ex = u * 2 - 1, ey = v * 2 - 1;
  const x = (ex + ey) * 0.5, z = (ex - ey) * 0.5;
  return new THREE.Vector3(x, 1 - Math.abs(x) - Math.abs(z), z).normalize();
}
export function dirToGrid(d) {
  const y = Math.max(d.y, 0.001);
  const s = Math.abs(d.x) + y + Math.abs(d.z);
  const x = d.x / s, z = d.z / s;
  return [(x + z) * 0.5 + 0.5, (x - z) * 0.5 + 0.5];
}
// Camera basis of one atlas view (the shader uses exactly the same one)
export function frameBasis(d) {
  const ref = Math.abs(d.y) > 0.999 ? new THREE.Vector3(0, 0, -1) : new THREE.Vector3(0, 1, 0);
  const right = new THREE.Vector3().crossVectors(ref, d).normalize();
  const up = new THREE.Vector3().crossVectors(d, right);
  return { right, up };
}

// The model uses KHR_materials_pbrSpecularGlossiness, which three.js no longer
// reads, so the textures are pulled straight from the glTF.
export async function loadTree(buffer) {
  const gltf = await new GLTFLoader().parseAsync(buffer, '');
  const json = gltf.parser.json;
  gltf.scene.updateMatrixWorld(true);
  const found = [];
  gltf.scene.traverse(o => { if (o.isMesh) found.push(o); });

  const cache = new Map();
  const tex = async i => {
    if (!cache.has(i)) {
      const t = (await gltf.parser.getDependency('texture', i)).clone();
      t.colorSpace = THREE.NoColorSpace;
      t.anisotropy = 8;
      t.needsUpdate = true;
      cache.set(i, t);
    }
    return cache.get(i);
  };

  const parts = [];
  for (const mesh of found) {
    const idx = gltf.parser.associations.get(mesh);
    const def = json.meshes[idx.meshes].primitives[idx.primitives ?? 0];
    const m = json.materials[def.material];
    const geometry = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld);
    parts.push({
      geometry,
      leaf: m.alphaMode === 'BLEND',
      map: await tex(m.extensions.KHR_materials_pbrSpecularGlossiness.diffuseTexture.index),
      normalMap: await tex(m.normalTexture.index),
    });
  }

  const box = new THREE.Box3();
  parts.forEach(p => { p.geometry.computeBoundingBox(); box.union(p.geometry.boundingBox); });
  const center = box.getCenter(new THREE.Vector3());
  let r2 = 0;
  const v = new THREE.Vector3();
  parts.forEach(p => {
    const pos = p.geometry.attributes.position;
    for (let i = 0; i < pos.count; i++) r2 = Math.max(r2, v.fromBufferAttribute(pos, i).distanceToSquared(center));
  });
  const triangles = parts.reduce((s, p) => s + p.geometry.index.count / 3, 0);
  return { parts, center, radius: Math.sqrt(r2) * 1.01, box, triangles };
}

export const MESH_VERT = /* glsl */`
  attribute vec4 tangent;
  attribute float ao;
  varying vec2 vUv; varying vec3 vN, vT, vB, vPos; varying float vAo;
  void main() {
    vUv = uv; vAo = ao;
    vec4 w = modelMatrix * vec4(position, 1.0);
    vPos = w.xyz;
    vN = normalize(mat3(modelMatrix) * normal);
    vT = normalize(mat3(modelMatrix) * tangent.xyz);
    vB = normalize(cross(vN, vT) * tangent.w);
    gl_Position = projectionMatrix * viewMatrix * w;
  }`;

export const MESH_NORMAL = /* glsl */`
  vec3 surfaceNormal() {
    float face = gl_FrontFacing ? 1.0 : -1.0;
    vec3 m = texture2D(normalMap, vUv).xyz * 2.0 - 1.0;
    return normalize(mat3(normalize(vT) * face, normalize(vB) * face, normalize(vN) * face) * m);
  }`;
