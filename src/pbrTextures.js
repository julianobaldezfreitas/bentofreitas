import * as THREE from 'three';

function hash2i(ix, iy, period, seed) {
  const x = ((ix % period) + period) % period;
  const y = ((iy % period) + period) % period;
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function periodicNoise(u, v, freq, seed) {
  const x = u * freq;
  const y = v * freq;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);
  const a = hash2i(ix, iy, freq, seed);
  const b = hash2i(ix + 1, iy, freq, seed);
  const c = hash2i(ix, iy + 1, freq, seed);
  const d = hash2i(ix + 1, iy + 1, freq, seed);
  return (a * (1 - sx) + b * sx) * (1 - sy) + (c * (1 - sx) + d * sx) * sy;
}

function generateHeightField(size, category, seed = 101) {
  const h = new Float32Array(size * size);
  const tau = Math.PI * 2;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      let val = 0.5;
      if (category === 'concrete') {
        const n1 = periodicNoise(u, v, 4, seed);
        const n2 = periodicNoise(u, v, 10, seed + 17);
        const n3 = periodicNoise(u, v, 24, seed + 31);
        const streak = periodicNoise(u, v * 0.25, 12, seed + 53);
        const micro = hash2i(x, y, size, seed + 71);
        val = 0.30 * n1 + 0.26 * n2 + 0.20 * n3 + 0.14 * streak + 0.10 * micro;
      } else if (category === 'asphalt') {
        const n1 = periodicNoise(u, v, 6, seed + 5);
        const n2 = periodicNoise(u, v, 28, seed + 19);
        const grit = hash2i(x, y, size, seed + 89);
        const crack = Math.abs(periodicNoise(u, v, 8, seed + 113) - 0.5) < 0.018 ? -0.22 : 0.0;
        val = Math.max(0, Math.min(1, 0.25 * n1 + 0.35 * n2 + 0.40 * grit + crack));
      } else if (category === 'plaster') {
        const n1 = periodicNoise(u, v, 5, seed + 11);
        const n2 = periodicNoise(u, v, 16, seed + 29);
        const streak = periodicNoise(u * 1.5, v * 0.35, 10, seed + 47);
        val = 0.38 * n1 + 0.34 * n2 + 0.28 * streak;
      } else if (category === 'grass') {
        const tuft = periodicNoise(u, v, 8, seed + 13);
        const blade = periodicNoise(u * 2.0, v * 2.0, 24, seed + 41);
        const fine = hash2i(x, y, size, seed + 97);
        val = 0.34 * tuft + 0.38 * blade + 0.28 * fine;
      } else if (category === 'foliage') {
        const cluster = periodicNoise(u, v, 6, seed + 21);
        const leaf = periodicNoise(u, v, 18, seed + 61);
        const fine = periodicNoise(u, v, 36, seed + 83);
        val = 0.40 * cluster + 0.38 * leaf + 0.22 * fine;
      } else if (category === 'corrugated') {
        const wave = 0.5 + 0.42 * Math.sin(u * tau * 12);
        const grit = periodicNoise(u, v, 16, seed + 67);
        val = 0.72 * wave + 0.28 * grit;
      } else if (category === 'steel') {
        const brush = periodicNoise(u * 0.35, v * 2.0, 16, seed + 37);
        const wear = periodicNoise(u, v, 8, seed + 79);
        val = 0.55 * brush + 0.45 * wear;
      } else if (category === 'wood') {
        const ring = 0.5 + 0.35 * Math.sin((u * 10 + periodicNoise(u, v, 4, seed + 9) * 1.8) * tau);
        const fiber = periodicNoise(u * 2.0, v * 0.25, 20, seed + 43);
        val = 0.62 * ring + 0.38 * fiber;
      } else {
        // masonry / fallback
        val = 0.45 * periodicNoise(u, v, 12, seed) + 0.35 * periodicNoise(u, v, 28, seed + 23) + 0.20 * hash2i(x, y, size, seed + 59);
      }
      h[y * size + x] = val;
    }
  }
  return h;
}

function makeDataTexture(data, size, colorSpace, anisotropy) {
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = colorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = anisotropy;
  tex.needsUpdate = true;
  return tex;
}

function createCategoryMaps(category, size, anisotropy, config) {
  const h = generateHeightField(size, category);
  const count = size * size;
  const normalData = new Uint8Array(count * 4);
  const roughData = new Uint8Array(count * 4);
  const detailData = config.createDetail ? new Uint8Array(count * 4) : null;

  const strength = config.normalStrength ?? 2.0;
  const roughMin = config.roughMin ?? 0.72;
  const roughMax = config.roughMax ?? 0.96;
  const contrast = config.detailContrast ?? 0.08;

  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;

      const idx = y * size + x;
      const hVal = h[idx];

      // Gradiente Sobel periódico para normal map sem emendas
      const dx =
        (h[ym * size + xp] + 2 * h[y * size + xp] + h[yp * size + xp]) -
        (h[ym * size + xm] + 2 * h[y * size + xm] + h[yp * size + xm]);
      const dy =
        (h[yp * size + xm] + 2 * h[yp * size + x] + h[yp * size + xp]) -
        (h[ym * size + xm] + 2 * h[ym * size + x] + h[ym * size + xp]);

      let nx = -dx * strength;
      let ny = -dy * strength;
      let nz = 1.0;
      const invLen = 1.0 / Math.hypot(nx, ny, nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      const p4 = idx * 4;
      normalData[p4] = Math.round((nx * 0.5 + 0.5) * 255);
      normalData[p4 + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      normalData[p4 + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      normalData[p4 + 3] = 255;

      // Cavidades mais ásperas, saliências levemente menos ásperas
      const rVal = roughMax - hVal * (roughMax - roughMin);
      const rByte = Math.max(0, Math.min(255, Math.round(rVal * 255)));
      roughData[p4] = rByte;
      roughData[p4 + 1] = rByte;
      roughData[p4 + 2] = rByte;
      roughData[p4 + 3] = 255;

      if (detailData) {
        // Mapa neutro claro (~0.88..1.04) para modular mat.color preservando as cores originais
        const shade = Math.max(0.70, Math.min(1.0, 0.96 + (hVal - 0.5) * contrast * 2.0));
        const byteVal = Math.round(shade * 255);
        detailData[p4] = byteVal;
        detailData[p4 + 1] = byteVal;
        detailData[p4 + 2] = byteVal;
        detailData[p4 + 3] = 255;
      }
    }
  }

  return {
    normalMap: makeDataTexture(normalData, size, THREE.NoColorSpace, anisotropy),
    roughnessMap: makeDataTexture(roughData, size, THREE.NoColorSpace, anisotropy),
    detailMap: detailData ? makeDataTexture(detailData, size, THREE.SRGBColorSpace, anisotropy) : null,
  };
}

const MATERIAL_PROFILES = {
  Mat_Concrete_Light: { category: 'concrete', normalStrength: 2.2, normalScale: 0.45, roughMin: 0.78, roughMax: 0.95, createDetail: true, detailContrast: 0.08, envIntensity: 0.85 },
  Mat_Concrete_Weathered: { category: 'concrete', normalStrength: 2.6, normalScale: 0.55, roughMin: 0.82, roughMax: 0.98, createDetail: true, detailContrast: 0.11, envIntensity: 0.80 },
  Mat_Concrete_Dark: { category: 'concrete', normalStrength: 2.4, normalScale: 0.50, roughMin: 0.80, roughMax: 0.96, createDetail: true, detailContrast: 0.09, envIntensity: 0.85 },
  Mat_Sidewalk: { category: 'concrete', normalStrength: 2.5, normalScale: 0.52, roughMin: 0.82, roughMax: 0.96, createDetail: true, detailContrast: 0.09, envIntensity: 0.85 },
  Mat_Urban_Ground: { category: 'concrete', normalStrength: 2.4, normalScale: 0.50, roughMin: 0.86, roughMax: 0.98, createDetail: true, detailContrast: 0.10, envIntensity: 0.75 },
  Mat_Asphalt: { category: 'asphalt', normalStrength: 3.1, normalScale: 0.68, roughMin: 0.74, roughMax: 0.96, createDetail: true, detailContrast: 0.12, envIntensity: 0.95 },
  Mat_Precast_Wall: { category: 'concrete', normalStrength: 2.0, normalScale: 0.40, roughMin: 0.82, roughMax: 0.96, createDetail: false, envIntensity: 0.85 },
  Mat_Checker_Paver: { category: 'masonry', normalStrength: 2.2, normalScale: 0.44, roughMin: 0.78, roughMax: 0.94, createDetail: false, envIntensity: 0.92 },
  Mat_Shutter_White: { category: 'corrugated', normalStrength: 2.2, normalScale: 0.42, roughMin: 0.36, roughMax: 0.58, createDetail: false, envIntensity: 1.30 },
  Mat_GEB_Crest: { roughness: 0.42, metalness: 0.18, envIntensity: 1.25 },
  Mat_Pav_Memorial: { roughness: 0.22, metalness: 0.08, envIntensity: 1.15 },
  Mat_Pavilhao_WinGlass: { roughness: 0.12, metalness: 0.28, envIntensity: 1.55 },
  Mat_Frosted_Glass: { roughness: 0.44, metalness: 0.08, envIntensity: 1.15 },
  Mat_Aluminum: { category: 'steel', normalStrength: 1.2, normalScale: 0.22, roughMin: 0.28, roughMax: 0.44, createDetail: true, detailContrast: 0.04, envIntensity: 1.45 },
  Mat_CornerFlag: { category: 'plaster', normalStrength: 1.9, normalScale: 0.36, roughMin: 0.80, roughMax: 0.95, createDetail: false, envIntensity: 0.85 },
  Mat_Exposed_Brick: { category: 'masonry', normalStrength: 2.4, normalScale: 0.48, roughMin: 0.82, roughMax: 0.96, createDetail: false, envIntensity: 0.85 },
  Mat_Cobblestone: { category: 'masonry', normalStrength: 2.8, normalScale: 0.60, roughMin: 0.78, roughMax: 0.95, createDetail: false, envIntensity: 0.95 },
  Mat_Beige_Tile: { category: 'masonry', normalStrength: 1.5, normalScale: 0.28, roughMin: 0.55, roughMax: 0.78, createDetail: false, envIntensity: 1.15 },
  Mat_Pitch_Turf: { category: 'grass', normalStrength: 1.8, normalScale: 0.36, roughMin: 0.88, roughMax: 0.98, createDetail: false, repeat: [44, 30], envIntensity: 0.55 },
  Mat_Outer_Ground: { category: 'grass', normalStrength: 2.5, normalScale: 0.55, roughMin: 0.84, roughMax: 0.98, createDetail: true, detailContrast: 0.12, envIntensity: 0.75 },
  Mat_Dirt_Lot: { category: 'grass', normalStrength: 2.8, normalScale: 0.58, roughMin: 0.88, roughMax: 0.99, createDetail: true, detailContrast: 0.12, envIntensity: 0.70 },
  Mat_Tree_Foliage: { category: 'foliage', normalStrength: 2.4, normalScale: 0.55, roughMin: 0.78, roughMax: 0.95, createDetail: true, detailContrast: 0.14, envIntensity: 0.90 },
  Mat_Tree_FoliageDark: { category: 'foliage', normalStrength: 2.4, normalScale: 0.55, roughMin: 0.80, roughMax: 0.96, createDetail: true, detailContrast: 0.14, envIntensity: 0.90 },
  Mat_Tree_Trunk: { category: 'wood', normalStrength: 3.0, normalScale: 0.62, roughMin: 0.84, roughMax: 0.98, createDetail: true, detailContrast: 0.13, envIntensity: 0.75 },
  Mat_Wood_Timber: { category: 'wood', normalStrength: 2.6, normalScale: 0.50, roughMin: 0.68, roughMax: 0.90, createDetail: true, detailContrast: 0.12, envIntensity: 0.95 },
  Mat_Brasil_Red: { category: 'plaster', normalStrength: 1.6, normalScale: 0.30, roughMin: 0.65, roughMax: 0.86, createDetail: true, detailContrast: 0.06, envIntensity: 0.95 },
  Mat_West_RedWall: { category: 'plaster', normalStrength: 1.8, normalScale: 0.34, roughMin: 0.72, roughMax: 0.90, createDetail: true, detailContrast: 0.07, envIntensity: 0.90 },
  Mat_Stand_RedDeck: { category: 'concrete', normalStrength: 2.2, normalScale: 0.44, roughMin: 0.76, roughMax: 0.92, createDetail: true, detailContrast: 0.07, envIntensity: 0.90 },
  Mat_Black_Matte: { category: 'plaster', normalStrength: 1.6, normalScale: 0.28, roughMin: 0.68, roughMax: 0.88, createDetail: true, detailContrast: 0.05, envIntensity: 0.95 },
  Mat_White: { category: 'plaster', normalStrength: 1.4, normalScale: 0.24, roughMin: 0.60, roughMax: 0.82, createDetail: true, detailContrast: 0.04, envIntensity: 0.95 },
  Mat_Road_White: { category: 'asphalt', normalStrength: 2.0, normalScale: 0.42, roughMin: 0.78, roughMax: 0.94, createDetail: true, detailContrast: 0.05, envIntensity: 0.90 },
  Mat_Road_Yellow: { category: 'asphalt', normalStrength: 2.0, normalScale: 0.42, roughMin: 0.78, roughMax: 0.94, createDetail: true, detailContrast: 0.05, envIntensity: 0.90 },
  Mat_Ciclovia_Red: { category: 'asphalt', normalStrength: 2.5, normalScale: 0.50, roughMin: 0.78, roughMax: 0.94, createDetail: true, detailContrast: 0.08, envIntensity: 0.90 },
  Mat_Steel_Dark: { category: 'steel', normalStrength: 1.8, normalScale: 0.32, roughMin: 0.40, roughMax: 0.65, createDetail: true, detailContrast: 0.06, envIntensity: 1.25 },
  Mat_Rust_Lattice: { category: 'steel', normalStrength: 2.4, normalScale: 0.45, roughMin: 0.55, roughMax: 0.85, createDetail: true, detailContrast: 0.10, envIntensity: 1.10 },
  Mat_Yellow_Gate: { category: 'steel', normalStrength: 1.6, normalScale: 0.28, roughMin: 0.38, roughMax: 0.60, createDetail: true, detailContrast: 0.05, envIntensity: 1.20 },
  Mat_Yellow_Stair: { category: 'concrete', normalStrength: 2.2, normalScale: 0.44, roughMin: 0.72, roughMax: 0.90, createDetail: true, detailContrast: 0.06, envIntensity: 0.95 },
  Mat_Shutter_Brown: { category: 'corrugated', normalStrength: 2.4, normalScale: 0.48, roughMin: 0.45, roughMax: 0.70, createDetail: true, detailContrast: 0.07, envIntensity: 1.15 },
  Mat_Roof_Terracotta: { category: 'corrugated', normalStrength: 2.8, normalScale: 0.55, roughMin: 0.72, roughMax: 0.92, createDetail: true, detailContrast: 0.10, envIntensity: 0.95 },
  Mat_Roof_MetalDark: { category: 'corrugated', normalStrength: 2.5, normalScale: 0.48, roughMin: 0.40, roughMax: 0.65, createDetail: true, detailContrast: 0.06, envIntensity: 1.25 },
  Mat_Metal_Roof: { category: 'corrugated', normalStrength: 2.4, normalScale: 0.45, roughMin: 0.35, roughMax: 0.58, createDetail: true, detailContrast: 0.06, envIntensity: 1.35 },
  Mat_Apt_Charcoal: { category: 'plaster', normalStrength: 1.8, normalScale: 0.34, roughMin: 0.66, roughMax: 0.86, createDetail: true, detailContrast: 0.06, envIntensity: 0.95 },
  Mat_Neighbor_Cream: { category: 'plaster', normalStrength: 1.6, normalScale: 0.30, roughMin: 0.72, roughMax: 0.90, createDetail: true, detailContrast: 0.06, envIntensity: 0.90 },
  Mat_Wall_Peach: { category: 'plaster', normalStrength: 1.6, normalScale: 0.30, roughMin: 0.72, roughMax: 0.90, createDetail: true, detailContrast: 0.06, envIntensity: 0.90 },
  Mat_Wall_Pink: { category: 'plaster', normalStrength: 1.6, normalScale: 0.30, roughMin: 0.72, roughMax: 0.90, createDetail: true, detailContrast: 0.06, envIntensity: 0.90 },
  Mat_Wall_Ochre: { category: 'plaster', normalStrength: 1.7, normalScale: 0.32, roughMin: 0.74, roughMax: 0.92, createDetail: true, detailContrast: 0.06, envIntensity: 0.90 },
  Mat_Wall_Salmon: { category: 'plaster', normalStrength: 1.6, normalScale: 0.30, roughMin: 0.72, roughMax: 0.90, createDetail: true, detailContrast: 0.06, envIntensity: 0.90 },
  Mat_Wall_SageGreen: { category: 'plaster', normalStrength: 1.6, normalScale: 0.30, roughMin: 0.70, roughMax: 0.88, createDetail: true, detailContrast: 0.06, envIntensity: 0.90 },
  Mat_Wall_SkyBlue: { category: 'plaster', normalStrength: 1.6, normalScale: 0.30, roughMin: 0.70, roughMax: 0.88, createDetail: true, detailContrast: 0.06, envIntensity: 0.90 },
  Mat_Wall_CobaltBlue: { category: 'plaster', normalStrength: 1.6, normalScale: 0.30, roughMin: 0.68, roughMax: 0.86, createDetail: true, detailContrast: 0.06, envIntensity: 0.95 },
  Mat_Wall_Mustard: { category: 'plaster', normalStrength: 1.6, normalScale: 0.30, roughMin: 0.70, roughMax: 0.88, createDetail: true, detailContrast: 0.06, envIntensity: 0.90 },
  Mat_Car_Silver: { roughness: 0.22, metalness: 0.72, envIntensity: 1.65 },
  Mat_Car_Dark: { roughness: 0.22, metalness: 0.58, envIntensity: 1.55 },
  Mat_Car_Blue: { roughness: 0.24, metalness: 0.62, envIntensity: 1.60 },
  Mat_Car_Grey: { roughness: 0.24, metalness: 0.56, envIntensity: 1.55 },
  Mat_Glass_Dark: { roughness: 0.07, metalness: 0.22, envIntensity: 1.80 },
  Mat_SalaoHonra_Glass: { roughness: 0.06, metalness: 0.26, envIntensity: 1.90 },
  Mat_Balcony_Glass: { roughness: 0.09, metalness: 0.18, envIntensity: 1.70 },
  Mat_Pitch_Win_Glass: { roughness: 0.06, metalness: 0.18, envIntensity: 1.75 },
};

const activeGeneratedTextures = [];
let appliedTexSize = 0;
let appliedAnisotropy = 0;

export function disposeGeneratedPBRTextures() {
  while (activeGeneratedTextures.length > 0) {
    const tex = activeGeneratedTextures.pop();
    tex.dispose();
  }
  appliedTexSize = 0;
  appliedAnisotropy = 0;
}

export function applyProceduralPBRMaterials(materials, texSize = 512, anisotropy = 4) {
  if (appliedTexSize === texSize && activeGeneratedTextures.length > 0) {
    if (appliedAnisotropy === anisotropy) return;
    for (const mat of materials) {
      if (!mat) continue;
      for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap']) {
        if (mat[k]) {
          mat[k].anisotropy = anisotropy;
          mat[k].needsUpdate = true;
        }
      }
    }
    appliedAnisotropy = anisotropy;
    return;
  }

  disposeGeneratedPBRTextures();
  appliedTexSize = texSize;
  appliedAnisotropy = anisotropy;
  const cache = new Map();

  for (const mat of materials) {
    if (!mat) continue;
    const profile = MATERIAL_PROFILES[mat.name];
    if (!profile) {
      if (mat.userData.hasVertexColors) {
      mat.vertexColors = true;
    }

    for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap']) {
        if (mat[k]) mat[k].anisotropy = anisotropy;
      }
      continue;
    }

    if (typeof profile.roughness === 'number') mat.roughness = profile.roughness;
    if (typeof profile.metalness === 'number') mat.metalness = profile.metalness;
    if (typeof profile.envIntensity === 'number') mat.envMapIntensity = profile.envIntensity;

    if (profile.category) {
      const cacheKey = `${profile.category}_${profile.normalStrength}_${profile.roughMin}_${profile.roughMax}_${Boolean(profile.createDetail)}_${texSize}`;
      let maps = cache.get(cacheKey);
      if (!maps) {
        maps = createCategoryMaps(profile.category, texSize, anisotropy, profile);
        cache.set(cacheKey, maps);
        activeGeneratedTextures.push(maps.normalMap, maps.roughnessMap);
        if (maps.detailMap) activeGeneratedTextures.push(maps.detailMap);
      }

      let normalTex = maps.normalMap;
      let roughTex = maps.roughnessMap;
      if (profile.repeat) {
        normalTex = normalTex.clone();
        normalTex.repeat.set(profile.repeat[0], profile.repeat[1]);
        normalTex.needsUpdate = true;
        roughTex = roughTex.clone();
        roughTex.repeat.set(profile.repeat[0], profile.repeat[1]);
        roughTex.needsUpdate = true;
        activeGeneratedTextures.push(normalTex, roughTex);
      }

      mat.normalMap = normalTex;
      mat.normalScale.set(profile.normalScale, profile.normalScale);
      mat.roughnessMap = roughTex;
      mat.roughness = 1.0;

      if (profile.createDetail && maps.detailMap && !mat.userData.hasBakedColorMap) {
        mat.map = maps.detailMap;
      }
    }

    if (mat.userData.hasVertexColors) {
      mat.vertexColors = true;
    }

    for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap']) {
      if (mat[k]) {
        mat[k].anisotropy = anisotropy;
      }
    }
    mat.needsUpdate = true;
  }
}
