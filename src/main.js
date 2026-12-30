import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { CSM } from 'three/examples/jsm/csm/CSM.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { FXAAShader } from 'three/examples/jsm/shaders/FXAAShader.js';
import { applyProceduralPBRMaterials } from './pbrTextures.js';
import {
  computeBoundsTree,
  disposeBoundsTree,
  acceleratedRaycast,
} from 'three-mesh-bvh';

// Ativa aceleração BVH nativa no Three.js
THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

const MODEL_URL = '/Estadio_Bento_Freitas_Blender.glb?v=257';
const CHAIRS_URL = '/Pav_Social_Chairs.glb?v=210';
const STADIUM_SCALE = 1.0; // Modelo do Blender já em escala real (1 unidade = 1 metro)

// Limites oeste, leste, sul e norte do mapa recortado (atrás das 4 bordas construídas)
const WEST_MAP_MIN_U = -89.2 + 0.45;
const SOUTH_CUT_SLOPE = 4.30 / 200.7;
const NORTH_CUT_SLOPE = 7.85 / 314.2;
function getSouthMapMinV(u) {
  return -171.30 + (u + 89.2) * SOUTH_CUT_SLOPE + 0.45;
}
function getNorthMapMaxV(u) {
  return 166.20 + (u + 89.2) * NORTH_CUT_SLOPE - 0.45;
}
function getEastMapMaxX(wz) {
  return 145.50 + 0.050 * wz - 0.45;
}

// Física do jogador (em metros)
const PLAYER_RADIUS = 0.42;
const PLAYER_HEIGHT = 1.78;
const EYE_HEIGHT = 1.65;
const THIRD_PERSON_DEFAULT_DIST = 4.2;
const THIRD_PERSON_MIN_DIST = 2.0;
const THIRD_PERSON_MAX_DIST = 8.5;
const THIRD_PERSON_SHOULDER_OFFSET = 0.28;
const WALK_SPEED = 7.0;
const SPRINT_SPEED = 16.0;
const FLY_SPEED = 20.0;
const FLY_SPRINT_SPEED = 45.0;
const JUMP_SPEED = 8.2;
const GRAVITY = 22.0;
const PHYSICS_STEPS = 5;
const MAX_STEP_UP = 0.56; // Sobe degraus altos da arquibancada (0.48m) sem precisar pular

// Canal do Pepino — Água animada e física de nado/mergulho
const WATER_SURFACE_Y = -1.35;
const CANAL_BED_Y = -1.95;
const CANAL_HALF_WIDTH = 3.78;
const SWIM_EYE_HEIGHT = 0.85;
const SWIM_SPEED = 4.6;
const SWIM_SPRINT_SPEED = 7.2;
const SWIM_VERTICAL_SPEED = 3.2;
const CANAL_POINTS_XZ = [
  [92.24, -146.80],
  [93.2, -129.8],
  [95.6, -104.1],
  [107.7, 59.9],
  [114.9, 181.3],
  [117.88, 217.35],
];

// Referência georreferenciada do estádio (19.585°) e 4 portas interativas sob as escadas da Arquibancada Sul
const PITCH_AZIMUTH_RAD = THREE.MathUtils.degToRad(19.585);
const COS_AZ = Math.cos(PITCH_AZIMUTH_RAD);
const SIN_AZ = Math.sin(PITCH_AZIMUTH_RAD);
const DOOR_W = 1.40;
const DOOR_H = 2.02;
const DOOR_THICK = 0.08;
const SOUTH_DOORS_SPEC = [
  { id: 'E1', label: 'Acesso Sul 1 (Leste)', yStad: 27.5, hingeSide: 1 },
  { id: 'E2', label: 'Acesso Sul 2 (Centro-Leste)', yStad: 9.5, hingeSide: -1 },
  { id: 'W1', label: 'Acesso Sul 3 (Centro-Oeste)', yStad: -9.5, hingeSide: 1 },
  { id: 'W2', label: 'Acesso Sul 4 (Oeste)', yStad: -26.5, hingeSide: -1 },
];

function stadiumToWorld(xStad, yStad, zStad = 0) {
  return new THREE.Vector3(
    -xStad * SIN_AZ + yStad * COS_AZ,
    zStad,
    xStad * COS_AZ + yStad * SIN_AZ
  );
}

// Elementos de UI
const canvas = document.getElementById('game-canvas');
const waterOverlay = document.getElementById('water-overlay');
const crosshairEl = document.getElementById('crosshair');
const interactPrompt = document.getElementById('interact-prompt');
const loadingScreen = document.getElementById('loading-screen');
const loadingStatus = document.getElementById('loading-status');
const progressBar = document.getElementById('progress-bar');
const progressPercent = document.getElementById('progress-percent');
const menuScreen = document.getElementById('menu-screen');
const playBtn = document.getElementById('play-btn');
const hud = document.getElementById('hud');
const hudHints = document.getElementById('hud-hints');
const modeIndicator = document.getElementById('mode-indicator');
const viewToggleBtn = document.getElementById('view-toggle-btn');
const timeIndicator = document.getElementById('time-indicator');
const compassIndicator = document.getElementById('compass-indicator');
const coordsIndicator = document.getElementById('coords-indicator');
const fpsIndicator = document.getElementById('fps-indicator');
const toastEl = document.getElementById('toast');
const rotateScreen = document.getElementById('rotate-screen');
const sensSlider = document.getElementById('sens-slider');
const sensValue = document.getElementById('sens-value');
const hudMenuBtn = document.getElementById('hud-menu-btn');
const touchControls = document.getElementById('touch-controls');
const joystickZone = document.getElementById('joystick-zone');
const joystickKnob = document.getElementById('joystick-knob');
const touchJumpBtn = document.getElementById('touch-jump-btn');
const touchDescendBtn = document.getElementById('touch-descend-btn');
const touchViewBtn = document.getElementById('touch-view-btn');
const touchFlyBtn = document.getElementById('touch-fly-btn');
const touchTimeBtn = document.getElementById('touch-time-btn');

// Cena e Renderizador
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.shadowMap.autoUpdate = false;
renderer.shadowMap.needsUpdate = true;

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  72,
  window.innerWidth / window.innerHeight,
  0.15,
  480
);
camera.rotation.order = 'YXZ';

// Ambiente PBR ao ar livre sincronizado dinamicamente com o céu/horário (IBL realista via PMREM)
const pmremGenerator = new THREE.PMREMGenerator(renderer);
pmremGenerator.compileEquirectangularShader();
let currentEnvRenderTarget = null;

const envUniforms = {
  topColor: { value: new THREE.Color(0x1b264f) },
  horizonColor: { value: new THREE.Color(0xe86b3a) },
  bottomColor: { value: new THREE.Color(0x283024) },
  sunDirection: { value: new THREE.Vector3(0.62, 0.22, -0.75).normalize() },
  sunColor: { value: new THREE.Color(0xffd09b) },
  sunBoost: { value: 3.4 },
};
const envScene = new THREE.Scene();
const envSkyMesh = new THREE.Mesh(
  new THREE.SphereGeometry(50, 24, 16),
  new THREE.ShaderMaterial({
    uniforms: envUniforms,
    side: THREE.BackSide,
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 topColor;
      uniform vec3 horizonColor;
      uniform vec3 bottomColor;
      uniform vec3 sunDirection;
      uniform vec3 sunColor;
      uniform float sunBoost;
      varying vec3 vDir;
      void main() {
        vec3 d = normalize(vDir);
        float h = d.y;
        vec3 col = mix(horizonColor, topColor, pow(max(h, 1e-4), 0.55));
        col = mix(col, bottomColor, pow(max(-h, 1e-4), 0.45));
        float s = max(dot(d, normalize(sunDirection)), 1e-4);
        col += sunColor * (pow(s, 18.0) * 0.55 + pow(s, 180.0) * sunBoost);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })
);
envScene.add(envSkyMesh);

function updateSkyEnvironment(p) {
  envUniforms.topColor.value.setHex(p.topColor);
  envUniforms.horizonColor.value.setHex(p.horizonColor);
  envUniforms.bottomColor.value.setHex(p.hemiGround);
  envUniforms.sunDirection.value.copy(p.sunDir);
  envUniforms.sunColor.value.setHex(p.sunColor);
  envUniforms.sunBoost.value = p.sunIntensity > 1.2 ? 3.4 : 0.85;
  const nextTarget = pmremGenerator.fromScene(envScene, 0.025);
  scene.environment = nextTarget.texture;
  if (currentEnvRenderTarget) {
    currentEnvRenderTarget.dispose();
  }
  currentEnvRenderTarget = nextTarget;
}

// Curva AgX + sRGB autocontida para shaders customizados em modo direto ("Baixa", sem EffectComposer)
const AGX_DIRECT_OUTPUT_GLSL = `
  vec3 agxDirectContrast(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  }
  vec3 applyAgXDirectOutput(vec3 color, float exposure) {
    const mat3 toRec2020 = mat3(
      vec3(0.6274, 0.0691, 0.0164),
      vec3(0.3293, 0.9195, 0.0880),
      vec3(0.0433, 0.0113, 0.8956)
    );
    const mat3 toLinearSrgb = mat3(
      vec3(1.6605, -0.1246, -0.0182),
      vec3(-0.5876, 1.1329, -0.1006),
      vec3(-0.0728, -0.0083, 1.1187)
    );
    const mat3 insetMat = mat3(
      vec3(0.856627153315983, 0.137318972929847, 0.11189821299995),
      vec3(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
      vec3(0.0482516061458583, 0.101439036467562, 0.811302368396859)
    );
    const mat3 outsetMat = mat3(
      vec3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
      vec3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
      vec3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405)
    );
    color = max(color, vec3(0.0)) * exposure;
    color = insetMat * (toRec2020 * color);
    color = clamp((log2(max(color, 1e-10)) + 12.47393) / 16.5, 0.0, 1.0);
    color = outsetMat * agxDirectContrast(color);
    color = toLinearSrgb * pow(max(color, vec3(0.0)), vec3(2.2));
    color = clamp(color, 0.0, 1.0);
    return mix(color * 12.92, pow(color, vec3(0.41666)) * 1.055 - vec3(0.055), step(vec3(0.0031308), color));
  }
`;

// Céu procedural fullscreen ray-cast (zero vértices/arestas no céu, estrelas, nuvens e dithering)
const skyUniforms = {
  uTime: { value: 0 },
  uInvProj: { value: new THREE.Matrix4() },
  uCamWorld: { value: new THREE.Matrix4() },
  uDirectOutput: { value: 0.0 },
  uDirectExposure: { value: 1.04 },
  topColor: { value: new THREE.Color(0x1e2952) },
  horizonColor: { value: new THREE.Color(0xf97316) },
  bottomColor: { value: new THREE.Color(0x1f1924) },
  sunDirection: { value: new THREE.Vector3(0.6, 0.22, -0.76).normalize() },
  sunColor: { value: new THREE.Color(0xffd2a6) },
  sunSize: { value: 0.9985 },
  cloudColor: { value: new THREE.Color(0xffdfc2) },
  cloudDensity: { value: 0.38 },
  starIntensity: { value: 0.2 },
};

const skyMaterial = new THREE.ShaderMaterial({
  uniforms: skyUniforms,
  depthTest: false,
  depthWrite: false,
  vertexShader: `
    varying vec2 vNdc;
    void main() {
      vNdc = position.xy;
      gl_Position = vec4(position.xy, 0.999999, 1.0);
    }
  `,
  fragmentShader: `
    uniform float uTime;
    uniform mat4 uInvProj;
    uniform mat4 uCamWorld;
    uniform float uDirectOutput;
    uniform float uDirectExposure;
    uniform vec3 topColor;
    uniform vec3 horizonColor;
    uniform vec3 bottomColor;
    uniform vec3 sunDirection;
    uniform vec3 sunColor;
    uniform float sunSize;
    uniform vec3 cloudColor;
    uniform float cloudDensity;
    uniform float starIntensity;
    varying vec2 vNdc;

    ${AGX_DIRECT_OUTPUT_GLSL}

    float hash21(vec2 p) {
      p = fract(p * vec2(123.34, 456.21));
      p += dot(p, p + 45.32);
      return fract(p.x * p.y);
    }

    vec2 hash22(vec2 p) {
      float n = sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123;
      return normalize(vec2(fract(n) - 0.5, fract(n * 1.6180339) - 0.5) + 1e-4);
    }

    float gradNoise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
      float a = dot(hash22(i), f);
      float b = dot(hash22(i + vec2(1.0, 0.0)), f - vec2(1.0, 0.0));
      float c = dot(hash22(i + vec2(0.0, 1.0)), f - vec2(0.0, 1.0));
      float d = dot(hash22(i + vec2(1.0, 1.0)), f - vec2(1.0, 1.0));
      return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 0.5 + 0.5;
    }

    float fbmClouds(vec2 p) {
      float v = 0.0;
      float a = 0.5;
      mat2 m = mat2(0.8, 0.6, -0.6, 0.8);
      for (int i = 0; i < 4; i++) {
        v += a * gradNoise(p);
        p = m * p * 2.05;
        a *= 0.5;
      }
      return v;
    }

    void main() {
      vec4 viewPos = uInvProj * vec4(vNdc, 1.0, 1.0);
      vec3 viewDir = normalize(viewPos.xyz / viewPos.w);
      vec3 dir = normalize((uCamWorld * vec4(viewDir, 0.0)).xyz);
      float h = dir.y;
      vec3 col = mix(horizonColor, topColor, pow(max(h, 1e-4), 0.55));
      col = mix(col, bottomColor, pow(max(-h, 1e-4), 0.6));

      float sunDot = max(dot(dir, normalize(sunDirection)), 1e-4);
      float sunGlow = pow(sunDot, 28.0) * 0.42 + pow(sunDot, 6.0) * 0.14;
      float sunDisc = smoothstep(sunSize, sunSize + 0.0008, sunDot);
      col += sunColor * (sunGlow + sunDisc * 1.45);

      if (h > 0.10 && starIntensity > 0.01) {
        vec2 starUv = (dir.xz / (h + 0.35)) * 120.0;
        vec2 cell = floor(starUv);
        vec2 f = fract(starUv) - 0.5;
        float rnd = hash21(cell);
        if (rnd > 0.986) {
          float tw = 0.65 + 0.35 * sin(uTime * 2.4 + rnd * 90.0);
          float starDot = smoothstep(0.24, 0.02, length(f)) * smoothstep(0.10, 0.35, h);
          col += vec3(0.88, 0.93, 1.0) * starDot * tw * starIntensity;
        }
      }

      if (h > 0.01 && cloudDensity > 0.01) {
        vec2 uv = (dir.xz / (h + 0.32)) * 0.55 + vec2(uTime * 0.0045, uTime * 0.0022);
        float n = fbmClouds(uv);
        float cMask = smoothstep(0.47, 0.82, n) * smoothstep(0.01, 0.24, h) * cloudDensity;
        vec3 litCloud = mix(cloudColor, sunColor, pow(sunDot, 4.0) * 0.55);
        col = mix(col, litCloud, clamp(cMask, 0.0, 0.82));
      }

      // Dithering triangular suave para eliminar bandas no degradê do céu
      float dither = hash21(gl_FragCoord.xy + fract(uTime) * 13.0) + hash21(gl_FragCoord.xy + 19.7) - 1.0;
      col += dither / 255.0;
      col = max(col, vec3(0.0));
      if (uDirectOutput > 0.5) {
        col = applyAgXDirectOutput(col, uDirectExposure);
      }

      gl_FragColor = vec4(col, 1.0);
    }
  `,
});

const skyDome = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), skyMaterial);
skyDome.position.set(0, -5000, 0);
skyDome.frustumCulled = false;
skyDome.renderOrder = -1000;
scene.add(skyDome);

// Utilitários geométricos do Canal do Pepino (coordenadas Three.js X/Z)
function getCanalDistanceAndFlow(x, z) {
  let bestDistSq = Infinity;
  let flowX = 0;
  let flowZ = 1;
  for (let i = 0; i < CANAL_POINTS_XZ.length - 1; i++) {
    const [ax, az] = CANAL_POINTS_XZ[i];
    const [bx, bz] = CANAL_POINTS_XZ[i + 1];
    const abx = bx - ax;
    const abz = bz - az;
    const lenSq = abx * abx + abz * abz;
    const t = lenSq < 1e-6 ? 0 : Math.max(0, Math.min(1, ((x - ax) * abx + (z - az) * abz) / lenSq));
    const cx = ax + abx * t;
    const cz = az + abz * t;
    const dx = x - cx;
    const dz = z - cz;
    const dSq = dx * dx + dz * dz;
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      const len = Math.sqrt(lenSq) || 1;
      flowX = abx / len;
      flowZ = abz / len;
    }
  }
  return { dist: Math.sqrt(bestDistSq), dirX: flowX, dirZ: flowZ };
}

function isInsideCanalXZ(x, z, margin = 0) {
  if (z < -148.0 || z > 218.5) return false;
  return getCanalDistanceAndFlow(x, z).dist <= CANAL_HALF_WIDTH + margin;
}

// Shader procedural de água animada para o Canal do Pepino
const waterUniforms = {
  uTime: { value: 0 },
  uSunDir: { value: new THREE.Vector3(0.62, 0.22, -0.75).normalize() },
  uSunColor: { value: new THREE.Color(0xffd09b) },
  uSkyColor: { value: new THREE.Color(0xe86b3a) },
  uDeepColor: { value: new THREE.Color(0x093842) },
  uShallowColor: { value: new THREE.Color(0x166d78) },
  uFogColor: { value: new THREE.Color(0x5c3a3a) },
  uFogDensity: { value: 0.0011 },
  uPlayerPos: { value: new THREE.Vector3(0, 0, 0) },
  uPlayerRipple: { value: 0 },
  uDirectOutput: { value: 0.0 },
  uDirectExposure: { value: 1.04 },
};

let canalWaterMesh = null;
let underwaterBubbles = null;
let bubbleBaseOffsets = null;
const interactiveDoors = [];
let activeDoor = null;
let chainlinkMeshMaterial = null;

function createSouthEmergencyDoors() {
  const matMetal = new THREE.MeshStandardMaterial({ color: 0x22272f, roughness: 0.52, metalness: 0.48 });
  const matInset = new THREE.MeshStandardMaterial({ color: 0x161a20, roughness: 0.65, metalness: 0.35 });
  const matRedTrim = new THREE.MeshStandardMaterial({ color: 0xb91c1c, roughness: 0.62, metalness: 0.12 });
  const matHandle = new THREE.MeshStandardMaterial({ color: 0xdbe2ea, roughness: 0.25, metalness: 0.85 });
  const matGlass = new THREE.MeshStandardMaterial({ color: 0x182530, roughness: 0.15, metalness: 0.35 });
  const matHinge = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.4, metalness: 0.75 });
  for (const dm of [matMetal, matInset, matRedTrim, matHandle, matGlass, matHinge]) {
    registerLitMaterial(dm);
  }

  const baseYaw = -PITCH_AZIMUTH_RAD;
  const eastBaseYaw = -Math.PI / 2 - PITCH_AZIMUTH_RAD;
  const allStandDoors = [
    ...SOUTH_DOORS_SPEC.map((s) => ({ ...s, axis: 'y', xDoor: 56.18, inwardSign: 1, yaw: baseYaw })),
    { id: 'NW2', axis: 'y', yStad: -24.5, hingeSide: -1, label: 'Acesso Norte 1 (Oeste)', xDoor: -56.18, inwardSign: -1, yaw: baseYaw },
    { id: 'NW1', axis: 'y', yStad: -9.0, hingeSide: 1, label: 'Acesso Norte 2 (Centro-Oeste)', xDoor: -56.18, inwardSign: -1, yaw: baseYaw },
    { id: 'NE2', axis: 'y', yStad: 8.5, hingeSide: -1, label: 'Acesso Norte 3 (Centro-Leste)', xDoor: -56.18, inwardSign: -1, yaw: baseYaw },
    { id: 'NE1', axis: 'y', yStad: 23.5, hingeSide: 1, label: 'Acesso Norte 4 (Leste)', xDoor: -56.18, inwardSign: -1, yaw: baseYaw },
    { id: 'GE1', axis: 'x', xStad: -39.0, hingeSide: -1, label: 'Acesso Geral 1 (Norte)', yDoor: 38.68, inwardSign: -1, yaw: eastBaseYaw },
    { id: 'GE2', axis: 'x', xStad: -23.5, hingeSide: 1, label: 'Acesso Geral 2 (Norte-Centro)', yDoor: 38.68, inwardSign: -1, yaw: eastBaseYaw },
    { id: 'GE3', axis: 'x', xStad: -8.5, hingeSide: -1, label: 'Acesso Geral 3 (Meio-Norte)', yDoor: 38.68, inwardSign: -1, yaw: eastBaseYaw },
    { id: 'GE4', axis: 'x', xStad: 10.0, hingeSide: 1, label: 'Acesso Geral 4 (Meio-Sul)', yDoor: 38.68, inwardSign: -1, yaw: eastBaseYaw },
    { id: 'GE5', axis: 'x', xStad: 26.0, hingeSide: -1, label: 'Acesso Geral 5 (Sul-Centro)', yDoor: 38.68, inwardSign: -1, yaw: eastBaseYaw },
    { id: 'GE6', axis: 'x', xStad: 41.5, hingeSide: 1, label: 'Acesso Geral 6 (Sul)', yDoor: 38.68, inwardSign: -1, yaw: eastBaseYaw },
  ];

  for (const spec of allStandDoors) {
    const isX = spec.axis === 'x';
    const hingeWorld = isX
      ? stadiumToWorld(spec.xStad + spec.hingeSide * (DOOR_W * 0.5), spec.yDoor, 0.02)
      : stadiumToWorld(spec.xDoor, spec.yStad + spec.hingeSide * (DOOR_W * 0.5), 0.02);
    const centerWorld = isX
      ? stadiumToWorld(spec.xStad, spec.yDoor, 1.02)
      : stadiumToWorld(spec.xDoor, spec.yStad, 1.02);

    const pivot = new THREE.Group();
    pivot.name = `InteractiveDoor_${spec.id}`;
    pivot.position.copy(hingeWorld);
    pivot.rotation.y = spec.yaw;

    const leafCenterX = -spec.hingeSide * (DOOR_W * 0.5);
    const latchX = -spec.hingeSide * (DOOR_W - 0.14);

    // Folha metálica principal da porta
    const leaf = new THREE.Mesh(new THREE.BoxGeometry(DOOR_W, DOOR_H, DOOR_THICK), matMetal);
    leaf.position.set(leafCenterX, DOOR_H * 0.5, 0);
    leaf.castShadow = true;
    leaf.receiveShadow = true;
    pivot.add(leaf);

    // Painel baixo rebaixado e faixa vermelha de identificação Xavante nos dois lados
    for (const faceSign of [-1, 1]) {
      const zFace = faceSign * (DOOR_THICK * 0.5 + 0.006);
      const lowPanel = new THREE.Mesh(new THREE.BoxGeometry(DOOR_W - 0.26, 0.78, 0.014), matInset);
      lowPanel.position.set(leafCenterX, 0.52, zFace);
      pivot.add(lowPanel);

      const stripe = new THREE.Mesh(new THREE.BoxGeometry(DOOR_W - 0.12, 0.16, 0.016), matRedTrim);
      stripe.position.set(leafCenterX, 1.04, zFace);
      pivot.add(stripe);

      // Visor superior com 2 barras metálicas
      const glass = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.34, 0.014), matGlass);
      glass.position.set(leafCenterX, 1.56, zFace);
      pivot.add(glass);

      for (const barY of [1.48, 1.64]) {
        const bar = new THREE.Mesh(new THREE.BoxGeometry(0.70, 0.026, 0.024), matHandle);
        bar.position.set(leafCenterX, barY, zFace + faceSign * 0.008);
        pivot.add(bar);
      }

      // Espelho + maçaneta metálica (frente e verso)
      const plate = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.20, 0.018), matHandle);
      plate.position.set(latchX, 1.00, zFace + faceSign * 0.008);
      pivot.add(plate);

      const lever = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.028, 0.03), matHandle);
      lever.position.set(latchX + spec.hingeSide * 0.05, 1.00, zFace + faceSign * 0.042);
      pivot.add(lever);
    }

    // 3 dobradiças metálicas na lateral do pivô
    for (const hy of [0.30, 1.02, 1.74]) {
      const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.12, 8), matHinge);
      hinge.position.set(0, hy, 0);
      pivot.add(hinge);
    }

    scene.add(pivot);
    interactiveDoors.push({
      ...spec,
      pivot,
      hingeWorld,
      centerWorld,
      baseYaw: spec.yaw,
      width: DOOR_W,
      height: DOOR_H,
      thick: DOOR_THICK,
      openAngle: spec.inwardSign * spec.hingeSide * THREE.MathUtils.degToRad(95),
      angle: 0,
      isOpen: false,
    });
  }

  // Construtor compartilhado para portas de tela com contorno amarelo ao redor do campo (NW_Gate e WEST_YELLOW_GATE)
  const matYellowFrame = new THREE.MeshStandardMaterial({ color: 0xf5cc0f, roughness: 0.42, metalness: 0.25 });
  registerLitMaterial(matYellowFrame);
  const matGateMesh = chainlinkMeshMaterial
    ? chainlinkMeshMaterial.clone()
    : new THREE.MeshStandardMaterial({ color: 0x3b424c, roughness: 0.45, metalness: 0.55, transparent: true, opacity: 0.45, side: THREE.DoubleSide });
  if (chainlinkMeshMaterial) {
    matGateMesh.transparent = true;
    matGateMesh.alphaTest = 0.25;
    matGateMesh.depthWrite = true;
    matGateMesh.side = THREE.DoubleSide;
    matGateMesh.forceSinglePass = true;
  }
  registerLitMaterial(matGateMesh);

  function buildYellowMeshGate({ id, label, x0, yStad, z0 = 0.02, w, h, openAngleDeg }) {
    const thick = 0.075;
    const frameThick = 0.075;
    const baseYaw = -Math.PI / 2 - PITCH_AZIMUTH_RAD;
    const hingeWorld = stadiumToWorld(x0, yStad, z0);
    const centerWorld = stadiumToWorld(x0 + w * 0.5, yStad, z0 + h * 0.5);

    const pivot = new THREE.Group();
    pivot.name = `InteractiveDoor_${id}`;
    pivot.position.copy(hingeWorld);
    pivot.rotation.y = baseYaw;

    const leafCx = w * 0.5;
    const frameL = new THREE.Mesh(new THREE.BoxGeometry(frameThick, h, thick), matYellowFrame);
    frameL.position.set(frameThick * 0.5, h * 0.5, 0);
    pivot.add(frameL);

    const frameR = new THREE.Mesh(new THREE.BoxGeometry(frameThick, h, thick), matYellowFrame);
    frameR.position.set(w - frameThick * 0.5, h * 0.5, 0);
    pivot.add(frameR);

    const frameTop = new THREE.Mesh(new THREE.BoxGeometry(w, frameThick, thick), matYellowFrame);
    frameTop.position.set(leafCx, h - frameThick * 0.5, 0);
    pivot.add(frameTop);

    const frameBot = new THREE.Mesh(new THREE.BoxGeometry(w, frameThick, thick), matYellowFrame);
    frameBot.position.set(leafCx, frameThick * 0.5, 0);
    pivot.add(frameBot);

    const midBar = new THREE.Mesh(new THREE.BoxGeometry(w - frameThick * 1.6, 0.05, 0.05), matYellowFrame);
    midBar.position.set(leafCx, h * 0.5, 0);
    pivot.add(midBar);

    const innerW = w - frameThick * 1.8;
    const innerH = h - frameThick * 1.8;
    const meshGeo = new THREE.PlaneGeometry(innerW, innerH);
    const uvAttr = meshGeo.attributes.uv;
    for (let ui = 0; ui < uvAttr.count; ui++) {
      uvAttr.setXY(ui, uvAttr.getX(ui) * innerW * 1.25, uvAttr.getY(ui) * innerH * 1.25);
    }
    uvAttr.needsUpdate = true;
    const meshPanel = new THREE.Mesh(meshGeo, matGateMesh);
    meshPanel.position.set(leafCx, h * 0.5, 0);
    meshPanel.castShadow = false;
    pivot.add(meshPanel);

    for (const faceSign of [-1, 1]) {
      const latch = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.04, 0.04), matHandle);
      latch.position.set(w - 0.12, h * 0.5, faceSign * (thick * 0.5 + 0.02));
      pivot.add(latch);
    }
    for (const hy of [0.35, h * 0.5, h - 0.35]) {
      const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.12, 8), matHinge);
      hinge.position.set(0, hy, 0);
      pivot.add(hinge);
    }

    scene.add(pivot);
    interactiveDoors.push({
      id,
      label,
      isGate: true,
      hingeSide: -1,
      pivot,
      hingeWorld,
      centerWorld,
      baseYaw,
      width: w,
      height: h,
      thick,
      openAngle: THREE.MathUtils.degToRad(openAngleDeg),
      angle: 0,
      isOpen: false,
    });
  }

  buildYellowMeshGate({
    id: 'NW_Gate',
    label: 'Portão Noroeste (Campo / Torcida)',
    x0: -22.98,
    yStad: -41.27,
    z0: 0.02,
    w: 1.56,
    h: 2.43,
    openAngleDeg: -95,
  });

  // Porta amarela entre o Pavilhão Social (+24.70) e as Cabines de Rádio (+23.60), acesso campo <-> arquibancadas
  buildYellowMeshGate({
    id: 'WEST_YELLOW_GATE',
    label: 'Portão Amarelo (Campo / Arquibancada)',
    x0: 23.63,
    yStad: -41.24,
    z0: 0.02,
    w: 1.04,
    h: 2.83,
    openAngleDeg: 95,
  });

  // Construtor compartilhado para portões gradeados simples de uma folha no Pavilhão Social
  function buildSingleBarredMetalGate(spec) {
    const { id, label, x0, yStad, z0, w, h, openAngleDeg, nBars = 9 } = spec;
    const thick = 0.08;
    const frameT = 0.08;
    const baseYaw = -Math.PI / 2 - PITCH_AZIMUTH_RAD;
    const hingeWorld = stadiumToWorld(x0, yStad, z0);
    const centerWorld = stadiumToWorld(x0 + w * 0.5, yStad, z0 + h * 0.5);

    const pivot = new THREE.Group();
    pivot.name = `InteractiveDoor_${id}`;
    pivot.position.copy(hingeWorld);
    pivot.rotation.y = baseYaw;

    const leafCx = w * 0.5;
    const fL = new THREE.Mesh(new THREE.BoxGeometry(frameT, h, thick), matMetal);
    fL.position.set(frameT * 0.5, h * 0.5, 0);
    pivot.add(fL);

    const fR = new THREE.Mesh(new THREE.BoxGeometry(frameT, h, thick), matMetal);
    fR.position.set(w - frameT * 0.5, h * 0.5, 0);
    pivot.add(fR);

    const fT = new THREE.Mesh(new THREE.BoxGeometry(w, frameT, thick), matMetal);
    fT.position.set(leafCx, h - frameT * 0.5, 0);
    pivot.add(fT);

    const fB = new THREE.Mesh(new THREE.BoxGeometry(w, frameT, thick), matMetal);
    fB.position.set(leafCx, frameT * 0.5, 0);
    pivot.add(fB);

    const midBar = new THREE.Mesh(new THREE.BoxGeometry(w - frameT, 0.065, 0.065), matMetal);
    midBar.position.set(leafCx, h * 0.48, 0);
    pivot.add(midBar);

    for (let gi = 0; gi < nBars; gi++) {
      const gx = 0.22 + (gi / Math.max(1, nBars - 1)) * (w - 0.44);
      const bar = new THREE.Mesh(new THREE.BoxGeometry(0.038, h - frameT * 1.6, 0.045), matMetal);
      bar.position.set(gx, h * 0.5, 0);
      pivot.add(bar);
    }

    for (const hy of [0.35, h * 0.5, h - 0.34]) {
      const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.13, 8), matHinge);
      hinge.position.set(0, hy, 0);
      pivot.add(hinge);
    }

    scene.add(pivot);
    interactiveDoors.push({
      id,
      label,
      isGate: true,
      hingeSide: -1,
      pivot,
      hingeWorld,
      centerWorld,
      baseYaw,
      width: w,
      height: h,
      thick,
      openAngle: THREE.MathUtils.degToRad(openAngleDeg),
      angle: 0,
      isOpen: false,
    });
  }

  // Portão metálico gradeado no patamar superior da rampa do Pavilhão Social (abre 95° para dentro do saguão)
  buildSingleBarredMetalGate({
    id: 'PAV_RAMP_GATE',
    label: 'Portão do Pavilhão Social (Rampa)',
    x0: 25.375,
    yStad: -59.85,
    z0: 4.05,
    w: 2.05,
    h: 2.32,
    openAngleDeg: 95,
  });

  // Portão metálico gradeado dando acesso do saguão interno para a arquibancada externa inferior (abre 95° para dentro do saguão)
  buildSingleBarredMetalGate({
    id: 'PAV_EXT_STAND_GATE',
    label: 'Portão Arquibancada Externa (Pavilhão)',
    x0: 25.375,
    yStad: -48.50,
    z0: 4.05,
    w: 2.05,
    h: 1.86,
    openAngleDeg: -95,
  });

  // Porta dupla de vidro temperado (Blindex) da Central de Sócios na galeria térrea do Pavilhão Social
  // (x_stad in [35.6625, 37.3625], y_stad = -55.38): abre as duas folhas 95° para dentro (+yStad) com o adesivo oficial!
  const socTotalW = 1.70;
  const socHalfW = socTotalW * 0.5 - 0.01; // 0.84m por folha (fresta central de 2cm)
  const socDoorH = 2.25;
  const socDoorThick = 0.022;
  const socDoorCx = 36.5125;
  const socDoorY = -55.38;
  const socBaseYaw = -Math.PI / 2 - PITCH_AZIMUTH_RAD;
  const socStepZ = 0.29;
  const socCenterWorld = stadiumToWorld(socDoorCx, socDoorY, socStepZ + socDoorH * 0.5);

  const matSocFrame = new THREE.MeshStandardMaterial({ color: 0x262b33, roughness: 0.42, metalness: 0.65 });
  const matSocFitting = new THREE.MeshStandardMaterial({ color: 0x1e232a, roughness: 0.34, metalness: 0.72 });
  const matSocGlass = new THREE.MeshStandardMaterial({
    color: 0xd6ebf6,
    roughness: 0.08,
    metalness: 0.18,
    transparent: true,
    opacity: 0.28,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const matStainless = new THREE.MeshStandardMaterial({ color: 0xdce2ea, roughness: 0.22, metalness: 0.90 });
  registerLitMaterial(matSocFrame);
  registerLitMaterial(matSocFitting);
  registerLitMaterial(matSocGlass);
  registerLitMaterial(matStainless);

  // Adesivo oficial em padrão Blindex (fundo vermelho->gramado verde-dourado, escudo GEB à esquerda, 2 linhas de texto à direita)
  const shieldState = { img: null, callbacks: [] };
  const shieldLoader = new Image();
  shieldLoader.onload = () => {
    shieldState.img = shieldLoader;
    for (const cb of shieldState.callbacks) cb(shieldLoader);
  };
  shieldLoader.src = '/geb_crest_shield.png?v=1';

  const createGebGlassDoorDecalMaterial = (line1, line2) => {
    const decalCanvas = document.createElement('canvas');
    decalCanvas.width = 760;
    decalCanvas.height = 470;
    const decalTex = new THREE.CanvasTexture(decalCanvas);
    decalTex.colorSpace = THREE.SRGBColorSpace;
    decalTex.anisotropy = 8;

    const redraw = (shieldImg) => {
      const ctx = decalCanvas.getContext('2d');
      const cw = decalCanvas.width;
      const ch = decalCanvas.height;
      ctx.clearRect(0, 0, cw, ch);

      const bgGrad = ctx.createLinearGradient(0, 0, cw, ch * 0.4);
      bgGrad.addColorStop(0.0, '#9e1513');
      bgGrad.addColorStop(0.36, '#b81d18');
      bgGrad.addColorStop(0.54, '#8d7524');
      bgGrad.addColorStop(0.76, '#939d36');
      bgGrad.addColorStop(1.0, '#858f2b');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, cw, ch);

      const topGlow = ctx.createRadialGradient(cw * 0.78, ch * 0.22, 10, cw * 0.78, ch * 0.22, cw * 0.42);
      topGlow.addColorStop(0.0, 'rgba(210, 214, 110, 0.42)');
      topGlow.addColorStop(1.0, 'rgba(130, 140, 40, 0.0)');
      ctx.fillStyle = topGlow;
      ctx.fillRect(0, 0, cw, ch);

      for (let gi = 0; gi < 210; gi++) {
        const gx = cw * (0.36 + ((gi * 37) % 640) / 1000);
        const gh = 48 + ((gi * 53) % 105);
        const lean = (((gi * 29) % 24) - 12);
        ctx.strokeStyle = gi % 3 === 0 ? 'rgba(182, 192, 74, 0.55)' : (gi % 2 === 0 ? 'rgba(62, 72, 18, 0.65)' : 'rgba(92, 104, 28, 0.55)');
        ctx.lineWidth = 1.6 + (gi % 3) * 0.7;
        ctx.beginPath();
        ctx.moveTo(gx, ch);
        ctx.quadraticCurveTo(gx + lean * 0.5, ch - gh * 0.55, gx + lean, ch - gh);
        ctx.stroke();
      }

      if (shieldImg && shieldImg.complete && shieldImg.naturalWidth > 0) {
        ctx.save();
        const targetH = 540;
        const targetW = targetH * (shieldImg.naturalWidth / shieldImg.naturalHeight);
        ctx.translate(cw * 0.23, ch * 0.56);
        ctx.rotate(-0.22);
        ctx.drawImage(shieldImg, -targetW * 0.5, -targetH * 0.5, targetW, targetH);
        ctx.restore();
      }

      ctx.save();
      ctx.fillStyle = '#eee8ba';
      ctx.shadowColor = 'rgba(20, 18, 6, 0.48)';
      ctx.shadowBlur = 8;
      ctx.shadowOffsetX = 2;
      ctx.shadowOffsetY = 2;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.font = '900 88px "Arial Narrow", "Segoe UI", Arial, sans-serif';
      ctx.fillText(line1, cw - 30, ch * 0.30);
      ctx.font = '900 90px "Arial Narrow", "Segoe UI", Arial, sans-serif';
      ctx.fillText(line2, cw - 28, ch * 0.52);
      ctx.restore();

      decalTex.needsUpdate = true;
    };
    redraw(shieldState.img);
    shieldState.callbacks.push(redraw);

    const matDecal = new THREE.MeshStandardMaterial({
      map: decalTex,
      roughness: 0.32,
      metalness: 0.04,
    });
    registerLitMaterial(matDecal);
    return matDecal;
  };

  const buildBlindexDoubleDoor = ({ id, label, baseYaw, centerWorld, halfW, doorH, doorThick, matGlass, matDecal, leafSpecs, interactRadius = 3.4 }) => {
    const leaves = [];
    for (const sideInfo of leafSpecs) {
      const pivot = new THREE.Group();
      pivot.name = `InteractiveDoor_${id}_${sideInfo.tag}`;
      pivot.position.copy(sideInfo.hingeWorld);
      pivot.rotation.y = baseYaw;

      const leafCx = -sideInfo.hingeSide * (halfW * 0.5);
      const innerEdgeX = -sideInfo.hingeSide * (halfW - 0.10);

      const glassPane = new THREE.Mesh(new THREE.BoxGeometry(halfW, doorH, 0.016), matGlass);
      glassPane.position.set(leafCx, doorH * 0.5, 0);
      pivot.add(glassPane);

      const patchX = -sideInfo.hingeSide * 0.085;
      for (const py of [0.032, doorH - 0.032]) {
        const patch = new THREE.Mesh(new THREE.BoxGeometry(0.17, 0.064, 0.032), matSocFitting);
        patch.position.set(patchX, py, 0);
        pivot.add(patch);
      }
      const lockPatch = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.14, 0.034), matSocFitting);
      lockPatch.position.set(-sideInfo.hingeSide * (halfW - 0.04), 0.90, 0);
      pivot.add(lockPatch);

      for (const faceSign of [-1, 1]) {
        const pullBar = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.72, 10), matStainless);
        pullBar.position.set(innerEdgeX, 0.96, faceSign * 0.056);
        pivot.add(pullBar);
        for (const sy of [0.68, 1.24]) {
          const standoff = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.052, 8), matStainless);
          standoff.rotation.x = Math.PI / 2;
          standoff.position.set(innerEdgeX, sy, faceSign * 0.032);
          pivot.add(standoff);
        }
      }

      if (sideInfo.hasDecal && matDecal) {
        const decalGeo = new THREE.PlaneGeometry(0.70, 0.43);
        const decalFront = new THREE.Mesh(decalGeo, matDecal);
        decalFront.position.set(leafCx, 1.54, 0.011);
        pivot.add(decalFront);

        const decalBack = new THREE.Mesh(decalGeo, matDecal);
        decalBack.position.set(leafCx, 1.54, -0.011);
        decalBack.rotation.y = Math.PI;
        pivot.add(decalBack);
      }

      scene.add(pivot);
      leaves.push({
        pivot,
        hingeWorld: sideInfo.hingeWorld,
        baseYaw,
        hingeSide: sideInfo.hingeSide,
        width: halfW,
        height: doorH,
        thick: doorThick,
        openAngle: sideInfo.openAngle,
        angle: 0,
      });
    }

    interactiveDoors.push({
      id,
      label,
      isGate: false,
      centerWorld,
      interactRadius,
      leaves,
      angle: 0,
      isOpen: false,
    });
  };

  buildBlindexDoubleDoor({
    id: 'PAV_CENTRAL_SOCIOS',
    label: 'Central de Sócios (Pavilhão)',
    baseYaw: socBaseYaw,
    centerWorld: socCenterWorld,
    halfW: socHalfW,
    doorH: socDoorH,
    doorThick: socDoorThick,
    matGlass: matSocGlass,
    matDecal: createGebGlassDoorDecalMaterial('CENTRAL', 'DE SÓCIOS'),
    leafSpecs: [
      { tag: 'L', hingeSide: -1, hingeWorld: stadiumToWorld(socDoorCx - socTotalW * 0.5, socDoorY, socStepZ), openAngle: THREE.MathUtils.degToRad(95), hasDecal: true },
      { tag: 'R', hingeSide: 1, hingeWorld: stadiumToWorld(socDoorCx + socTotalW * 0.5, socDoorY, socStepZ), openAngle: -THREE.MathUtils.degToRad(95), hasDecal: false },
    ],
  });

  // Porta dupla de vidro fumê do Salão de Honra no 2º pavimento do Pavilhão Social (x = 40.04, y = -59.15 .. -57.15, z = 4.05)
  const matHonraGlass = new THREE.MeshStandardMaterial({
    color: 0x20262e,
    roughness: 0.08,
    metalness: 0.18,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  registerLitMaterial(matHonraGlass);
  const honraDoorW = 2.00;
  const honraHalfW = honraDoorW * 0.5 - 0.01; // 0.99m por folha (fresta central de 2cm)
  const honraDoorH = 2.25;
  buildBlindexDoubleDoor({
    id: 'PAV_SALAO_HONRA',
    label: 'Salão de Honra (Pavilhão)',
    baseYaw: -PITCH_AZIMUTH_RAD,
    centerWorld: stadiumToWorld(40.04, -58.15, 4.05 + honraDoorH * 0.5),
    halfW: honraHalfW,
    doorH: honraDoorH,
    doorThick: socDoorThick,
    matGlass: matHonraGlass,
    matDecal: createGebGlassDoorDecalMaterial('SALÃO', 'DE HONRA'),
    leafSpecs: [
      { tag: 'L', hingeSide: 1, hingeWorld: stadiumToWorld(40.04, -57.15, 4.05), openAngle: THREE.MathUtils.degToRad(95), hasDecal: true },
      { tag: 'R', hingeSide: -1, hingeWorld: stadiumToWorld(40.04, -59.15, 4.05), openAngle: -THREE.MathUtils.degToRad(95), hasDecal: false },
    ],
  });

  // Portas internas de passagem do térreo do Pavilhão Social:
  // 1) Central de Sócios <-> Sala das Bilheterias (x = 44.95, encostada à parede esquerda em y = -54.62..-53.54)
  // 2) Almoxarifado <-> Pátio Interno do Estádio (x = 51.46, y = -51.99..-50.81)
  // 3) Central de Sócios <-> Corredor Interno entre Pavilhão Social e Cabines de Rádio (x = 24.94, y = -49.19..-48.01)
  function addPavInteriorGlassDoor({ id, label, xStad, y0Stad, doorW, doorH = 2.14, openDeg = -95 }) {
    const doorThick = 0.05;
    const baseYaw = -PITCH_AZIMUTH_RAD;
    const hingeWorld = stadiumToWorld(xStad, y0Stad, 0.14);
    const centerWorld = stadiumToWorld(xStad, y0Stad + doorW * 0.5, 0.14 + doorH * 0.5);

    const pivot = new THREE.Group();
    pivot.name = `InteractiveDoor_${id}`;
    pivot.position.copy(hingeWorld);
    pivot.rotation.y = baseYaw;

    const leafCx = doorW * 0.5;
    const fL = new THREE.Mesh(new THREE.BoxGeometry(0.05, doorH, doorThick), matSocFrame);
    fL.position.set(0.025, doorH * 0.5, 0);
    pivot.add(fL);
    const fR = new THREE.Mesh(new THREE.BoxGeometry(0.05, doorH, doorThick), matSocFrame);
    fR.position.set(doorW - 0.025, doorH * 0.5, 0);
    pivot.add(fR);
    const fT = new THREE.Mesh(new THREE.BoxGeometry(doorW, 0.055, doorThick), matSocFrame);
    fT.position.set(leafCx, doorH - 0.0275, 0);
    pivot.add(fT);
    const fB = new THREE.Mesh(new THREE.BoxGeometry(doorW, 0.09, doorThick), matSocFrame);
    fB.position.set(leafCx, 0.045, 0);
    pivot.add(fB);

    const glass = new THREE.Mesh(new THREE.BoxGeometry(doorW - 0.10, doorH - 0.14, 0.018), matSocGlass);
    glass.position.set(leafCx, doorH * 0.5 + 0.02, 0);
    pivot.add(glass);

    for (const faceSign of [-1, 1]) {
      const lever = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.028, 0.03), matHandle);
      lever.position.set(doorW - 0.12, 1.02, faceSign * (doorThick * 0.5 + 0.025));
      pivot.add(lever);
    }
    for (const hy of [0.32, 1.08, 1.84]) {
      const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.020, 0.020, 0.11, 8), matHinge);
      hinge.position.set(0, hy, 0);
      pivot.add(hinge);
    }

    scene.add(pivot);
    interactiveDoors.push({
      id,
      label,
      isGate: false,
      hingeSide: -1,
      pivot,
      hingeWorld,
      centerWorld,
      baseYaw,
      width: doorW,
      height: doorH,
      thick: doorThick,
      openAngle: THREE.MathUtils.degToRad(openDeg),
      angle: 0,
      isOpen: false,
    });
  }

  addPavInteriorGlassDoor({
    id: 'PAV_BILHETERIA_DOOR',
    label: 'Central de Sócios / Bilheterias',
    xStad: 44.95,
    y0Stad: -54.62,
    doorW: 1.08,
    openDeg: -95,
  });
  addPavInteriorGlassDoor({
    id: 'PAV_SOUTH_PATIO_DOOR',
    label: 'Almoxarifado / Parte Interna do Estádio',
    xStad: 51.46,
    y0Stad: -51.99,
    doorW: 1.18,
    openDeg: -95,
  });
  addPavInteriorGlassDoor({
    id: 'PAV_NORTH_CORRIDOR_DOOR',
    label: 'Central de Sócios / Corredor Interno',
    xStad: 24.94,
    y0Stad: -49.19,
    doorW: 1.18,
    openDeg: -95,
  });
  addPavInteriorGlassDoor({
    id: 'WN_UNDER_CABINS_DOOR',
    label: 'Corredor Interno / Embaixo das Cabines de Imprensa',
    xStad: 23.44,
    y0Stad: -53.99,
    doorW: 1.18,
    openDeg: 95,
  });

  // Porta branca da escada de acesso ao 2º andar do Pavilhão Social (x = 27.80, y = -59.14 .. -58.18, z = 4.05)
  {
    const stairDoorW = 0.96;
    const stairDoorH = 2.16;
    const stairDoorThick = 0.05;
    const stairDoorYaw = -PITCH_AZIMUTH_RAD;
    const stairDoorHinge = stadiumToWorld(27.80, -59.14, 4.05);
    const stairDoorCenter = stadiumToWorld(27.80, -59.14 + stairDoorW * 0.5, 4.05 + stairDoorH * 0.5);

    const matWhiteDoorLeaf = new THREE.MeshStandardMaterial({ color: 0xf4f5f7, roughness: 0.44, metalness: 0.08 });
    const matWhiteDoorMold = new THREE.MeshStandardMaterial({ color: 0xdce0e6, roughness: 0.52, metalness: 0.08 });
    registerLitMaterial(matWhiteDoorLeaf);
    registerLitMaterial(matWhiteDoorMold);

    const stPivot = new THREE.Group();
    stPivot.name = 'InteractiveDoor_PAV_UPPER_STAIR_DOOR';
    stPivot.position.copy(stairDoorHinge);
    stPivot.rotation.y = stairDoorYaw;

    const leafCx = stairDoorW * 0.5;
    const leafMesh = new THREE.Mesh(new THREE.BoxGeometry(stairDoorW, stairDoorH, stairDoorThick), matWhiteDoorLeaf);
    leafMesh.position.set(leafCx, stairDoorH * 0.5, 0);
    leafMesh.castShadow = true;
    leafMesh.receiveShadow = true;
    stPivot.add(leafMesh);

    for (const faceSign of [-1, 1]) {
      const zFace = faceSign * (stairDoorThick * 0.5 + 0.004);
      const topInset = new THREE.Mesh(new THREE.BoxGeometry(stairDoorW - 0.22, 0.84, 0.010), matWhiteDoorMold);
      topInset.position.set(leafCx, 1.56, zFace);
      stPivot.add(topInset);

      const botInset = new THREE.Mesh(new THREE.BoxGeometry(stairDoorW - 0.22, 0.72, 0.010), matWhiteDoorMold);
      botInset.position.set(leafCx, 0.54, zFace);
      stPivot.add(botInset);

      const lever = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.028, 0.03), matHandle);
      lever.position.set(stairDoorW - 0.12, 1.02, faceSign * (stairDoorThick * 0.5 + 0.025));
      stPivot.add(lever);
    }
    for (const hy of [0.32, 1.08, 1.84]) {
      const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.020, 0.020, 0.11, 8), matHinge);
      hinge.position.set(0, hy, 0);
      stPivot.add(hinge);
    }

    scene.add(stPivot);
    interactiveDoors.push({
      id: 'PAV_UPPER_STAIR_DOOR',
      label: 'Porta da Escada — 2º Andar (Pavilhão)',
      isGate: false,
      hingeSide: -1,
      pivot: stPivot,
      hingeWorld: stairDoorHinge,
      centerWorld: stairDoorCenter,
      baseYaw: stairDoorYaw,
      width: stairDoorW,
      height: stairDoorH,
      thick: stairDoorThick,
      openAngle: THREE.MathUtils.degToRad(95),
      angle: 0,
      isOpen: false,
    });
  }

  // 2 Portas de rua do setor das Cabines de Rádio (Rua Dr. João Pessoa -> parte interna abaixo das arquibancadas):
  // - Porta Vermelha (Vão 8: x_stad = 7.16 ± 0.56, y_stad = -55.35)
  // - Porta Preta (Vão 16: x_stad = -9.845 ± 0.56, y_stad = -55.35)
  const matWestRedLeaf = new THREE.MeshStandardMaterial({ color: 0xb92222, roughness: 0.60, metalness: 0.14 });
  const matWestRedInset = new THREE.MeshStandardMaterial({ color: 0x8d1818, roughness: 0.66, metalness: 0.12 });
  const matWestBlackLeaf = new THREE.MeshStandardMaterial({ color: 0x1a1c21, roughness: 0.56, metalness: 0.34 });
  const matWestBlackInset = new THREE.MeshStandardMaterial({ color: 0x101216, roughness: 0.64, metalness: 0.28 });
  for (const wm of [matWestRedLeaf, matWestRedInset, matWestBlackLeaf, matWestBlackInset]) {
    registerLitMaterial(wm);
  }

  for (const wSpec of [
    {
      id: 'WEST_RADIOS_RED_DOOR',
      label: 'Porta Vermelha — Setor Cabines / Arquibancada Rádio',
      xCx: 7.16,
      doorW: 1.12,
      doorH: 1.972,
      baseZ: 0.148,
      openDeg: 95,
      matLeaf: matWestRedLeaf,
      matPanel: matWestRedInset,
    },
    {
      id: 'WEST_RADIOS_BLACK_DOOR',
      label: 'Porta Preta — Setor Cabines / Arquibancada Rádio',
      xCx: -9.845,
      doorW: 1.12,
      doorH: 1.972,
      baseZ: 0.148,
      openDeg: 88,
      matLeaf: matWestBlackLeaf,
      matPanel: matWestBlackInset,
    },
  ]) {
    const dThick = 0.055;
    const dBaseYaw = -Math.PI / 2 - PITCH_AZIMUTH_RAD;
    const hingeWorld = stadiumToWorld(wSpec.xCx - wSpec.doorW * 0.5, -55.35, wSpec.baseZ);
    const centerWorld = stadiumToWorld(wSpec.xCx, -55.35, wSpec.baseZ + wSpec.doorH * 0.5);

    const wPivot = new THREE.Group();
    wPivot.name = `InteractiveDoor_${wSpec.id}`;
    wPivot.position.copy(hingeWorld);
    wPivot.rotation.y = dBaseYaw;

    const leafCx = wSpec.doorW * 0.5;
    const leaf = new THREE.Mesh(new THREE.BoxGeometry(wSpec.doorW, wSpec.doorH, dThick), wSpec.matLeaf);
    leaf.position.set(leafCx, wSpec.doorH * 0.5, 0);
    leaf.castShadow = true;
    leaf.receiveShadow = true;
    wPivot.add(leaf);

    for (const faceSign of [-1, 1]) {
      const zFace = faceSign * (dThick * 0.5 + 0.005);
      const lowPanel = new THREE.Mesh(new THREE.BoxGeometry(wSpec.doorW - 0.22, 0.72, 0.012), wSpec.matPanel);
      lowPanel.position.set(leafCx, 0.50, zFace);
      wPivot.add(lowPanel);

      const topPanel = new THREE.Mesh(new THREE.BoxGeometry(wSpec.doorW - 0.22, 0.74, 0.012), wSpec.matPanel);
      topPanel.position.set(leafCx, 1.42, zFace);
      wPivot.add(topPanel);
    }

    for (const hy of [0.28, 0.98, 1.70]) {
      const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.020, 0.020, 0.11, 8), matHinge);
      hinge.position.set(0, hy, 0);
      wPivot.add(hinge);
    }

    scene.add(wPivot);
    interactiveDoors.push({
      id: wSpec.id,
      label: wSpec.label,
      isGate: false,
      hingeSide: -1,
      pivot: wPivot,
      hingeWorld,
      centerWorld,
      baseYaw: dBaseYaw,
      width: wSpec.doorW,
      height: wSpec.doorH,
      thick: dThick,
      openAngle: THREE.MathUtils.degToRad(wSpec.openDeg),
      angle: 0,
      isOpen: false,
    });
  }

  // 3 Portões pretos metálicos na Rua Dr. João Pessoa (entre muro de concreto/Studio Xavante e muro rosa das Cabines):
  // - Os dois maiores da esquerda abrem em 2 folhas PARA FORA (-95° / +95° sobre a calçada)
  // - O menor à direita abre em 1 folha para dentro como porta normal (+95°)
  const matBlackMetalGate = new THREE.MeshStandardMaterial({ color: 0x16181d, roughness: 0.44, metalness: 0.62 });
  const matBlackMetalRib = new THREE.MeshStandardMaterial({ color: 0x0d0f12, roughness: 0.36, metalness: 0.74 });
  registerLitMaterial(matBlackMetalGate);
  registerLitMaterial(matBlackMetalRib);

  const nwYardY = -55.30;
  const nwYardBaseZ = 0.17;
  const nwYardYaw = -Math.PI / 2 - PITCH_AZIMUTH_RAD;

  for (const gSpec of [
    { id: 'NW_YARD_GATE_N', label: 'Portão Preto Norte (Acesso Pátio / Curva NW)', xCx: -68.79, totalW: 5.94, gateH: 2.88 },
    { id: 'NW_YARD_GATE_S', label: 'Portão Preto Central (Acesso Pátio / Torre NW)', xCx: -61.91, totalW: 5.94, gateH: 2.88 },
  ]) {
    const halfW = gSpec.totalW * 0.5 - 0.02;
    const gThick = 0.08;
    const leaves = [];

    for (const sideInfo of [
      { hingeSide: -1, xHinge: gSpec.xCx - gSpec.totalW * 0.5, openAngle: -THREE.MathUtils.degToRad(95) },
      { hingeSide: 1, xHinge: gSpec.xCx + gSpec.totalW * 0.5, openAngle: THREE.MathUtils.degToRad(95) },
    ]) {
      const hingeWorld = stadiumToWorld(sideInfo.xHinge, nwYardY, nwYardBaseZ);
      const pivot = new THREE.Group();
      pivot.name = `InteractiveDoor_${gSpec.id}_${sideInfo.hingeSide < 0 ? 'L' : 'R'}`;
      pivot.position.copy(hingeWorld);
      pivot.rotation.y = nwYardYaw;

      const leafCx = -sideInfo.hingeSide * (halfW * 0.5);
      const leafMesh = new THREE.Mesh(new THREE.BoxGeometry(halfW, gSpec.gateH, gThick), matBlackMetalGate);
      leafMesh.position.set(leafCx, gSpec.gateH * 0.5, 0);
      leafMesh.castShadow = true;
      leafMesh.receiveShadow = true;
      pivot.add(leafMesh);

      const nSlats = 8;
      for (let si = 0; si <= nSlats; si++) {
        const sx = leafCx - halfW * 0.5 + (si / nSlats) * halfW;
        const slatW = (si === 0 || si === nSlats) ? 0.055 : 0.032;
        const slat = new THREE.Mesh(new THREE.BoxGeometry(slatW, gSpec.gateH, gThick + 0.016), matBlackMetalRib);
        slat.position.set(sx, gSpec.gateH * 0.5, 0);
        pivot.add(slat);
      }
      for (const railY of [0.05, gSpec.gateH * 0.5, gSpec.gateH - 0.05]) {
        const rail = new THREE.Mesh(new THREE.BoxGeometry(halfW, 0.06, gThick + 0.018), matBlackMetalRib);
        rail.position.set(leafCx, railY, 0);
        pivot.add(rail);
      }

      for (const hy of [0.32, gSpec.gateH * 0.5, gSpec.gateH - 0.32]) {
        const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.13, 8), matHinge);
        hinge.position.set(0, hy, 0);
        pivot.add(hinge);
      }

      scene.add(pivot);
      leaves.push({
        pivot,
        hingeWorld,
        baseYaw: nwYardYaw,
        hingeSide: sideInfo.hingeSide,
        width: halfW,
        height: gSpec.gateH,
        thick: gThick,
        openAngle: sideInfo.openAngle,
        angle: 0,
      });
    }

    interactiveDoors.push({
      id: gSpec.id,
      label: gSpec.label,
      isGate: true,
      centerWorld: stadiumToWorld(gSpec.xCx, nwYardY, nwYardBaseZ + gSpec.gateH * 0.5),
      interactRadius: gSpec.totalW * 0.5 + 1.8,
      leaves,
      angle: 0,
      isOpen: false,
    });
  }

  // Portão/porta metálica preta menor (LB9: x_stad = -28.30): folha única abrindo para dentro como porta normal
  {
    const svcW = 1.72;
    const svcH = 2.25;
    const svcThick = 0.065;
    const svcHingeWorld = stadiumToWorld(-28.30 - svcW * 0.5, nwYardY, nwYardBaseZ);
    const svcCenterWorld = stadiumToWorld(-28.30, nwYardY, nwYardBaseZ + svcH * 0.5);

    const svcPivot = new THREE.Group();
    svcPivot.name = 'InteractiveDoor_NW_LOWWALL_SVC_DOOR';
    svcPivot.position.copy(svcHingeWorld);
    svcPivot.rotation.y = nwYardYaw;

    const svcLeafCx = svcW * 0.5;
    const svcLeaf = new THREE.Mesh(new THREE.BoxGeometry(svcW, svcH, svcThick), matBlackMetalGate);
    svcLeaf.position.set(svcLeafCx, svcH * 0.5, 0);
    svcLeaf.castShadow = true;
    svcLeaf.receiveShadow = true;
    svcPivot.add(svcLeaf);

    for (let si = 0; si <= 5; si++) {
      const sx = (si / 5) * svcW;
      const slatW = (si === 0 || si === 5) ? 0.05 : 0.028;
      const slat = new THREE.Mesh(new THREE.BoxGeometry(slatW, svcH, svcThick + 0.014), matBlackMetalRib);
      slat.position.set(sx, svcH * 0.5, 0);
      svcPivot.add(slat);
    }
    for (const railY of [0.045, svcH * 0.5, svcH - 0.045]) {
      const rail = new THREE.Mesh(new THREE.BoxGeometry(svcW, 0.05, svcThick + 0.016), matBlackMetalRib);
      rail.position.set(svcLeafCx, railY, 0);
      svcPivot.add(rail);
    }

    for (const hy of [0.30, 1.12, 1.94]) {
      const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.12, 8), matHinge);
      hinge.position.set(0, hy, 0);
      svcPivot.add(hinge);
    }

    scene.add(svcPivot);
    interactiveDoors.push({
      id: 'NW_LOWWALL_SVC_DOOR',
      label: 'Portão Metálico Preto (Pátio Noroeste)',
      isGate: true,
      hingeSide: -1,
      pivot: svcPivot,
      hingeWorld: svcHingeWorld,
      centerWorld: svcCenterWorld,
      baseYaw: nwYardYaw,
      width: svcW,
      height: svcH,
      thick: svcThick,
      openAngle: THREE.MathUtils.degToRad(95),
      angle: 0,
      isOpen: false,
    });
  }

  // Portão vazado ampliado de grades pretas em folha dupla (-52.36 .. -47.96): abre para fora (-90° / +90°) sem maçaneta
  {
    const barGateCx = -50.16;
    const barGateTotalW = 4.08;
    const barGateHalfW = barGateTotalW * 0.5 - 0.02;
    const barGateH = 2.78;
    const barGateThick = 0.06;
    const barGateY = -55.34;
    const barLeaves = [];

    for (const sideInfo of [
      { hingeSide: -1, xHinge: barGateCx - barGateTotalW * 0.5, openAngle: -THREE.MathUtils.degToRad(90) },
      { hingeSide: 1, xHinge: barGateCx + barGateTotalW * 0.5, openAngle: THREE.MathUtils.degToRad(90) },
    ]) {
      const hingeWorld = stadiumToWorld(sideInfo.xHinge, barGateY, nwYardBaseZ);
      const bPivot = new THREE.Group();
      bPivot.name = `InteractiveDoor_WEST_BAR_GATE_${sideInfo.hingeSide < 0 ? 'L' : 'R'}`;
      bPivot.position.copy(hingeWorld);
      bPivot.rotation.y = nwYardYaw;

      const leafCx = -sideInfo.hingeSide * (barGateHalfW * 0.5);
      // Moldura horizontal (superior, central, inferior)
      for (const [ry, rh] of [[0.03, 0.06], [barGateH * 0.48, 0.05], [barGateH - 0.03, 0.06]]) {
        const rail = new THREE.Mesh(new THREE.BoxGeometry(barGateHalfW, rh, barGateThick), matBlackMetalRib);
        rail.position.set(leafCx, ry, 0);
        rail.castShadow = true;
        bPivot.add(rail);
      }
      // Montantes verticais das pontas + barras verticais vazadas por folha
      const nBars = 10;
      for (let bi = 0; bi <= nBars; bi++) {
        const bx = leafCx - barGateHalfW * 0.5 + (bi / nBars) * barGateHalfW;
        const bw = (bi === 0 || bi === nBars) ? 0.055 : 0.034;
        const bar = new THREE.Mesh(new THREE.BoxGeometry(bw, barGateH, barGateThick), matBlackMetalRib);
        bar.position.set(bx, barGateH * 0.5, 0);
        bar.castShadow = true;
        bPivot.add(bar);
      }
      for (const hy of [0.30, barGateH * 0.5, barGateH - 0.30]) {
        const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.12, 8), matHinge);
        hinge.position.set(0, hy, 0);
        bPivot.add(hinge);
      }

      scene.add(bPivot);
      barLeaves.push({
        pivot: bPivot,
        hingeWorld,
        baseYaw: nwYardYaw,
        hingeSide: sideInfo.hingeSide,
        width: barGateHalfW,
        height: barGateH,
        thick: barGateThick,
        openAngle: sideInfo.openAngle,
        angle: 0,
      });
    }

    interactiveDoors.push({
      id: 'WEST_BAR_GATE',
      label: 'Portão Vazado (Pátio Noroeste)',
      isGate: true,
      centerWorld: stadiumToWorld(barGateCx, barGateY, nwYardBaseZ + barGateH * 0.5),
      interactRadius: 4.0,
      leaves: barLeaves,
      angle: 0,
      isOpen: false,
    });
  }

  // 3 Portões brancos da entrada "ESTÁDIO BENTO FREITAS" divididos ao meio abrindo para fora
  // (a seção central em x=66.95..71.25 é parede vermelha com distintivo do clube, sem portão!)
  const matWhiteGate = new THREE.MeshStandardMaterial({ color: 0xe8ecf2, roughness: 0.56, metalness: 0.18 });
  const matWhiteRib = new THREE.MeshStandardMaterial({ color: 0xbcc5d1, roughness: 0.54, metalness: 0.24 });
  registerLitMaterial(matWhiteGate);
  registerLitMaterial(matWhiteRib);

  const mainGatesSpec = [
    { id: 'MAIN_GATE_1', label: 'Portão Principal 1 (Pavilhão Social / Sul)', xStad: 55.85, totalW: 6.72 },
    { id: 'MAIN_GATE_2', label: 'Portão Principal 2 (Sul / Pavilhão Social)', xStad: 63.50, totalW: 6.72 },
    { id: 'MAIN_GATE_4', label: 'Portão Principal 3 (Arquibancada Sul)', xStad: 74.80, totalW: 6.92 },
  ];
  const mainGateY = -55.64;
  const mainGateH = 2.90;
  const mainGateThick = 0.085;
  const mainBaseYaw = -Math.PI / 2 - PITCH_AZIMUTH_RAD;

  for (const spec of mainGatesSpec) {
    const halfW = spec.totalW * 0.5 - 0.02;
    const matLeaf = matWhiteGate;
    const matRib = matWhiteRib;
    const leaves = [];

    for (const sideInfo of [
      { hingeSide: -1, xHinge: spec.xStad - spec.totalW * 0.5, openAngle: -THREE.MathUtils.degToRad(95) },
      { hingeSide: 1, xHinge: spec.xStad + spec.totalW * 0.5, openAngle: THREE.MathUtils.degToRad(95) },
    ]) {
      const hingeWorld = stadiumToWorld(sideInfo.xHinge, mainGateY, 0.0);
      const pivot = new THREE.Group();
      pivot.name = `InteractiveDoor_${spec.id}_${sideInfo.hingeSide < 0 ? 'L' : 'R'}`;
      pivot.position.copy(hingeWorld);
      pivot.rotation.y = mainBaseYaw;

      const leafCx = -sideInfo.hingeSide * (halfW * 0.5);
      const leafMesh = new THREE.Mesh(new THREE.BoxGeometry(halfW, mainGateH, mainGateThick), matLeaf);
      leafMesh.position.set(leafCx, mainGateH * 0.5, 0);
      leafMesh.castShadow = true;
      leafMesh.receiveShadow = true;
      pivot.add(leafMesh);

      // Painéis metálicos verticais + travessa horizontal (fiel aos portões da foto real)
      const nSlats = 8;
      for (let si = 1; si < nSlats; si++) {
        const sx = leafCx - halfW * 0.5 + (si / nSlats) * halfW;
        const slat = new THREE.Mesh(new THREE.BoxGeometry(0.032, mainGateH - 0.14, mainGateThick + 0.014), matRib);
        slat.position.set(sx, mainGateH * 0.5, 0);
        pivot.add(slat);
      }
      const midBrace = new THREE.Mesh(new THREE.BoxGeometry(halfW - 0.08, 0.055, mainGateThick + 0.018), matRib);
      midBrace.position.set(leafCx, mainGateH * 0.5, 0);
      pivot.add(midBrace);

      for (const hy of [0.35, 1.48, 2.62]) {
        const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.14, 8), matHinge);
        hinge.position.set(0, hy, 0);
        pivot.add(hinge);
      }

      scene.add(pivot);
      leaves.push({
        pivot,
        hingeWorld,
        baseYaw: mainBaseYaw,
        hingeSide: sideInfo.hingeSide,
        width: halfW,
        height: mainGateH,
        thick: mainGateThick,
        openAngle: sideInfo.openAngle,
        angle: 0,
      });
    }

    interactiveDoors.push({
      id: spec.id,
      label: spec.label,
      isGate: true,
      centerWorld: stadiumToWorld(spec.xStad, mainGateY, 1.45),
      interactRadius: spec.totalW * 0.5 + 1.8,
      leaves,
      angle: 0,
      isOpen: false,
    });
  }

  // Portões do muro Leste (Av. Pres. Juscelino Kubitschek / Xavier Ferreira): Portão 10 (Ambulância) e Portão 11, ambos em folha dupla
  {
    const ewP0 = { x: 71.1, y: 88.0 };
    const ewP1 = { x: 80.2, y: -76.0 };
    const ewDx = ewP1.x - ewP0.x;
    const ewDy = ewP1.y - ewP0.y;
    const ewLen = Math.hypot(ewDx, ewDy);
    const ewUx = ewDx / ewLen;
    const ewUy = ewDy / ewLen;
    const gBaseY = 0.04;
    const gBaseYaw = Math.atan2(ewUy, ewUx); // (bx, by) -> Three (bx, z, -by) => local +X = (ewUx, 0, -ewUy)
    const b2Three = (bx, by, bz) => new THREE.Vector3(bx, bz, -by);

    const matGateGrille = new THREE.MeshStandardMaterial({ color: 0x161a20, roughness: 0.48, metalness: 0.48 });
    const matSheet = new THREE.MeshStandardMaterial({ color: 0x1a1e24, roughness: 0.54, metalness: 0.40 });
    const matRib = new THREE.MeshStandardMaterial({ color: 0x101318, roughness: 0.50, metalness: 0.46 });
    registerLitMaterial(matGateGrille);
    registerLitMaterial(matSheet);
    registerLitMaterial(matRib);

    // Textura circular com o número "8" para o portão da torcida visitante (fiel à foto real!)
    const signCanvas = document.createElement('canvas');
    signCanvas.width = 256;
    signCanvas.height = 256;
    const sCtx = signCanvas.getContext('2d');
    sCtx.fillStyle = '#181c22';
    sCtx.fillRect(0, 0, 256, 256);
    sCtx.beginPath();
    sCtx.arc(128, 128, 114, 0, Math.PI * 2);
    sCtx.fillStyle = '#ecebe6';
    sCtx.fill();
    sCtx.lineWidth = 18;
    sCtx.strokeStyle = '#b91c1c';
    sCtx.stroke();
    sCtx.fillStyle = '#b91c1c';
    sCtx.font = 'bold 148px sans-serif';
    sCtx.textAlign = 'center';
    sCtx.textBaseline = 'middle';
    sCtx.fillText('8', 128, 134);
    const gate8Tex = new THREE.CanvasTexture(signCanvas);
    gate8Tex.colorSpace = THREE.SRGBColorSpace;
    const matGate8Badge = new THREE.MeshStandardMaterial({ map: gate8Tex, roughness: 0.65, metalness: 0.15 });
    registerLitMaterial(matGate8Badge);

    const eastGateSpecs = [
      {
        id: 'EAST_GATE_8_VISITOR',
        label: 'Portão 8 — Torcida Visitante (Arq. Norte)',
        centerD: 26.0,
        clearW: 3.12,
        solidH: 2.85,
        totalH: 2.85,
        badgeMat: matGate8Badge,
      },
      {
        id: 'EAST_GATE_10_AMBULANCE',
        label: 'Portão 10 / Ambulância (Av. JK)',
        centerD: 41.0,
        clearW: 5.50,
        solidH: 2.86,
        totalH: 2.86,
      },
      {
        id: 'EAST_GATE_11',
        label: 'Portão 11 (Av. JK)',
        centerD: 125.0,
        clearW: 5.30,
        solidH: 2.28,
        totalH: 3.00,
      },
    ];

    const buildDoubleLeafMetalGate = (gSpec, p0, p1) => {
      const dx = p1.x - p0.x;
      const dy = p1.y - p0.y;
      const segLen = Math.hypot(dx, dy);
      const ux = dx / segLen;
      const uy = dy / segLen;
      const gBaseYaw = Math.atan2(uy, ux);
      const halfW = gSpec.clearW * 0.5 - 0.02;
      const gThick = 0.075;
      const gLeaves = [];

      const openRad = THREE.MathUtils.degToRad(gSpec.openAngleDeg || 95);
      const swingSign = gSpec.openOutward ? -1 : 1;
      for (const sideInfo of [
        { hingeSide: -1, dHinge: gSpec.centerD - gSpec.clearW * 0.5, openAngle: swingSign * (-openRad) },
        { hingeSide: 1, dHinge: gSpec.centerD + gSpec.clearW * 0.5, openAngle: swingSign * (+openRad) },
      ]) {
        const hx = p0.x + ux * sideInfo.dHinge;
        const hy = p0.y + uy * sideInfo.dHinge;
        const hingeWorld = b2Three(hx, hy, gBaseY);
        const pivot = new THREE.Group();
        pivot.name = `InteractiveDoor_${gSpec.id}_${sideInfo.hingeSide < 0 ? 'N' : 'S'}`;
        pivot.position.copy(hingeWorld);
        pivot.rotation.y = gBaseYaw;

        const leafCx = -sideInfo.hingeSide * (halfW * 0.5);
        const sheetMesh = new THREE.Mesh(new THREE.BoxGeometry(halfW, gSpec.solidH, gThick), matSheet);
        sheetMesh.position.set(leafCx, gSpec.solidH * 0.5, 0);
        sheetMesh.castShadow = true;
        sheetMesh.receiveShadow = true;
        pivot.add(sheetMesh);

        const nRibs = gSpec.nRibs || 12;
        for (let ri = 0; ri <= nRibs; ri++) {
          const rx = leafCx - halfW * 0.5 + (ri / nRibs) * halfW;
          const rw = (ri === 0 || ri === nRibs) ? 0.048 : 0.024;
          const rib = new THREE.Mesh(new THREE.BoxGeometry(rw, gSpec.solidH, gThick + 0.014), matRib);
          rib.position.set(rx, gSpec.solidH * 0.5, 0);
          pivot.add(rib);
        }

        if (gSpec.badgeMat) {
          const badgePlaneW = 0.44;
          const badgePlaneH = 0.88;
          const bGeo = new THREE.PlaneGeometry(badgePlaneW, badgePlaneH);
          const uv = bGeo.attributes.uv;
          const uStart = sideInfo.hingeSide < 0 ? 0.5 : 0.0;
          const uEnd = sideInfo.hingeSide < 0 ? 1.0 : 0.5;
          for (let ui = 0; ui < uv.count; ui++) {
            const ox = uv.getX(ui);
            uv.setX(ui, uStart + ox * (uEnd - uStart));
          }
          uv.needsUpdate = true;
          const bMesh = new THREE.Mesh(bGeo, gSpec.badgeMat);
          const bxOff = sideInfo.hingeSide < 0 ? (halfW - badgePlaneW * 0.5) : (-halfW + badgePlaneW * 0.5);
          bMesh.position.set(bxOff, 1.65, -(gThick * 0.5 + 0.016));
          bMesh.rotation.y = Math.PI;
          pivot.add(bMesh);
        }

        const grilleH = gSpec.totalH - gSpec.solidH;
        if (grilleH > 0.1) {
          const grilleCy = gSpec.solidH + grilleH * 0.5;
          for (const railY of [gSpec.solidH + 0.025, gSpec.totalH - 0.025]) {
            const rail = new THREE.Mesh(new THREE.BoxGeometry(halfW, 0.05, gThick), matGateGrille);
            rail.position.set(leafCx, railY, 0);
            pivot.add(rail);
          }
          const nBars = gSpec.nBars || 14;
          for (let bi = 0; bi <= nBars; bi++) {
            const bx = leafCx - halfW * 0.5 + (bi / nBars) * halfW;
            const bw = (bi === 0 || bi === nBars) ? 0.048 : 0.026;
            const bar = new THREE.Mesh(new THREE.BoxGeometry(bw, grilleH, gThick * 0.72), matGateGrille);
            bar.position.set(bx, grilleCy, 0);
            bar.castShadow = true;
            pivot.add(bar);
          }
        }

        for (const dh of [0.35, 1.45, 2.55]) {
          const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.14, 8), matHinge);
          hinge.position.set(0, dh, 0);
          pivot.add(hinge);
        }

        scene.add(pivot);
        gLeaves.push({
          pivot,
          hingeWorld,
          baseYaw: gBaseYaw,
          hingeSide: sideInfo.hingeSide,
          width: halfW,
          height: gSpec.totalH,
          thick: gThick,
          openAngle: sideInfo.openAngle,
          angle: 0,
        });
      }

      interactiveDoors.push({
        id: gSpec.id,
        label: gSpec.label,
        isGate: true,
        centerWorld: b2Three(p0.x + ux * gSpec.centerD, p0.y + uy * gSpec.centerD, gBaseY + gSpec.totalH * 0.5),
        interactRadius: gSpec.interactRadius || 4.5,
        leaves: gLeaves,
        angle: 0,
        isOpen: false,
      });
    };

    for (const gSpec of eastGateSpecs) {
      buildDoubleLeafMetalGate(gSpec, ewP0, ewP1);
    }

    // Portão veicular amplo em ângulo reto (90°) ocupando todo o vão da Rua João da Silva Silveira -> Terreno 694 (abrindo para fora!)
    buildDoubleLeafMetalGate(
      {
        id: 'SOUTH_JSS_BUS_GATE',
        label: 'Portão R. João da Silva Silveira (Acesso Ônibus / 694)',
        centerD: 7.573,
        clearW: 14.52,
        solidH: 2.15,
        totalH: 2.85,
        openOutward: true,
        openAngleDeg: 86,
        nRibs: 26,
        nBars: 28,
        interactRadius: 8.5,
      },
      { x: 33.630, y: -67.480 },
      { x: 32.382, y: -82.575 }
    );

    // Porta automática dupla de vidro deslizante da Loja de Conveniência do Posto RodOil (u = 20.70, v = 112.82 -> rel rx = +1.70, ry = -5.68)
    {
      const shopDoorYaw = -PITCH_AZIMUTH_RAD;
      const localUVToThree = (u, v, z = 0) => new THREE.Vector3(u * COS_AZ + v * SIN_AZ, z, u * SIN_AZ - v * COS_AZ);
      const shopCenterU = 20.70;
      const shopV = 112.82;
      const doorBaseY = 0.152;
      const clearW = 2.40;
      const leafW = 1.21;
      const doorH = 2.38;
      const doorThick = 0.055;
      const frameT = 0.06;
      const maxSlide = 1.15;

      const matShopFrame = new THREE.MeshStandardMaterial({ color: 0x11151b, roughness: 0.40, metalness: 0.55 });
      const matShopGlass = new THREE.MeshStandardMaterial({
        color: 0x1f2c38,
        roughness: 0.08,
        metalness: 0.18,
        transparent: true,
        opacity: 0.42,
        side: THREE.DoubleSide,
      });
      const matShopBar = new THREE.MeshStandardMaterial({ color: 0xdbe2ea, roughness: 0.24, metalness: 0.84 });
      const matShopSafety = new THREE.MeshStandardMaterial({ color: 0xc81e1e, roughness: 0.55, metalness: 0.05 });
      for (const sm of [matShopFrame, matShopGlass, matShopBar, matShopSafety]) {
        registerLitMaterial(sm);
      }

      const shopLeaves = [];
      for (const sideInfo of [
        { name: 'L', hingeSide: -1, slideSign: -1, uStart: shopCenterU - clearW * 0.5 },
        { name: 'R', hingeSide: 1, slideSign: 1, uStart: shopCenterU + clearW * 0.5 },
      ]) {
        const closedWorld = localUVToThree(sideInfo.uStart, shopV, doorBaseY);
        const hingeWorld = closedWorld.clone();
        const pivot = new THREE.Group();
        pivot.name = `InteractiveDoor_POSTO_SHOP_AUTO_${sideInfo.name}`;
        pivot.position.copy(closedWorld);
        pivot.rotation.y = shopDoorYaw;

        const leafCx = -sideInfo.hingeSide * (leafW * 0.5);
        // Moldura preta de alumínio (superior, inferior e montantes laterais)
        const fBot = new THREE.Mesh(new THREE.BoxGeometry(leafW, frameT * 1.35, doorThick), matShopFrame);
        fBot.position.set(leafCx, frameT * 0.675, 0);
        pivot.add(fBot);

        const fTop = new THREE.Mesh(new THREE.BoxGeometry(leafW, frameT, doorThick), matShopFrame);
        fTop.position.set(leafCx, doorH - frameT * 0.5, 0);
        pivot.add(fTop);

        const fSideL = new THREE.Mesh(new THREE.BoxGeometry(frameT, doorH, doorThick), matShopFrame);
        fSideL.position.set(leafCx - leafW * 0.5 + frameT * 0.5, doorH * 0.5, 0);
        pivot.add(fSideL);

        const fSideR = new THREE.Mesh(new THREE.BoxGeometry(frameT, doorH, doorThick), matShopFrame);
        fSideR.position.set(leafCx + leafW * 0.5 - frameT * 0.5, doorH * 0.5, 0);
        pivot.add(fSideR);

        // Travessa central horizontal + puxador metálico frente/verso + faixa de segurança vermelha RodOil
        const midRail = new THREE.Mesh(new THREE.BoxGeometry(leafW - frameT * 1.6, 0.055, doorThick * 0.92), matShopFrame);
        midRail.position.set(leafCx, 1.05, 0);
        pivot.add(midRail);

        const safetyStrip = new THREE.Mesh(new THREE.BoxGeometry(leafW - frameT * 2.2, 0.045, doorThick * 0.45), matShopSafety);
        safetyStrip.position.set(leafCx, 1.34, 0);
        pivot.add(safetyStrip);

        for (const faceZ of [-1, 1]) {
          const handle = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.028, 0.024), matShopBar);
          handle.position.set(leafCx, 1.05, faceZ * (doorThick * 0.5 + 0.015));
          pivot.add(handle);
        }

        const glassPane = new THREE.Mesh(
          new THREE.BoxGeometry(leafW - frameT * 1.8, doorH - frameT * 2.2, doorThick * 0.36),
          matShopGlass
        );
        glassPane.position.set(leafCx, doorH * 0.5 + frameT * 0.15, 0);
        pivot.add(glassPane);

        scene.add(pivot);
        shopLeaves.push({
          pivot,
          closedWorld,
          hingeWorld,
          baseYaw: shopDoorYaw,
          hingeSide: sideInfo.hingeSide,
          slideSign: sideInfo.slideSign,
          width: leafW,
          height: doorH,
          thick: doorThick,
          openAngle: 0,
          angle: 0,
        });
      }

      interactiveDoors.push({
        id: 'POSTO_SHOP_AUTO',
        label: 'Loja de Conveniência (Posto RodOil)',
        isSliding: true,
        autoOpen: true,
        maxSlide,
        slideOffset: 0,
        centerWorld: localUVToThree(shopCenterU, shopV, doorBaseY + doorH * 0.5),
        leaves: shopLeaves,
        angle: 0,
        isOpen: false,
      });
    }

    // Porta automática dupla de vidro deslizante da entrada principal do Studio Xavante (R. Gen. Neto, 40/55 -> dá acesso ao Saguão!)
    {
      const gnYawLocal = 0.011797;
      const lobbyDoorYaw = gnYawLocal - PITCH_AZIMUTH_RAD;
      const localUVToThree = (u, v, z = 0) => new THREE.Vector3(u * COS_AZ + v * SIN_AZ, z, u * SIN_AZ - v * COS_AZ);
      const lobCenterU = -27.1605;
      const lobCenterV = 133.5087;
      const doorBaseY = 0.152;
      const clearW = 2.04;
      const leafW = 1.03;
      const doorH = 2.40;
      const doorThick = 0.05;
      const frameT = 0.05;
      const maxSlide = 0.96;
      const gCos = Math.cos(gnYawLocal);
      const gSin = Math.sin(gnYawLocal);

      const matLobFrame = new THREE.MeshStandardMaterial({ color: 0x11151b, roughness: 0.38, metalness: 0.55 });
      const matLobGlass = new THREE.MeshStandardMaterial({
        color: 0x263542,
        roughness: 0.06,
        metalness: 0.18,
        transparent: true,
        opacity: 0.30,
        side: THREE.DoubleSide,
      });
      const matLobHandle = new THREE.MeshStandardMaterial({ color: 0xdbe2ea, roughness: 0.22, metalness: 0.85 });
      for (const lm of [matLobFrame, matLobGlass, matLobHandle]) {
        registerLitMaterial(lm);
      }

      const lobLeaves = [];
      for (const sideInfo of [
        { name: 'L', hingeSide: -1, slideSign: -1, offAlong: -clearW * 0.5 },
        { name: 'R', hingeSide: 1, slideSign: 1, offAlong: clearW * 0.5 },
      ]) {
        const closedWorld = localUVToThree(
          lobCenterU + sideInfo.offAlong * gCos,
          lobCenterV + sideInfo.offAlong * gSin,
          doorBaseY
        );
        const hingeWorld = closedWorld.clone();
        const pivot = new THREE.Group();
        pivot.name = `InteractiveDoor_STUDIOX_LOBBY_AUTO_${sideInfo.name}`;
        pivot.position.copy(closedWorld);
        pivot.rotation.y = lobbyDoorYaw;

        const leafCx = -sideInfo.hingeSide * (leafW * 0.5);
        const fBot = new THREE.Mesh(new THREE.BoxGeometry(leafW, frameT * 1.25, doorThick), matLobFrame);
        fBot.position.set(leafCx, frameT * 0.625, 0);
        pivot.add(fBot);

        const fTop = new THREE.Mesh(new THREE.BoxGeometry(leafW, frameT, doorThick), matLobFrame);
        fTop.position.set(leafCx, doorH - frameT * 0.5, 0);
        pivot.add(fTop);

        const fSideL = new THREE.Mesh(new THREE.BoxGeometry(frameT, doorH, doorThick), matLobFrame);
        fSideL.position.set(leafCx - leafW * 0.5 + frameT * 0.5, doorH * 0.5, 0);
        pivot.add(fSideL);

        const fSideR = new THREE.Mesh(new THREE.BoxGeometry(frameT, doorH, doorThick), matLobFrame);
        fSideR.position.set(leafCx + leafW * 0.5 - frameT * 0.5, doorH * 0.5, 0);
        pivot.add(fSideR);

        // Barra horizontal de segurança e puxadores verticais em aço inox (conforme vidro da foto real)
        const midBar = new THREE.Mesh(new THREE.BoxGeometry(leafW - frameT * 1.8, 0.04, doorThick * 0.9), matLobHandle);
        midBar.position.set(leafCx, 1.05, 0);
        pivot.add(midBar);

        const pullOffset = sideInfo.hingeSide * (leafW * 0.32);
        for (const faceZ of [-1, 1]) {
          const handle = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.52, 0.024), matLobHandle);
          handle.position.set(leafCx + pullOffset, 1.12, faceZ * (doorThick * 0.5 + 0.014));
          pivot.add(handle);
        }

        const glassPane = new THREE.Mesh(
          new THREE.BoxGeometry(leafW - frameT * 1.8, doorH - frameT * 2.1, doorThick * 0.34),
          matLobGlass
        );
        glassPane.position.set(leafCx, doorH * 0.5 + frameT * 0.12, 0);
        pivot.add(glassPane);

        scene.add(pivot);
        lobLeaves.push({
          pivot,
          closedWorld,
          hingeWorld,
          baseYaw: lobbyDoorYaw,
          hingeSide: sideInfo.hingeSide,
          slideSign: sideInfo.slideSign,
          width: leafW,
          height: doorH,
          thick: doorThick,
          openAngle: 0,
          angle: 0,
        });
      }

      interactiveDoors.push({
        id: 'STUDIOX_LOBBY_AUTO',
        label: 'Saguão Studio Xavante (R. Gen. Neto, 40)',
        isSliding: true,
        autoOpen: true,
        maxSlide,
        slideOffset: 0,
        centerWorld: localUVToThree(lobCenterU, lobCenterV, doorBaseY + doorH * 0.5),
        leaves: lobLeaves,
        angle: 0,
        isOpen: false,
      });
    }
  }
}

let cadastreLabelsGroup = null;

function createSouthCadastreLabels() {
  if (cadastreLabelsGroup) return;
  cadastreLabelsGroup = new THREE.Group();
  cadastreLabelsGroup.name = 'SouthCadastreLabels';
  cadastreLabelsGroup.visible = false;

  // Coordenadas em Blender world (wx, wy) convertidas para Three.js (wx, y, -wy)
  // [numero, wx, wy, isClub, sizeMode] — centradas sobre os telhados das casas mapeadas (ou terreno nos lotes sem casa)
  const lots = [
    ['694', -7.34, -94.72, true, 'big'],
    ['662', -72.32, -61.62, false, 'std'],
    ['656', -74.72, -67.35, false, 'std'],
    ['654', -77.10, -72.08, false, 'std'],
    ['650', -78.93, -79.92, false, 'std'],
    ['646', -76.34, -94.48, false, 'std'],
    ['642', -89.60, -103.72, false, 'std'],
    ['640', -92.59, -112.13, false, 'std'],
    ['84', -82.49, -114.47, false, 'std'],
    ['80', -73.45, -117.40, false, 'std'],
    ['78', -60.47, -118.34, false, 'std'],
    ['72', -52.84, -123.91, false, 'std'],
    ['72A', -43.15, -104.59, false, 'std'],
    ['56', -35.05, -126.56, false, 'std'],
    ['76', -25.27, -107.26, false, 'std'],
    ['50', -20.28, -132.17, false, 'std'],
    ['38', -4.64, -138.64, false, 'std'],
    ['25', 32.29, -90.78, false, 'std'],
    ['21', 40.37, -90.20, false, 'std'],
    ['17', 48.31, -90.62, false, 'std'],
    ['13', 55.09, -93.30, false, 'std'],
    ['9', 63.93, -92.21, false, 'std'],
    ['5', 74.53, -94.47, false, 'std'],
    ['22', 8.72, -140.23, false, 'std'],
    ['20', 17.70, -147.25, false, 'std'],
    ['18', 32.20, -141.73, false, 'std'],
    ['16', 39.43, -149.71, false, 'std'],
    ['14', 47.80, -154.01, false, 'std'],
    ['10', 56.67, -153.85, false, 'std'],
    ['8', 63.50, -158.87, false, 'std'],
    ['6', 76.19, -149.31, false, 'std'],
    ['4', 81.46, -163.16, false, 'std'],
    // Leste da Av. Juscelino Kubitschek (mapeamento Prefeitura)
    ['1550', 130.63, 101.50, false, 'big'],
    ['1516', 124.93, 63.34, false, 'small'],
    ['1508', 128.38, 56.25, false, 'std'],
    ['30', 134.82, 54.80, false, 'small'],
    ['1498', 128.81, 49.00, false, 'std'],
    ['40', 138.18, 48.75, false, 'small'],
    ['1488', 129.21, 42.25, false, 'std'],
    ['42', 138.54, 42.25, false, 'small'],
    ['1478', 127.85, 34.00, false, 'std'],
    ['52', 138.99, 34.00, false, 'small'],
    ['1468', 130.27, 24.50, false, 'std'],
    ['1458', 130.85, 14.75, false, 'std'],
    ['89', 139.70, 21.00, false, 'small'],
    ['1438', 131.39, 5.30, false, 'std'],
    ['79', 140.31, 9.65, false, 'small'],
    ['1408', 132.78, -18.30, false, 'std'],
    ['40', 139.69, -16.60, false, 'small'],
    ['44', 143.67, -15.40, false, 'small'],
    ['1398', 133.44, -28.75, false, 'std'],
    ['46', 142.37, -27.75, false, 'small'],
    ['1388', 135.15, -38.00, false, 'std'],
    ['1378', 136.45, -47.00, false, 'std'],
    ['1368', 135.18, -57.00, false, 'std'],
    ['31', 142.15, -57.00, false, 'small'],
    ['53', 146.05, -57.00, false, 'small'],
    ['1358', 138.00, -67.75, false, 'std'],
    ['1330', 137.79, -91.00, false, 'std'],
    ['1320', 138.49, -102.15, false, 'std'],
    ['44', 146.72, -96.55, false, 'small'],
    ['47', 143.94, -140.00, false, 'big'],
    ['1240', 147.45, -204.95, false, 'std'],
  ];

  const texCache = new Map();
  const dimByMode = {
    big: [7.2, 4.05],
    std: [3.8, 2.14],
    small: [2.8, 1.58],
  };
  const geoByMode = {
    big: new THREE.PlaneGeometry(7.2, 4.05),
    std: new THREE.PlaneGeometry(3.8, 2.14),
    small: new THREE.PlaneGeometry(2.8, 1.58),
  };

  for (const [num, wx, wy, isClub, sizeMode] of lots) {
    const key = `${num}_${isClub ? 1 : 0}`;
    let tex = texCache.get(key);
    if (!tex) {
      const c = document.createElement('canvas');
      c.width = 256;
      c.height = 144;
      const ctx = c.getContext('2d');
      ctx.clearRect(0, 0, c.width, c.height);

      ctx.beginPath();
      ctx.roundRect(14, 14, c.width - 28, c.height - 28, 28);
      ctx.fillStyle = isClub ? 'rgba(165, 22, 26, 0.90)' : 'rgba(15, 20, 26, 0.80)';
      ctx.fill();
      ctx.lineWidth = isClub ? 8 : 6;
      ctx.strokeStyle = isClub ? '#fef08a' : '#f8fafc';
      ctx.stroke();

      ctx.fillStyle = '#ffffff';
      ctx.font = isClub ? '900 74px system-ui, sans-serif' : '800 70px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(num, c.width * 0.5, c.height * 0.5 + 3);

      tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      texCache.set(key, tex);
    }

    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      side: THREE.FrontSide,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3,
    });
    const [pw, ph] = dimByMode[sizeMode] || dimByMode.std;
    const plaque = new THREE.Mesh(geoByMode[sizeMode] || geoByMode.std, mat);
    const centerY = getSurfaceHeightAt(wx, -wy, 25);
    let maxRoofY = centerY;
    for (const dx of [-0.45 * pw, 0, 0.45 * pw]) {
      for (const dz of [-0.45 * ph, 0, 0.45 * ph]) {
        const sy = getSurfaceHeightAt(wx + dx, -wy + dz, 25);
        if (sy <= centerY + 1.45 && sy > maxRoofY) {
          maxRoofY = sy;
        }
      }
    }
    plaque.position.set(wx, Math.max(0.06, maxRoofY) + 0.14, -wy);
    plaque.rotation.x = -Math.PI / 2;
    plaque.renderOrder = 6;
    cadastreLabelsGroup.add(plaque);
  }
  scene.add(cadastreLabelsGroup);
}

function playDoorSound(opening) {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    // Clique metálico da fechadura
    const clickOsc = ctx.createOscillator();
    const clickGain = ctx.createGain();
    clickOsc.type = 'triangle';
    clickOsc.frequency.setValueAtTime(opening ? 520 : 380, now);
    clickOsc.frequency.exponentialRampToValueAtTime(opening ? 220 : 140, now + 0.06);
    clickGain.gain.setValueAtTime(0.12, now);
    clickGain.gain.exponentialRampToValueAtTime(0.001, now + 0.07);
    clickOsc.connect(clickGain);
    clickGain.connect(ctx.destination);
    clickOsc.start(now);
    clickOsc.stop(now + 0.08);

    // Som suave do movimento metálico da folha
    const swishOsc = ctx.createOscillator();
    const swishGain = ctx.createGain();
    swishOsc.type = 'sine';
    swishOsc.frequency.setValueAtTime(opening ? 150 : 210, now + 0.05);
    swishOsc.frequency.linearRampToValueAtTime(opening ? 210 : 120, now + 0.28);
    swishGain.gain.setValueAtTime(0.045, now + 0.05);
    swishGain.gain.exponentialRampToValueAtTime(0.001, now + 0.30);
    swishOsc.connect(swishGain);
    swishGain.connect(ctx.destination);
    swishOsc.start(now + 0.05);
    swishOsc.stop(now + 0.31);
  } catch {
    // ignora erro de áudio
  }
}

function toggleDoor(door) {
  if (!door) return;
  door.isOpen = !door.isOpen;
  playDoorSound(door.isOpen);
  const noun = door.isGate ? 'Portão' : 'Porta';
  const stateWord = door.isGate ? (door.isOpen ? 'aberto' : 'fechado') : (door.isOpen ? 'aberta' : 'fechada');
  showToast(`${noun} ${stateWord}: ${door.label}`);
  updateDoorPrompt();
}

function updateDoorPrompt() {
  if (!interactPrompt) return;
  if (!isPlaying) {
    interactPrompt.classList.add('hidden');
    return;
  }
  if (player.activeLadder) {
    interactPrompt.textContent = 'Escada do Refletor — [W/↑] Subir • [S/↓] Descer (Shift: rápido)';
    interactPrompt.classList.remove('hidden');
    return;
  }
  if (activeDoor) {
    const noun = activeDoor.isGate ? 'portão' : 'porta';
    const verb = activeDoor.isOpen ? `Fechar ${noun}` : `Abrir ${noun}`;
    const hint = isTouchViewport() ? 'Toque' : 'O / Clique';
    interactPrompt.textContent = `${verb} — ${activeDoor.label} [${hint}]`;
    interactPrompt.classList.remove('hidden');
    return;
  }
  if (nearLadder) {
    const hint = isTouchViewport() ? 'Toque' : 'O / Clique';
    const action = nearLadder.fromTop ? 'Descer pela escada' : 'Subir pela escada';
    interactPrompt.textContent = `${action} — ${nearLadder.ladder.label} [${hint}]`;
    interactPrompt.classList.remove('hidden');
    return;
  }
  interactPrompt.classList.add('hidden');
}

function isPlayerInFrontOfDoor(d) {
  const yaw = d.leaves ? d.leaves[0].baseYaw : d.baseYaw;
  const totalW = d.leaves ? d.leaves.reduce((sum, lf) => sum + lf.width, 0) : d.width;
  const doorH = d.leaves ? d.leaves[0].height : d.height;
  if (!Number.isFinite(yaw) || !Number.isFinite(totalW) || !Number.isFinite(doorH)) {
    return null;
  }

  const doorMinY = d.centerWorld.y - doorH * 0.5;
  const doorMaxY = d.centerWorld.y + doorH * 0.5;
  if (player.position.y < doorMinY - 0.85 || player.position.y > doorMaxY - 0.25) {
    return null;
  }

  const dx = player.position.x - d.centerWorld.x;
  const dz = player.position.z - d.centerWorld.z;
  const tx = Math.cos(yaw);
  const tz = -Math.sin(yaw);
  const nx = Math.sin(yaw);
  const nz = Math.cos(yaw);

  const absAlong = Math.abs(dx * tx + dz * tz);
  const absPerp = Math.abs(dx * nx + dz * nz);
  const maxAlong = totalW * 0.5 + 0.15;
  const maxPerp = (d.isGate && totalW >= 3.0) ? 2.15 : 1.65;

  if (absAlong <= maxAlong && absPerp <= maxPerp) {
    return absPerp + absAlong * 0.35;
  }
  return null;
}

function updateInteractiveDoors(dt) {
  let nearest = null;
  let nearestScore = Infinity;
  const lerpK = 1 - Math.exp(-8.5 * dt);
  const slideLerpK = 1 - Math.exp(-7.5 * dt);

  for (let i = 0; i < interactiveDoors.length; i++) {
    const d = interactiveDoors[i];
    if (d.autoOpen && d.isSliding && d.leaves) {
      const yaw = d.leaves[0].baseYaw;
      const doorH = d.leaves[0].height;
      const doorMinY = d.centerWorld.y - doorH * 0.5;
      const doorMaxY = d.centerWorld.y + doorH * 0.5;
      const dx = player.position.x - d.centerWorld.x;
      const dz = player.position.z - d.centerWorld.z;
      const tx = Math.cos(yaw);
      const tz = -Math.sin(yaw);
      const nx = Math.sin(yaw);
      const nz = Math.cos(yaw);
      const absAlong = Math.abs(dx * tx + dz * tz);
      const absPerp = Math.abs(dx * nx + dz * nz);
      const inYRange = player.position.y >= doorMinY - 0.85 && player.position.y <= doorMaxY;
      const shouldOpen = inYRange && absAlong <= 2.35 && absPerp <= 3.60;

      if (shouldOpen !== d.isOpen) {
        d.isOpen = shouldOpen;
        playDoorSound(d.isOpen);
      }

      const targetSlide = d.isOpen ? d.maxSlide : 0;
      if (Math.abs(targetSlide - d.slideOffset) > 0.0008) {
        d.slideOffset += (targetSlide - d.slideOffset) * slideLerpK;
        for (let li = 0; li < d.leaves.length; li++) {
          const leaf = d.leaves[li];
          leaf.pivot.position.set(
            leaf.closedWorld.x + tx * leaf.slideSign * d.slideOffset,
            leaf.closedWorld.y,
            leaf.closedWorld.z + tz * leaf.slideSign * d.slideOffset
          );
          leaf.hingeWorld.copy(leaf.pivot.position);
        }
        markShadowsDirty();
      }
      continue;
    }

    if (d.leaves) {
      for (let li = 0; li < d.leaves.length; li++) {
        const leaf = d.leaves[li];
        const targetAngle = d.isOpen ? leaf.openAngle : 0;
        if (Math.abs(targetAngle - leaf.angle) > 0.0005) {
          leaf.angle += (targetAngle - leaf.angle) * lerpK;
          leaf.pivot.rotation.y = leaf.baseYaw + leaf.angle;
          markShadowsDirty();
        }
      }
    } else {
      const targetAngle = d.isOpen ? d.openAngle : 0;
      if (Math.abs(targetAngle - d.angle) > 0.0005) {
        d.angle += (targetAngle - d.angle) * lerpK;
        d.pivot.rotation.y = d.baseYaw + d.angle;
        markShadowsDirty();
      }
    }

    const score = isPlayerInFrontOfDoor(d);
    if (score !== null && score < nearestScore) {
      nearestScore = score;
      nearest = d;
    }
  }

  if (nearest !== activeDoor) {
    activeDoor = nearest;
    updateDoorPrompt();
  }
}

function createCanalWaterSurface() {
  const positions = [];
  const uvs = [];
  const indices = [];
  const widthSegs = 12;
  const segStep = 1.25;

  // Amostra pontos uniformemente ao longo da polilinha do canal
  const spine = [];
  let accumDist = 0;
  for (let i = 0; i < CANAL_POINTS_XZ.length - 1; i++) {
    const [ax, az] = CANAL_POINTS_XZ[i];
    const [bx, bz] = CANAL_POINTS_XZ[i + 1];
    const dx = bx - ax;
    const dz = bz - az;
    const segLen = Math.hypot(dx, dz);
    const steps = Math.max(1, Math.round(segLen / segStep));
    const nx = -dz / segLen;
    const nz = dx / segLen;
    for (let s = 0; s < steps; s++) {
      if (i > 0 && s === 0) continue;
      const t = s / steps;
      spine.push({
        x: ax + dx * t,
        z: az + dz * t,
        nx,
        nz,
        d: accumDist + segLen * t,
      });
    }
    accumDist += segLen;
    if (i === CANAL_POINTS_XZ.length - 2) {
      spine.push({ x: bx, z: bz, nx, nz, d: accumDist });
    }
  }

  for (let r = 0; r < spine.length; r++) {
    const p = spine[r];
    for (let c = 0; c <= widthSegs; c++) {
      const u = c / widthSegs;
      const offset = (u - 0.5) * 2.0 * CANAL_HALF_WIDTH;
      positions.push(p.x + p.nx * offset, WATER_SURFACE_Y, p.z + p.nz * offset);
      uvs.push(u, p.d);
    }
  }

  const rowStride = widthSegs + 1;
  for (let r = 0; r < spine.length - 1; r++) {
    for (let c = 0; c < widthSegs; c++) {
      const a = r * rowStride + c;
      const b = a + 1;
      const d = (r + 1) * rowStride + c;
      const e = d + 1;
      indices.push(a, b, d, b, e, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  const mat = new THREE.ShaderMaterial({
    uniforms: waterUniforms,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    vertexShader: `
      uniform float uTime;
      uniform vec3 uPlayerPos;
      uniform float uPlayerRipple;
      varying vec3 vWorldPos;
      varying vec2 vWaterUv;
      varying float vWaveH;

      void main() {
        vWaterUv = uv;
        vec3 pos = position;
        float w1 = sin(uv.y * 0.65 - uTime * 2.1 + uv.x * 5.2) * 0.022;
        float w2 = cos(uv.y * 1.35 - uTime * 3.0 - uv.x * 8.5) * 0.012;
        float w3 = sin(uv.x * 14.0 + uTime * 1.7 + uv.y * 0.4) * 0.008;

        vec4 worldPos = modelMatrix * vec4(pos, 1.0);
        float distP = length(worldPos.xz - uPlayerPos.xz);
        float ripple = sin(distP * 5.2 - uTime * 8.5) * exp(-distP * 0.42) * uPlayerRipple * 0.055;

        float totalWave = w1 + w2 + w3 + ripple;
        pos.y += totalWave;
        vWaveH = totalWave;

        worldPos = modelMatrix * vec4(pos, 1.0);
        vWorldPos = worldPos.xyz;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uSkyColor;
      uniform vec3 uDeepColor;
      uniform vec3 uShallowColor;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform vec3 uPlayerPos;
      uniform float uPlayerRipple;
      uniform float uDirectOutput;
      uniform float uDirectExposure;

      varying vec3 vWorldPos;
      varying vec2 vWaterUv;
      varying float vWaveH;

      ${AGX_DIRECT_OUTPUT_GLSL}

      vec3 finalizeWaterColor(vec3 col) {
        if (uDirectOutput > 0.5) {
          return applyAgXDirectOutput(col, uDirectExposure);
        }
        return col;
      }

      void main() {
        vec2 p = vWorldPos.xz;
        // Ondulações procedurais em camadas fluindo suavemente ao longo do canal
        float nx =
          cos(p.x * 2.3 + p.y * 0.9 - uTime * 2.2) * 0.065 +
          sin(p.x * 4.8 - p.y * 2.1 + uTime * 3.1) * 0.042 +
          cos(p.x * 8.5 + p.y * 4.3 - uTime * 4.2) * 0.022;
        float nz =
          sin(p.y * 1.8 - uTime * 2.4 + p.x * 1.2) * 0.065 +
          cos(p.y * 3.9 - uTime * 3.4 - p.x * 2.4) * 0.042 +
          sin(p.y * 7.6 - uTime * 4.6 + p.x * 3.5) * 0.022;

        // Marolas concêntricas ao redor do jogador nadando
        vec2 toPlayer = p - uPlayerPos.xz;
        float distP = length(toPlayer);
        float ring = 0.0;
        if (uPlayerRipple > 0.01 && distP < 12.0) {
          float waveGrad = cos(distP * 5.2 - uTime * 8.5) * exp(-distP * 0.42) * uPlayerRipple;
          vec2 dirP = toPlayer / max(distP, 0.001);
          nx += dirP.x * waveGrad * 0.24;
          nz += dirP.y * waveGrad * 0.24;
          ring = max(0.0, sin(distP * 5.2 - uTime * 8.5)) * exp(-distP * 0.5) * uPlayerRipple;
        }

        vec3 N = normalize(vec3(nx, 1.0, nz));
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uSunDir);

        float edgeDist = min(vWaterUv.x, 1.0 - vWaterUv.x);
        float foamEdge = smoothstep(0.085, 0.0, edgeDist) * (0.42 + 0.22 * sin(vWaterUv.y * 2.4 - uTime * 2.5));
        float foamWake = ring * 0.55;

        if (!gl_FrontFacing) {
          // Vista de baixo da água olhando para cima (superfície translúcida brilhante)
          vec3 Ndown = -N;
          float upDot = clamp(dot(Ndown, V), 0.0, 1.0);
          float snell = smoothstep(0.22, 0.78, upDot);
          vec3 underCol = mix(uDeepColor * 0.85, mix(uShallowColor * 1.25, uSkyColor * 1.05, 0.55), snell);
          underCol += uSunColor * pow(max(dot(V, -L), 0.0), 16.0) * 0.45;
          underCol += vec3(0.55, 0.88, 0.94) * foamWake * 0.4;
          gl_FragColor = vec4(finalizeWaterColor(underCol), mix(0.88, 0.52, snell));
          return;
        }

        float NdotV = max(dot(N, V), 0.0);
        float fresnel = pow(1.0 - NdotV, 3.2);

        vec3 baseWater = mix(uShallowColor, uDeepColor, smoothstep(0.02, 0.35, edgeDist));
        baseWater += vec3(0.04, 0.09, 0.10) * (vWaveH * 10.0);

        vec3 reflectSky = mix(uSkyColor, uSunColor, 0.22);
        vec3 col = mix(baseWater, reflectSky, clamp(0.22 + fresnel * 0.68, 0.0, 0.92));

        // Brilho especular do sol dançando nas marolas
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(N, H), 0.0), 96.0);
        float broadSpec = pow(max(dot(N, H), 0.0), 18.0) * 0.16;
        col += uSunColor * (spec * 1.15 + broadSpec);

        // Espuma sutil nas margens e nas ondas do nadador
        col = mix(col, vec3(0.84, 0.95, 0.97), clamp(foamEdge + foamWake, 0.0, 0.72));

        // Neblina exponencial sincronizada com a cena
        float camDist = length(cameraPosition - vWorldPos);
        float fogFactor = 1.0 - exp(-pow(camDist * uFogDensity, 2.0));
        col = mix(col, uFogColor, clamp(fogFactor, 0.0, 1.0));

        float alpha = clamp(0.76 + fresnel * 0.18 + foamEdge * 0.18 + foamWake * 0.14, 0.72, 0.96);
        gl_FragColor = vec4(finalizeWaterColor(col), alpha);
      }
    `,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'Canal_Animated_Water';
  mesh.renderOrder = 2;
  return mesh;
}

function createUnderwaterBubbles() {
  const count = 90;
  const positions = new Float32Array(count * 3);
  bubbleBaseOffsets = [];
  for (let i = 0; i < count; i++) {
    const ox = (Math.random() - 0.5) * 6.5;
    const oy = Math.random() * 1.4;
    const oz = (Math.random() - 0.5) * 6.5;
    const speed = 0.28 + Math.random() * 0.45;
    const phase = Math.random() * Math.PI * 2;
    bubbleBaseOffsets.push({ ox, oy, oz, speed, phase });
    positions[i * 3] = ox;
    positions[i * 3 + 1] = CANAL_BED_Y + oy;
    positions[i * 3 + 2] = oz;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const mat = new THREE.PointsMaterial({
    color: 0xd8f8ff,
    size: 0.075,
    transparent: true,
    opacity: 0.65,
    depthWrite: false,
  });
  const pts = new THREE.Points(geo, mat);
  pts.visible = false;
  pts.frustumCulled = false;
  return pts;
}

// Sistema de Sombras em Cascata (CSM), Vento em Shader e Luzes Principais
const hemiLight = new THREE.HemisphereLight(0xffdcb8, 0x2d3a2e, 1.1);
scene.add(hemiLight);

const fillLight = new THREE.DirectionalLight(0x88b4ff, 0.55);
fillLight.position.set(-120, 60, 120);
scene.add(fillLight);

let csm = null;
const allCsmMaterials = new Set();
const windUniforms = { uWindTime: { value: 0 } };
let scoreboardBulbMat = null;
let lampGlowMat = null;
let floodlightBeams = null;

function applyCSMAndWindToMaterial(mat) {
  if (!mat || !csm) return;
  csm.setupMaterial(mat);
  if (
    mat.name === 'Mat_Tree_Foliage' ||
    mat.name === 'Mat_Tree_FoliageDark' ||
    mat.name === 'Mat_CornerFlag'
  ) {
    const prevCompile = mat.onBeforeCompile;
    const isFlag = mat.name === 'Mat_CornerFlag';
    mat.customProgramCacheKey = () => `csm_${csm.cascades}_wind_${mat.name}`;
    mat.onBeforeCompile = (shader, r) => {
      if (prevCompile) prevCompile(shader, r);
      shader.uniforms.uWindTime = windUniforms.uWindTime;
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          '#include <common>\nuniform float uWindTime;'
        )
        .replace(
          '#include <begin_vertex>',
          isFlag
            ? `#include <begin_vertex>
               float flagWave = sin(uWindTime * 7.8 - uv.x * 6.5) * 0.055 * uv.x;
               transformed.y += flagWave;
               transformed.z += cos(uWindTime * 6.2 - uv.x * 4.0) * 0.028 * uv.x;`
            : `#include <begin_vertex>
               float treeSway = sin(uWindTime * 1.45 + position.x * 0.48 + position.z * 0.52) * 0.058;
               transformed.x += treeSway;
               transformed.z += cos(uWindTime * 1.15 + position.z * 0.62) * 0.042;`
        );
    };
  }
  mat.needsUpdate = true;
}

function registerLitMaterial(mat) {
  if (!mat) return;
  if (!allCsmMaterials.has(mat)) {
    allCsmMaterials.add(mat);
    applyCSMAndWindToMaterial(mat);
  }
}

function createFloodlightBeams(corners) {
  // Apenas halo sutil na cabeça de cada torre/fileira de refletores (sem cones volumétricos fortes cruzando o campo)
  const group = new THREE.Group();
  group.name = 'NoCollide_FloodlightBeams';
  const fixtureGlowTex = createRadialGlowTexture(
    'rgba(255, 248, 224, 0.72)',
    'rgba(255, 232, 180, 0.20)',
    'rgba(255, 220, 155, 0.0)'
  );
  const spriteMat = new THREE.SpriteMaterial({
    map: fixtureGlowTex,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  for (const [fx, fy, fz] of corners) {
    const halo = new THREE.Sprite(spriteMat);
    halo.position.set(fx, fy - 0.3, fz);
    halo.scale.set(7.5, 7.5, 1);
    group.add(halo);
  }
  return group;
}

// Refletores noturnos do estádio (4 cantos + luz suave uniforme sobre o gramado)
const floodLights = [];
const floodPositions = [
  [75, 48, 65],
  [-75, 48, 65],
  [75, 48, -65],
  [-75, 48, -65],
];
for (const [fx, fy, fz] of floodPositions) {
  const light = new THREE.PointLight(0xfff4e0, 0, 210, 1.32);
  light.position.set(fx, fy, fz);
  scene.add(light);
  floodLights.push(light);
}
const pitchNightLight = new THREE.PointLight(0xfff7e6, 0, 165, 1.18);
pitchNightLight.position.set(0, 36, 0);
scene.add(pitchNightLight);

// Iluminação real dos postes da quadra e ruas ao redor do estádio (PointLights distribuídos pelo quarteirão)
const streetLights = [];
const streetLightPositions = [
  [-98, 10.5, 65],
  [-76, 10.5, 0],
  [-54, 10.5, -55],
  [-32, 10.5, -118],
  [18, 10.5, -150],
  [76, 10.5, -125],
  [118, 10.5, -72],
  [122, 10.5, -12],
  [126, 10.5, 48],
  [132, 10.5, 118],
  [136, 10.5, 185],
  [-72, 10.5, 132],
  [6, 10.5, 160],
  [60, 10.5, 175],
];
for (const [sx, sy, sz] of streetLightPositions) {
  const sLight = new THREE.PointLight(0xffe1a8, 0, 58, 1.28);
  sLight.position.set(sx, sy, sz);
  scene.add(sLight);
  streetLights.push(sLight);
}

// Focos visuais e poças de luz no chão para todos os 73 postes mapeados ao redor da quadra
const STREET_LAMP_BULBS = [
  [117.83, 7.55, -108.12, 12.5], [119.03, 7.55, -65.14, 12.5], [120.5, 7.55, -37.29, 12.5],
  [123.63, 7.55, 15.61, 12.5], [125.41, 7.55, 43.52, 12.5], [128.52, 7.55, 91.48, 12.5],
  [130.08, 7.55, 119.4, 12.5], [131.86, 7.55, 147.34, 12.5], [133.63, 7.55, 175.28, 12.5],
  [135.93, 7.55, 203.0, 12.5], [129.54, 7.55, -71.04, 12.0], [-104.48, 7.55, 123.47, 12.5],
  [-77.94, 7.55, 132.39, 12.5], [-51.4, 7.55, 141.31, 12.5], [-20.06, 7.55, 151.74, 12.5],
  [6.56, 7.55, 160.42, 12.5], [33.18, 7.55, 169.1, 12.5], [59.8, 7.55, 177.77, 12.5],
  [141.06, 7.55, 196.21, 12.5], [-15.08, 7.55, -164.0, 12.5], [124.96, 7.55, 3.82, 12.5],
  [129.61, 7.55, 77.29, 12.5], [-117.7, 7.55, 121.04, 12.5], [73.86, 7.55, -131.26, 12.5],
  [95.15, 7.55, 190.93, 12.5], [-51.0, 7.55, -67.38, 12.5], [-90.86, 7.55, 41.01, 12.5],
  [87.23, 7.55, 83.82, 12.5], [-32.99, 7.55, 149.52, 12.5], [119.29, 7.55, -120.0, 12.5],
  [119.27, 7.55, -79.51, 12.5], [0.37, 7.55, -156.58, 12.5], [26.86, 7.55, -147.5, 12.5],
  [53.35, 7.55, -138.43, 12.5], [103.78, 7.55, -122.93, 12.5], [-112.63, 7.55, 107.02, 12.5],
  [-103.82, 7.55, 82.55, 12.5], [-95.02, 7.55, 58.09, 12.5], [-82.69, 7.55, 24.24, 12.5],
  [-73.71, 7.55, -0.16, 12.5], [-64.74, 7.55, -24.56, 12.5], [-55.77, 7.55, -48.97, 12.5],
  [-43.59, 7.55, -82.8, 12.5], [-34.92, 7.55, -107.31, 12.5], [-26.26, 7.55, -131.82, 12.5],
  [39.65, 7.55, 79.89, 11.5], [63.56, 7.55, 81.86, 11.5],
  [73.77, 7.03, -118.88, 9.5], [78.28, 9.34, -119.15, 13.5],
  [75.13, 7.03, -94.94, 9.5], [79.64, 9.34, -95.19, 13.5],
  [76.47, 7.03, -70.98, 9.5], [80.98, 9.34, -71.23, 13.5],
  [77.8, 7.03, -47.02, 9.5], [82.32, 9.34, -47.27, 13.5],
  [79.14, 7.03, -23.05, 9.5], [83.65, 9.34, -23.3, 13.5],
  [80.48, 7.03, 0.91, 9.5], [84.99, 9.34, 0.66, 13.5],
  [81.82, 7.03, 24.87, 9.5], [86.33, 9.34, 24.62, 13.5],
  [83.15, 7.03, 48.84, 9.5], [87.67, 9.34, 48.58, 13.5],
  [84.49, 7.03, 72.8, 9.5], [89.0, 9.34, 72.55, 13.5],
  [86.12, 7.03, 101.77, 9.5], [90.64, 9.34, 101.51, 13.5],
  [87.54, 7.03, 125.73, 9.5], [92.05, 9.34, 125.47, 13.5],
  [88.95, 7.03, 149.69, 9.5], [93.46, 9.34, 149.42, 13.5],
  [90.37, 7.03, 173.65, 9.5], [94.88, 9.34, 173.38, 13.5],
];

function createRadialGlowTexture(innerRgba, midRgba, outerRgba) {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 2, 64, 64, 62);
  g.addColorStop(0.0, innerRgba);
  g.addColorStop(0.38, midRgba);
  g.addColorStop(1.0, outerRgba);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const streetLampGlowGroup = new THREE.Group();
streetLampGlowGroup.name = 'NoCollide_StreetLampGlows';
streetLampGlowGroup.visible = false;
{
  const poolTex = createRadialGlowTexture(
    'rgba(255, 232, 180, 0.34)',
    'rgba(255, 206, 130, 0.14)',
    'rgba(255, 190, 110, 0.0)'
  );
  const haloTex = createRadialGlowTexture(
    'rgba(255, 248, 224, 0.88)',
    'rgba(255, 222, 155, 0.28)',
    'rgba(255, 200, 120, 0.0)'
  );
  const poolGeo = new THREE.PlaneGeometry(1, 1);
  const poolMat = new THREE.MeshBasicMaterial({
    map: poolTex,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  });
  const haloGeo = new THREE.PlaneGeometry(1, 1);
  const haloMat = new THREE.MeshBasicMaterial({
    map: haloTex,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
  });
  const poolInst = new THREE.InstancedMesh(poolGeo, poolMat, STREET_LAMP_BULBS.length);
  const haloInst = new THREE.InstancedMesh(haloGeo, haloMat, STREET_LAMP_BULBS.length);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < STREET_LAMP_BULBS.length; i++) {
    const [lx, ly, lz, radius] = STREET_LAMP_BULBS[i];
    dummy.position.set(lx, 0.22, lz);
    dummy.rotation.set(-Math.PI / 2, 0, 0);
    dummy.scale.set(radius * 2, radius * 2, 1);
    dummy.updateMatrix();
    poolInst.setMatrixAt(i, dummy.matrix);

    dummy.position.set(lx, ly - 0.12, lz);
    dummy.rotation.set(-Math.PI / 2, 0, 0);
    dummy.scale.set(3.4, 3.4, 1);
    dummy.updateMatrix();
    haloInst.setMatrixAt(i, dummy.matrix);
  }
  poolInst.instanceMatrix.needsUpdate = true;
  haloInst.instanceMatrix.needsUpdate = true;
  streetLampGlowGroup.add(poolInst);
  streetLampGlowGroup.add(haloInst);
  scene.add(streetLampGlowGroup);
}

// Sistema de chuva 3D ao redor da câmera (modo Chuva)
const RAIN_COUNT = 1600;
const RAIN_AREA = 54;
const RAIN_HEIGHT = 28;
const rainOffsets = new Float32Array(RAIN_COUNT * 3);
for (let i = 0; i < RAIN_COUNT; i++) {
  rainOffsets[i * 3] = (Math.random() - 0.5) * RAIN_AREA;
  rainOffsets[i * 3 + 1] = Math.random() * RAIN_HEIGHT;
  rainOffsets[i * 3 + 2] = (Math.random() - 0.5) * RAIN_AREA;
}
const rainPositions = new Float32Array(RAIN_COUNT * 6);
const rainGeo = new THREE.BufferGeometry();
rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPositions, 3));
const rainMat = new THREE.LineBasicMaterial({
  color: 0xdbeafe,
  transparent: true,
  opacity: 0.40,
  depthWrite: false,
});
const rainLines = new THREE.LineSegments(rainGeo, rainMat);
rainLines.name = 'NoCollide_RainSystem';
rainLines.frustumCulled = false;
rainLines.visible = false;
scene.add(rainLines);

const rainRoofCache = new Map();
const rainRaycaster = new THREE.Raycaster();
rainRaycaster.firstHitOnly = true;
const rainRayOrigin = new THREE.Vector3();
const RAIN_NON_ROOF_MATERIALS = new Set([
  'Mat_Tree_Foliage',
  'Mat_Tree_FoliageDark',
  'Mat_Chainlink_Mesh',
  'Mat_Goal_Net',
]);

function getRainStopY(wx, wz, rayBudgetRef) {
  if (!modelLoaded || colliderMeshes.length === 0) return -999;
  const gx = Math.round(wx);
  const gz = Math.round(wz);
  const key = (gx + 1024) * 2048 + (gz + 1024);
  const cached = rainRoofCache.get(key);
  if (cached !== undefined) return cached;
  if (rayBudgetRef.remaining <= 0) return 999; // Aguarda próximo frame antes de desenhar fora do cache
  rayBudgetRef.remaining--;

  const startY = Math.max(46, (stadiumBounds.max.y || 38) + 6);
  rainRayOrigin.set(gx, startY, gz);
  rainRaycaster.set(rainRayOrigin, downDir);
  rainRaycaster.near = 0;
  rainRaycaster.far = startY + 12;

  let highestY = -5;
  for (let i = 0; i < colliderMeshes.length; i++) {
    const mesh = colliderMeshes[i];
    const box = mesh.userData.worldBox;
    if (box && (gx < box.min.x || gx > box.max.x || gz < box.min.z || gz > box.max.z)) {
      continue;
    }
    const matName = Array.isArray(mesh.material) ? mesh.material[0]?.name : mesh.material?.name;
    if (RAIN_NON_ROOF_MATERIALS.has(matName)) continue;
    const hits = rainRaycaster.intersectObject(mesh, false);
    if (hits.length > 0 && hits[0].point.y > highestY) {
      highestY = hits[0].point.y;
    }
  }
  rainRoofCache.set(key, highestY);
  return highestY;
}

function updateRainSystem(dt) {
  if (!rainLines.visible) return;
  const cx = camera.position.x;
  const cy = camera.position.y;
  const cz = camera.position.z;
  const fallY = dt * 24.0;
  const windX = dt * -2.8;
  const windZ = dt * -1.4;
  const halfArea = RAIN_AREA * 0.5;
  const posAttr = rainGeo.getAttribute('position');
  const arr = posAttr.array;
  const rayBudgetRef = { remaining: rainRoofCache.size === 0 ? 520 : 140 };

  for (let i = 0; i < RAIN_COUNT; i++) {
    const i3 = i * 3;
    let ox = rainOffsets[i3] + windX;
    if (ox < -halfArea) ox += RAIN_AREA;
    else if (ox > halfArea) ox -= RAIN_AREA;
    let oy = rainOffsets[i3 + 1] - fallY;
    if (oy < 0) oy += RAIN_HEIGHT;
    let oz = rainOffsets[i3 + 2] + windZ;
    if (oz < -halfArea) oz += RAIN_AREA;
    else if (oz > halfArea) oz -= RAIN_AREA;

    rainOffsets[i3] = ox;
    rainOffsets[i3 + 1] = oy;
    rainOffsets[i3 + 2] = oz;

    const wx = cx + ox;
    const wy = cy - 6.0 + oy;
    const wz = cz + oz;
    const i6 = i * 6;
    const stopY = getRainStopY(wx, wz, rayBudgetRef);
    if (wy < stopY + 0.14) {
      // Oculta gota sob tetos, arquibancadas cobertas, marquises ou interiores fechados
      arr[i6] = 0;
      arr[i6 + 1] = -999;
      arr[i6 + 2] = 0;
      arr[i6 + 3] = 0;
      arr[i6 + 4] = -999;
      arr[i6 + 5] = 0;
    } else {
      arr[i6] = wx;
      arr[i6 + 1] = wy;
      arr[i6 + 2] = wz;
      arr[i6 + 3] = wx - 0.11;
      arr[i6 + 4] = wy + 0.88;
      arr[i6 + 5] = wz - 0.05;
    }
  }
  posAttr.needsUpdate = true;
}

// Presets de clima / tempo (apenas 3 modos configuráveis)
const TIME_PRESETS = [
  {
    name: 'Dia Ensolarado',
    topColor: 0x1d4ed8,
    horizonColor: 0xbfdbfe,
    bottomColor: 0x334155,
    sunDir: new THREE.Vector3(0.42, 0.82, -0.38).normalize(),
    sunColor: 0xfff8dc,
    sunLightColor: 0xfff6e5,
    sunIntensity: 2.75,
    hemiSky: 0xdbeafe,
    hemiGround: 0x3b4d38,
    hemiIntensity: 1.15,
    fillIntensity: 0.60,
    floodIntensity: 0,
    streetIntensity: 0,
    lampEmissive: 0.25,
    rainIntensity: 0,
    fogColor: 0xcbdcf5,
    fogDensity: 0.00065,
    waterDeep: 0x0a4959,
    waterShallow: 0x168a98,
    exposure: 1.0,
    envIntensity: 0.68,
    cloudColor: 0xffffff,
    cloudDensity: 0.36,
    starIntensity: 0.0,
  },
  {
    name: 'Chuva',
    topColor: 0x3f4c5e,
    horizonColor: 0x8a99a8,
    bottomColor: 0x334155,
    sunDir: new THREE.Vector3(0.26, 0.65, -0.40).normalize(),
    sunColor: 0xcbd5e1,
    sunLightColor: 0xd8e2ed,
    sunIntensity: 0.72,
    hemiSky: 0xcbd5e1,
    hemiGround: 0x38424a,
    hemiIntensity: 1.32,
    fillIntensity: 0.68,
    floodIntensity: 0,
    streetIntensity: 0,
    lampEmissive: 0.95,
    rainIntensity: 1.0,
    fogColor: 0x8594a3,
    fogDensity: 0.0021,
    waterDeep: 0x0b2e38,
    waterShallow: 0x174d5a,
    exposure: 0.98,
    envIntensity: 0.82,
    cloudColor: 0x9aa6b2,
    cloudDensity: 0.95,
    starIntensity: 0.0,
  },
  {
    name: 'Noite',
    topColor: 0x030712,
    horizonColor: 0x0c182e,
    bottomColor: 0x050912,
    sunDir: new THREE.Vector3(-0.5, 0.55, 0.66).normalize(),
    sunColor: 0x9fb4d1,
    sunLightColor: 0x6f8ec4,
    sunIntensity: 0.36,
    hemiSky: 0x31466b,
    hemiGround: 0x181f26,
    hemiIntensity: 0.52,
    fillIntensity: 0.28,
    floodIntensity: 55,
    pitchNightIntensity: 68,
    streetIntensity: 44,
    lampEmissive: 2.6,
    rainIntensity: 0,
    fogColor: 0x070d1a,
    fogDensity: 0.00045,
    waterDeep: 0x04121b,
    waterShallow: 0x0a2b3a,
    exposure: 1.02,
    envIntensity: 0.34,
    cloudColor: 0x18243b,
    cloudDensity: 0.22,
    starIntensity: 1.0,
  },
];

let currentPresetIndex = 0;
let isPlayerSubmerged = false;

function applySceneFog(submerged) {
  isPlayerSubmerged = Boolean(submerged);
  const p = TIME_PRESETS[currentPresetIndex];
  if (isPlayerSubmerged) {
    scene.fog = new THREE.FogExp2(0x0b4a59, 0.09);
  } else {
    scene.fog = new THREE.FogExp2(p.fogColor, p.fogDensity);
  }
}

function applyTimePreset(index, notify = false) {
  currentPresetIndex = (index + TIME_PRESETS.length) % TIME_PRESETS.length;
  const p = TIME_PRESETS[currentPresetIndex];

  skyUniforms.topColor.value.setHex(p.topColor);
  skyUniforms.horizonColor.value.setHex(p.horizonColor);
  skyUniforms.bottomColor.value.setHex(p.bottomColor);
  skyUniforms.sunDirection.value.copy(p.sunDir);
  skyUniforms.sunColor.value.setHex(p.sunColor);
  skyUniforms.cloudColor.value.setHex(p.cloudColor ?? p.sunColor);
  skyUniforms.cloudDensity.value = p.cloudDensity ?? 0.35;
  skyUniforms.starIntensity.value = p.starIntensity ?? 0.0;

  updateSkyEnvironment(p);

  waterUniforms.uSunDir.value.copy(p.sunDir);
  waterUniforms.uSunColor.value.setHex(p.sunColor);
  waterUniforms.uSkyColor.value.setHex(p.horizonColor);
  waterUniforms.uDeepColor.value.setHex(p.waterDeep);
  waterUniforms.uShallowColor.value.setHex(p.waterShallow);
  waterUniforms.uFogColor.value.setHex(p.fogColor);
  waterUniforms.uFogDensity.value = p.fogDensity;

  if (csm) {
    csm.lightDirection.copy(p.sunDir).negate().normalize();
    for (const l of csm.lights) {
      l.color.setHex(p.sunLightColor);
      l.intensity = p.sunIntensity;
    }
  }

  hemiLight.color.setHex(p.hemiSky);
  hemiLight.groundColor.setHex(p.hemiGround);
  hemiLight.intensity = p.hemiIntensity;

  fillLight.intensity = p.fillIntensity;

  const isNight = p.floodIntensity > 0;
  for (const fl of floodLights) {
    fl.intensity = p.floodIntensity;
  }
  pitchNightLight.intensity = p.pitchNightIntensity ?? 0;
  for (const sl of streetLights) {
    sl.intensity = p.streetIntensity ?? 0;
  }
  streetLampGlowGroup.visible = isNight;
  rainLines.visible = (p.rainIntensity ?? 0) > 0;
  if (floodlightBeams) {
    floodlightBeams.visible = isNight;
  }
  if (scoreboardBulbMat) {
    scoreboardBulbMat.emissive.setHex(isNight ? 0xffd27d : 0x000000);
    scoreboardBulbMat.emissiveIntensity = isNight ? 0.95 : 0.0;
  }
  if (lampGlowMat) {
    lampGlowMat.emissiveIntensity = p.lampEmissive ?? 0.5;
  }

  applySceneFog(isPlayerSubmerged);
  renderer.toneMappingExposure = p.exposure;
  skyUniforms.uDirectExposure.value = p.exposure;
  waterUniforms.uDirectExposure.value = p.exposure;
  scene.environmentIntensity = p.envIntensity;
  if (bloomPass) {
    bloomPass.enabled = p.floodIntensity > 0 || (p.starIntensity ?? 0) > 0;
  }
  markShadowsDirty();

  timeIndicator.textContent = `Clima: ${p.name}`;
  document.querySelectorAll('.weather-btn').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.getAttribute('data-weather')) === currentPresetIndex);
  });
  if (notify) showToast(`Clima alterado: ${p.name}`);
}

// Estado do cenário, colisores e culling espacial/distância
const colliderMeshes = [];
const renderVisibilityItems = [];
const stadiumBounds = new THREE.Box3();
const stadiumSize = new THREE.Vector3();
const stadiumCenter = new THREE.Vector3();
let modelLoaded = false;
const stadiumMaterials = new Set();

let shadowsDirty = true;
let shadowFramesElapsed = 0;
const lastShadowCamPos = new THREE.Vector3(1e9, 1e9, 1e9);
const lastShadowCamQuat = new THREE.Quaternion();
const lastCullCamPos = new THREE.Vector3(1e9, 1e9, 1e9);
const _cullTmpBox = new THREE.Box3();
const _cullTmpSphere = new THREE.Sphere();
const _cullTmpVec = new THREE.Vector3();

let composer = null;
let composerTarget = null;
let depthAoPass = null;
let bloomPass = null;
let fxaaPass = null;

function markShadowsDirty() {
  shadowsDirty = true;
}

applyTimePreset(0, false);

const DOUBLE_SIDE_MATERIALS = new Set([
  'Mat_Chainlink_Mesh',
  'Mat_Goal_Net',
  'Mat_Balcony_Glass',
  'Mat_Pitch_Win_Glass',
  'Mat_SalaoHonra_Glass',
  'Mat_CornerFlag',
  'Mat_Tree_Foliage',
  'Mat_Tree_FoliageDark',
  'Mat_Metal_Roof',
  'Mat_Roof_MetalDark',
  'Mat_Roof_Terracotta',
  'Mat_Rust_Lattice',
  'Mat_Steel_Dark',
  'Mat_Shutter_White',
  'Mat_GEB_Crest',
]);

const NO_SHADOW_CASTER_MATERIALS = new Set([
  'Mat_Urban_Ground',
  'Mat_Outer_Ground',
  'Mat_Asphalt',
  'Mat_Road_White',
  'Mat_Road_Yellow',
  'Mat_Sidewalk',
  'Mat_Pitch_Apron_Green',
  'Mat_Checker_Paver',
  'Mat_Cobblestone',
  'Mat_Ciclovia_Red',
  'Mat_Pitch_Turf',
  'Mat_Dirt_Lot',
  'Mat_Canal_Water',
  'Mat_Chainlink_Mesh',
  'Mat_Balcony_Glass',
  'Mat_Pitch_Win_Glass',
  'Mat_SalaoHonra_Glass',
  'Mat_CornerFlag',
  'Mat_Scoreboard_Socket',
  'Mat_Scoreboard_Bulb',
]);

const DETAIL_PROP_MATERIALS = new Set([
  'Mat_Tree_Foliage',
  'Mat_Tree_FoliageDark',
  'Mat_Tree_Trunk',
  'Mat_Tire_Black',
  'Mat_Car_Blue',
  'Mat_Car_Dark',
  'Mat_Car_Grey',
  'Mat_Car_Silver',
  'Mat_Skin_Dark',
  'Mat_Skin_Light',
  'Mat_Skin_Med',
  'Mat_Scoreboard_Socket',
  'Mat_Scoreboard_Bulb',
  'Mat_Road_White',
  'Mat_Road_Yellow',
  'Mat_CornerFlag',
  'Mat_Lamp_Glow',
]);

const QUALITY_PRESETS = {
  low: {
    label: 'Baixa',
    pixelRatioMax: 1.0,
    shadowMapSize: 1024,
    csmCascades: 2,
    csmMaxFar: 115,
    texSize: 256,
    anisotropy: 2,
    useComposer: false,
    composerSamples: 0,
    useAO: false,
    aoScale: 0.4,
    aoSamples: 4,
    pdSamples: 4,
    pdRings: 1,
    useBloom: false,
    farShadowDist: 75,
    propMaxDist: 145,
    shadowUpdateInterval: 4,
    chairMaxDistSq: 5625,
    chairLod0DistSq: 169,
  },
  medium: {
    label: 'Média',
    pixelRatioMax: 1.0,
    shadowMapSize: 1024,
    csmCascades: 2,
    csmMaxFar: 155,
    texSize: 512,
    anisotropy: 4,
    useComposer: true,
    composerSamples: 0,
    useAO: false,
    useFXAA: true,
    useBloom: true,
    farShadowDist: 105,
    propMaxDist: 205,
    shadowUpdateInterval: 3,
    chairMaxDistSq: 11025,
    chairLod0DistSq: 256,
  },
  high: {
    label: 'Alta',
    pixelRatioMax: 1.0,
    shadowMapSize: 1536,
    csmCascades: 2,
    csmMaxFar: 185,
    texSize: 512,
    anisotropy: 8,
    useComposer: true,
    composerSamples: 0,
    useAO: true,
    useFXAA: true,
    useBloom: true,
    farShadowDist: 130,
    propMaxDist: 260,
    shadowUpdateInterval: 3,
    chairMaxDistSq: 15625,
    chairLod0DistSq: 400,
  },
};

const defaultQualityKey =
  window.matchMedia('(pointer: coarse)').matches || /Android|iPhone|iPad|iPod/i.test(navigator.userAgent)
    ? 'low'
    : 'medium';
let currentQualityKey = localStorage.getItem('estadio_quality_preset') || defaultQualityKey;
if (!QUALITY_PRESETS[currentQualityKey]) currentQualityKey = defaultQualityKey;

function createDepthAOPass(cam) {
  const pass = new ShaderPass({
    uniforms: {
      tDiffuse: { value: null },
      tDepth: { value: null },
      uInvProj: { value: new THREE.Matrix4() },
      uTexelSize: { value: new THREE.Vector2(1 / 1280, 1 / 720) },
      uAoStrength: { value: 0.95 },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D tDiffuse;
      uniform sampler2D tDepth;
      uniform mat4 uInvProj;
      uniform vec2 uTexelSize;
      uniform float uAoStrength;
      varying vec2 vUv;

      vec3 getViewPos(vec2 uv, float depth) {
        vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
        vec4 vp = uInvProj * ndc;
        return vp.xyz / vp.w;
      }

      float igNoise(vec2 p) {
        return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
      }

      void main() {
        vec4 base = texture2D(tDiffuse, vUv);
        float d = texture2D(tDepth, vUv).r;
        if (d >= 0.9999) {
          gl_FragColor = base;
          return;
        }

        vec3 pos = getViewPos(vUv, d);
        vec3 N = normalize(cross(dFdx(pos), dFdy(pos)));
        float dist = -pos.z;
        float distFade = 1.0 - smoothstep(45.0, 105.0, dist);
        if (distFade <= 0.01) {
          gl_FragColor = base;
          return;
        }

        float angle = igNoise(gl_FragCoord.xy) * 6.2831853;
        float ca = cos(angle);
        float sa = sin(angle);
        mat2 rot = mat2(ca, -sa, sa, ca);

        float pxRadius = clamp(320.0 / max(dist, 1.5), 3.0, 20.0);
        float viewRadius = clamp(dist * 0.032, 0.35, 1.25);

        const vec2 taps[8] = vec2[8](
          vec2(0.32, 0.14), vec2(-0.24, 0.36), vec2(-0.46, -0.18), vec2(0.16, -0.52),
          vec2(0.76, -0.22), vec2(0.38, 0.78), vec2(-0.74, 0.56), vec2(-0.62, -0.74)
        );

        float occ = 0.0;
        for (int i = 0; i < 8; i++) {
          vec2 dir2 = rot * taps[i];
          vec2 suv = clamp(vUv + dir2 * pxRadius * uTexelSize, vec2(0.001), vec2(0.999));
          float sd = texture2D(tDepth, suv).r;
          if (sd < 0.9999) {
            vec3 spos = getViewPos(suv, sd);
            vec3 v = spos - pos;
            float vLen = length(v);
            if (vLen > 0.01 && vLen < viewRadius * 1.45) {
              float ndotv = max(dot(N, v / vLen) - 0.14, 0.0);
              float rangeCheck = smoothstep(viewRadius * 1.45, viewRadius * 0.25, vLen);
              occ += ndotv * rangeCheck;
            }
          }
        }

        float ao = 1.0 - clamp((occ / 8.0) * uAoStrength * distFade, 0.0, 0.48);
        gl_FragColor = vec4(base.rgb * ao, base.a);
      }
    `,
  });

  const baseRender = pass.render.bind(pass);
  pass.render = (r, writeBuffer, readBuffer, deltaTime, maskActive) => {
    pass.uniforms.tDepth.value = readBuffer.depthTexture;
    pass.uniforms.uInvProj.value.copy(cam.projectionMatrixInverse);
    pass.uniforms.uTexelSize.value.set(1 / Math.max(1, readBuffer.width), 1 / Math.max(1, readBuffer.height));
    baseRender(r, writeBuffer, readBuffer, deltaTime, maskActive);
  };
  return pass;
}

function disposeComposer() {
  if (depthAoPass) {
    depthAoPass.dispose();
    depthAoPass = null;
  }
  if (bloomPass) {
    bloomPass.dispose();
    bloomPass = null;
  }
  if (fxaaPass) {
    fxaaPass.dispose();
    fxaaPass = null;
  }
  if (composerTarget) {
    composerTarget.dispose();
    composerTarget = null;
  }
  if (composer) {
    composer.dispose();
    composer = null;
  }
}

function rebuildPostProcessing() {
  disposeComposer();
  const q = QUALITY_PRESETS[currentQualityKey];
  const pixelRatio = Math.min(window.devicePixelRatio || 1, q.pixelRatioMax);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(window.innerWidth, window.innerHeight);

  const directOutput = q.useComposer ? 0.0 : 1.0;
  skyUniforms.uDirectOutput.value = directOutput;
  waterUniforms.uDirectOutput.value = directOutput;

  if (!q.useComposer) return;

  const w = window.innerWidth;
  const h = window.innerHeight;
  const maxSamples = renderer.capabilities.maxSamples || 0;
  const samples = q.useAO ? 0 : Math.min(q.composerSamples ?? 2, maxSamples);
  composerTarget = new THREE.WebGLRenderTarget(w, h, {
    type: THREE.HalfFloatType,
    samples,
    depthTexture: q.useAO ? new THREE.DepthTexture(w, h, THREE.UnsignedIntType) : null,
  });

  composer = new EffectComposer(renderer, composerTarget);
  composer.setPixelRatio(pixelRatio);
  composer.setSize(w, h);
  composer.addPass(new RenderPass(scene, camera));

  if (q.useAO) {
    depthAoPass = createDepthAOPass(camera);
    composer.addPass(depthAoPass);
  }

  if (q.useBloom) {
    const p = TIME_PRESETS[currentPresetIndex];
    bloomPass = new UnrealBloomPass(new THREE.Vector2(w, h), 0.22, 0.45, 1.15);
    bloomPass.enabled = p.floodIntensity > 0 || (p.starIntensity ?? 0) > 0;
    composer.addPass(bloomPass);
  }

  composer.addPass(new OutputPass());

  if (q.useFXAA) {
    fxaaPass = new ShaderPass(FXAAShader);
    fxaaPass.material.uniforms.resolution.value.set(
      1 / Math.max(1, w * pixelRatio),
      1 / Math.max(1, h * pixelRatio)
    );
    composer.addPass(fxaaPass);
  }
}

function rebuildCSM() {
  const q = QUALITY_PRESETS[currentQualityKey];
  const p = TIME_PRESETS[currentPresetIndex];
  const maxTex = renderer.capabilities.maxTextureSize || 2048;
  const shadowSize = Math.min(q.shadowMapSize, maxTex);

  if (csm && csm.cascades === q.csmCascades) {
    if (csm.shadowMapSize !== shadowSize) {
      csm.shadowMapSize = shadowSize;
      for (const l of csm.lights) {
        l.shadow.mapSize.set(shadowSize, shadowSize);
        if (l.shadow.map) {
          l.shadow.map.dispose();
          l.shadow.map = null;
        }
      }
    }
    csm.maxFar = q.csmMaxFar;
    csm.updateFrustums();
    return;
  }

  if (csm) {
    for (const l of csm.lights) {
      if (l.shadow.map) {
        l.shadow.map.dispose();
        l.shadow.map = null;
      }
    }
    csm.remove();
    csm.dispose();
    csm = null;
  }

  csm = new CSM({
    maxFar: q.csmMaxFar,
    cascades: q.csmCascades,
    mode: 'practical',
    parent: scene,
    shadowMapSize: shadowSize,
    shadowBias: -0.00015,
    lightDirection: p.sunDir.clone().negate().normalize(),
    lightIntensity: p.sunIntensity,
    lightNear: 1,
    lightFar: 600,
    lightMargin: 160,
    camera,
  });
  csm.fade = true;
  csm.updateFrustums();
  for (const l of csm.lights) {
    l.color.setHex(p.sunLightColor);
    l.intensity = p.sunIntensity;
    l.shadow.normalBias = 0.028;
  }
  for (const mat of allCsmMaterials) {
    mat.dispose();
    applyCSMAndWindToMaterial(mat);
  }
}

function applyQualityPreset(key, notify = false) {
  if (!QUALITY_PRESETS[key]) return;
  currentQualityKey = key;
  localStorage.setItem('estadio_quality_preset', key);
  const q = QUALITY_PRESETS[key];

  document.querySelectorAll('.quality-btn, .hud-quality-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.getAttribute('data-quality') === key);
  });

  rebuildCSM();
  rebuildPostProcessing();

  if (modelLoaded) {
    if (stadiumMaterials.size > 0) {
      applyProceduralPBRMaterials(stadiumMaterials, q.texSize, Math.min(maxAnisotropy, q.anisotropy));
    }
    if (pavChairState.loaded) {
      pavChairState.needsForceUpdate = true;
    }
    updateSceneDistanceCulling(true);
  }
  markShadowsDirty();
  if (notify) {
    showToast(`Qualidade gráfica: ${q.label}`);
  }
}

document.querySelectorAll('.quality-btn, .hud-quality-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    applyQualityPreset(btn.getAttribute('data-quality'), true);
  });
});
applyQualityPreset(currentQualityKey, false);

// Estado do jogador
const FLOODLIGHT_LADDERS = [
  { id: 'Floodlight_NE', label: 'Torre de Refletores NE', xStad: -24.0, yStad: 57.5, height: 30.0 },
  { id: 'Floodlight_SE', label: 'Torre de Refletores SE', xStad: 30.0, yStad: 57.5, height: 30.0 },
].map((spec) => {
  const deckTopY = spec.height - 0.45 + 0.04;
  return {
    ...spec,
    deckTopY,
    ladderWorld: stadiumToWorld(spec.xStad, spec.yStad + 0.54, 0),
    climbPosXZ: stadiumToWorld(spec.xStad, spec.yStad + 1.06, 0),
    topStandPos: stadiumToWorld(spec.xStad, spec.yStad + 1.75, deckTopY),
    baseExitPos: stadiumToWorld(spec.xStad, spec.yStad + 1.45, 0),
    poleFacingDir: stadiumToWorld(0, -1, 0).normalize(),
  };
});
let nearLadder = null;

function startClimbingLadder(ladder, fromTop) {
  player.flyMode = false;
  player.activeLadder = ladder;
  player.velocity.set(0, 0, 0);
  player.onGround = false;
  player.stepClimbTimer = 0;
  player.visualStepOffset = 0;
  player.position.x = ladder.climbPosXZ.x;
  player.position.z = ladder.climbPosXZ.z;
  player.position.y = fromTop ? ladder.deckTopY - 0.16 : Math.max(0.14, player.position.y);
  updateModeUI();
  updateDoorPrompt();
  showToast('Escada do refletor: W/↑ sobe • S/↓ desce (Shift: rápido)');
}

function updateLadderProximity() {
  let found = null;
  if (isPlaying && !player.flyMode && !player.activeLadder && !player.inWater) {
    let bestD = Infinity;
    for (let i = 0; i < FLOODLIGHT_LADDERS.length; i++) {
      const lad = FLOODLIGHT_LADDERS[i];
      const dXZ = Math.hypot(player.position.x - lad.climbPosXZ.x, player.position.z - lad.climbPosXZ.z);
      const nearBase = player.position.y < 2.2 && dXZ < 1.95;
      const nearTop = Math.abs(player.position.y - lad.deckTopY) < 1.25 && dXZ < 1.65;
      if ((nearBase || nearTop) && dXZ < bestD) {
        bestD = dXZ;
        found = { ladder: lad, fromTop: nearTop };
      }
    }
  }
  const changed =
    Boolean(found) !== Boolean(nearLadder) ||
    (found && nearLadder && (found.ladder !== nearLadder.ladder || found.fromTop !== nearLadder.fromTop));
  nearLadder = found;
  if (changed && !activeDoor && !player.activeLadder) {
    updateDoorPrompt();
  }
}

const player = {
  // Base da cápsula (pés)
  position: new THREE.Vector3(0, 5, 0),
  velocity: new THREE.Vector3(0, 0, 0),
  yaw: 0,
  pitch: 0,
  targetYaw: 0,
  targetPitch: 0,
  onGround: false,
  flyMode: false,
  activeLadder: null,
  thirdPerson: localStorage.getItem('estadio_camera_view') === 'third',
  avatarYaw: 0,
  avatarAnimTime: 0,
  cameraBoomDist: THIRD_PERSON_DEFAULT_DIST,
  targetBoomDist: THIRD_PERSON_DEFAULT_DIST,
  inWater: false,
  submerged: false,
  eyeHeight: EYE_HEIGHT,
  bobTimer: 0,
  stepAccum: 0,
  swimStrokeAccum: 0,
  waterRipple: 0,
  swimHintShown: false,
  visualStepOffset: 0,
  stepClimbY: 0,
  stepClimbTimer: 0,
};

let playerAvatar = null;

function createPlayerAvatar() {
  if (playerAvatar) return playerAvatar;

  const makeMat = (color, roughness = 0.72, metalness = 0.04) => {
    const mat = new THREE.MeshStandardMaterial({ color, roughness, metalness });
    registerLitMaterial(mat);
    return mat;
  };

  const matJerseyRed = makeMat(0xc81e1e, 0.76, 0.03);
  const matBandBlack = makeMat(0x14171f, 0.72, 0.05);
  const matShorts = makeMat(0x111827, 0.78, 0.04);
  const matSkin = makeMat(0xe2b08d, 0.68, 0.02);
  const matHair = makeMat(0x1e2026, 0.85, 0.02);
  const matWhite = makeMat(0xf1f5f9, 0.62, 0.04);
  const matShoe = makeMat(0x0f172a, 0.52, 0.12);
  const matEye = makeMat(0x0f172a, 0.3, 0.05);

  const root = new THREE.Group();
  root.name = 'Player_ThirdPerson_Avatar';
  root.visible = false;

  const hipGroup = new THREE.Group();
  hipGroup.position.set(0, 0.84, 0);
  root.add(hipGroup);

  const addPart = (parent, geo, mat, x, y, z) => {
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(x, y, z);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  };

  // Quadril e tronco (camisa Xavante vermelha com faixa horizontal preta)
  addPart(hipGroup, new THREE.BoxGeometry(0.40, 0.13, 0.22), matShorts, 0, 0.02, 0);
  addPart(hipGroup, new THREE.BoxGeometry(0.43, 0.47, 0.24), matJerseyRed, 0, 0.32, 0);
  addPart(hipGroup, new THREE.BoxGeometry(0.442, 0.115, 0.252), matBandBlack, 0, 0.33, 0);
  addPart(hipGroup, new THREE.BoxGeometry(0.20, 0.04, 0.18), matWhite, 0, 0.565, 0);
  addPart(hipGroup, new THREE.CylinderGeometry(0.062, 0.072, 0.09, 10), matSkin, 0, 0.59, 0);

  // Detalhe "10" estilizado nas costas (+Z) para leitura imediata em 3ª pessoa
  addPart(hipGroup, new THREE.BoxGeometry(0.032, 0.11, 0.012), matWhite, -0.048, 0.39, 0.126);
  addPart(hipGroup, new THREE.BoxGeometry(0.07, 0.11, 0.012), matWhite, 0.036, 0.39, 0.126);
  addPart(hipGroup, new THREE.BoxGeometry(0.026, 0.065, 0.014), matJerseyRed, 0.036, 0.39, 0.127);

  // Cabeça (orientação frontal = -Z)
  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.73, 0);
  hipGroup.add(headGroup);
  addPart(headGroup, new THREE.BoxGeometry(0.235, 0.255, 0.235), matSkin, 0, 0, 0);
  addPart(headGroup, new THREE.BoxGeometry(0.25, 0.085, 0.25), matHair, 0, 0.105, 0.008);
  addPart(headGroup, new THREE.BoxGeometry(0.246, 0.15, 0.06), matHair, 0, 0.04, 0.10);
  addPart(headGroup, new THREE.BoxGeometry(0.028, 0.028, 0.012), matEye, -0.052, 0.018, -0.118);
  addPart(headGroup, new THREE.BoxGeometry(0.028, 0.028, 0.012), matEye, 0.052, 0.018, -0.118);

  // Braços articulados nos ombros
  const buildArm = (sideSign) => {
    const pivot = new THREE.Group();
    pivot.position.set(sideSign * 0.285, 0.505, 0);
    hipGroup.add(pivot);
    addPart(pivot, new THREE.BoxGeometry(0.125, 0.20, 0.13), matJerseyRed, 0, -0.075, 0);
    addPart(pivot, new THREE.BoxGeometry(0.105, 0.32, 0.11), matSkin, 0, -0.32, 0);
    return pivot;
  };
  const leftArmPivot = buildArm(-1);
  const rightArmPivot = buildArm(1);

  // Pernas articuladas no quadril (calção, meião rubro-negro e chuteira apontando para -Z)
  const buildLeg = (sideSign) => {
    const pivot = new THREE.Group();
    pivot.position.set(sideSign * 0.108, 0, 0);
    hipGroup.add(pivot);
    addPart(pivot, new THREE.BoxGeometry(0.165, 0.36, 0.175), matShorts, 0, -0.18, 0);
    addPart(pivot, new THREE.BoxGeometry(0.125, 0.17, 0.135), matSkin, 0, -0.445, 0);
    addPart(pivot, new THREE.BoxGeometry(0.134, 0.21, 0.144), matJerseyRed, 0, -0.635, 0);
    addPart(pivot, new THREE.BoxGeometry(0.14, 0.04, 0.15), matBandBlack, 0, -0.545, 0);
    addPart(pivot, new THREE.BoxGeometry(0.146, 0.09, 0.24), matShoe, 0, -0.785, -0.03);
    addPart(pivot, new THREE.BoxGeometry(0.15, 0.024, 0.244), matWhite, 0, -0.822, -0.03);
    return pivot;
  };
  const leftLegPivot = buildLeg(-1);
  const rightLegPivot = buildLeg(1);

  scene.add(root);
  playerAvatar = {
    root,
    hipGroup,
    headGroup,
    leftArmPivot,
    rightArmPivot,
    leftLegPivot,
    rightLegPivot,
  };
  return playerAvatar;
}

function updateCameraViewUI() {
  const is3P = Boolean(player.thirdPerson);
  const mobile = isTouchViewport();
  if (crosshairEl) {
    crosshairEl.classList.toggle('hidden', is3P);
  }
  if (viewToggleBtn) {
    viewToggleBtn.textContent = is3P
      ? (mobile ? 'Visão: 3ª Pessoa' : 'Visão: 3ª Pessoa (V)')
      : (mobile ? 'Visão: 1ª Pessoa' : 'Visão: 1ª Pessoa (V)');
    viewToggleBtn.classList.toggle('active', is3P);
  }
  if (touchViewBtn) {
    touchViewBtn.textContent = is3P ? '1ª Pessoa' : '3ª Pessoa';
    touchViewBtn.classList.toggle('active', is3P);
  }
  document.querySelectorAll('.view-btn').forEach((btn) => {
    const view = btn.getAttribute('data-view');
    btn.classList.toggle('active', is3P ? view === 'third' : view === 'first');
  });
}

function setThirdPerson(enabled, notify = true) {
  player.thirdPerson = Boolean(enabled);
  localStorage.setItem('estadio_camera_view', player.thirdPerson ? 'third' : 'first');
  if (player.thirdPerson) {
    player.avatarYaw = player.yaw;
    player.cameraBoomDist = player.targetBoomDist;
    if (!playerAvatar && modelLoaded) {
      createPlayerAvatar();
    }
  } else if (playerAvatar) {
    playerAvatar.root.visible = false;
  }
  updateCameraViewUI();
  markShadowsDirty();
  if (notify) {
    const mobile = isTouchViewport();
    showToast(
      player.thirdPerson
        ? (mobile ? 'Visão em 3ª pessoa ativada' : 'Visão em 3ª pessoa ativada (Scroll ajusta zoom)')
        : 'Visão em 1ª pessoa ativada'
    );
  }
}

updateCameraViewUI();

const BASE_MOUSE_SENS = 0.0012;
let mouseSensMultiplier = Number(localStorage.getItem('estadio_mouse_sens')) || 0.75;
mouseSensMultiplier = THREE.MathUtils.clamp(mouseSensMultiplier, 0.25, 2.2);

function setMouseSensitivity(val, notify = false) {
  mouseSensMultiplier = THREE.MathUtils.clamp(Math.round(val * 20) / 20, 0.25, 2.2);
  localStorage.setItem('estadio_mouse_sens', String(mouseSensMultiplier));
  if (sensSlider) sensSlider.value = String(mouseSensMultiplier);
  if (sensValue) sensValue.textContent = `${mouseSensMultiplier.toFixed(2)}x`;
  if (notify) showToast(`Sensibilidade da câmera: ${mouseSensMultiplier.toFixed(2)}x`);
}
setMouseSensitivity(mouseSensMultiplier, false);

if (sensSlider) {
  sensSlider.addEventListener('input', () => {
    setMouseSensitivity(parseFloat(sensSlider.value), false);
  });
}

const keys = new Set();
let isPlaying = false;
let isPointerLocked = false;
let pointerLockWarmupUntil = 0;
let isDraggingLook = false;
let lookPointerId = null;
let lastPointerX = 0;
let lastPointerY = 0;
let soundEnabled = true;
let audioCtx = null;

// Estado dos controles táteis (joystick + botões mobile)
const touchInput = {
  joyPointerId: null,
  joyX: 0, // -1 (esquerda) .. +1 (direita)
  joyY: 0, // -1 (trás) .. +1 (frente)
  sprint: false,
  jump: false,
  descend: false,
};

function isTouchViewport() {
  return (
    window.matchMedia('(pointer: coarse)').matches ||
    window.innerWidth <= 900 ||
    'ontouchstart' in window ||
    navigator.maxTouchPoints > 0
  );
}

function isMobilePortraitBlocked() {
  const isMobileLike =
    window.matchMedia('(pointer: coarse)').matches ||
    Math.min(window.innerWidth, window.innerHeight) <= 600 ||
    'ontouchstart' in window ||
    navigator.maxTouchPoints > 0;
  return isMobileLike && window.innerHeight > window.innerWidth;
}

function updateOrientationGuard() {
  const blocked = isMobilePortraitBlocked();
  if (rotateScreen) {
    rotateScreen.classList.toggle('hidden', !blocked);
  }
  if (blocked) {
    touchInput.jump = false;
    touchInput.descend = false;
    resetJoystick();
  }
  updateTouchControlsVisibility();
}

function updateTouchControlsVisibility() {
  if (!touchControls) return;
  if (isPlaying && isTouchViewport() && !isMobilePortraitBlocked()) {
    touchControls.classList.remove('hidden');
  } else {
    touchControls.classList.add('hidden');
  }
}

// Toast temporário
let toastTimeout = null;
function showToast(message) {
  toastEl.textContent = message;
  toastEl.classList.remove('hidden');
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => {
    toastEl.classList.add('hidden');
  }, 2200);
}

// Som procedural suave de passos (Web Audio API)
function playFootstep(sprinting) {
  if (!soundEnabled) return;
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === 'suspended') {
      audioCtx.resume();
    }

    const now = audioCtx.currentTime;
    const duration = 0.08;
    const bufferSize = Math.floor(audioCtx.sampleRate * duration);
    const buffer = audioCtx.createBuffer(1, bufferSize, audioCtx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < bufferSize; i++) {
      const env = Math.pow(1 - i / bufferSize, 2.5);
      data[i] = (Math.random() * 2 - 1) * env;
    }

    const noise = audioCtx.createBufferSource();
    noise.buffer = buffer;

    const filter = audioCtx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(sprinting ? 260 + Math.random() * 80 : 180 + Math.random() * 60, now);
    filter.Q.setValueAtTime(1.4, now);

    const gain = audioCtx.createGain();
    gain.gain.setValueAtTime(sprinting ? 0.14 : 0.08, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + duration);

    noise.connect(filter);
    filter.connect(gain);
    gain.connect(audioCtx.destination);
    noise.start(now);
  } catch {
    // Ignora caso o navegador bloqueie áudio antes de interação
  }
}

function ensureAudioContext() {
  if (!soundEnabled) return null;
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === 'suspended') {
      audioCtx.resume();
    }
    return audioCtx;
  } catch {
    return null;
  }
}

// Som procedural de mergulho / splash ao entrar ou sair da água
function playWaterSplash(intensity = 1.0) {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    const duration = 0.42;
    const bufferSize = Math.floor(ctx.sampleRate * duration);
    const buffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < bufferSize; i++) {
      const t = i / bufferSize;
      const env = Math.sin(Math.min(1, t * 7) * Math.PI * 0.5) * Math.pow(1 - t, 1.8);
      data[i] = (Math.random() * 2 - 1) * env;
    }
    const noise = ctx.createBufferSource();
    noise.buffer = buffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(750, now);
    filter.frequency.exponentialRampToValueAtTime(240, now + duration);
    filter.Q.setValueAtTime(0.9, now);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.24 * intensity, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + duration);

    noise.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    noise.start(now);
  } catch {
    // ignora erro de áudio
  }
}

// Som procedural suave de braçada ao nadar
function playSwimStroke(sprinting = false) {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    const duration = sprinting ? 0.24 : 0.30;
    const bufferSize = Math.floor(ctx.sampleRate * duration);
    const buffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < bufferSize; i++) {
      const t = i / bufferSize;
      const env = Math.sin(t * Math.PI) * Math.pow(1 - t * 0.35, 1.5);
      data[i] = (Math.random() * 2 - 1) * env;
    }
    const noise = ctx.createBufferSource();
    noise.buffer = buffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(sprinting ? 480 : 340, now);
    filter.frequency.exponentialRampToValueAtTime(160, now + duration);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(sprinting ? 0.14 : 0.09, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + duration);

    noise.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    noise.start(now);
  } catch {
    // ignora erro de áudio
  }
}

// Som sutil de bolhas ao mergulhar abaixo da superfície
function playWaterBubble() {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    const baseFreq = 260 + Math.random() * 140;
    osc.frequency.setValueAtTime(baseFreq, now);
    osc.frequency.exponentialRampToValueAtTime(baseFreq * 2.1, now + 0.14);

    gain.gain.setValueAtTime(0.06, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.15);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.16);
  } catch {
    // ignora erro de áudio
  }
}

// Raycast vertical para encontrar altura exata do piso/arquibancada no modelo GLB
const downRaycaster = new THREE.Raycaster();
const downDir = new THREE.Vector3(0, -1, 0);

// Raycast dedicado de piso para impedir que jogador/câmera atravessem ou fiquem abaixo do solo
const groundRaycaster = new THREE.Raycaster();
groundRaycaster.near = 0;
groundRaycaster.far = 3.2;
groundRaycaster.firstHitOnly = false;
const groundRayOrigin = new THREE.Vector3();
const groundHits = [];

function getGroundFloorY(x, z, referenceY = 1.8, allowCanalBed = false) {
  const inCanal = isInsideCanalXZ(x, z, -0.12);
  const startY = inCanal && allowCanalBed ? Math.min(1.8, Math.max(WATER_SURFACE_Y + 0.65, referenceY + 0.6)) : 1.8;
  groundRayOrigin.set(x, startY, z);
  groundRaycaster.set(groundRayOrigin, downDir);
  groundHits.length = 0;

  for (let i = 0; i < colliderMeshes.length; i++) {
    const mesh = colliderMeshes[i];
    const box = mesh.userData.worldBox;
    if (
      box &&
      (x < box.min.x ||
        x > box.max.x ||
        z < box.min.z ||
        z > box.max.z ||
        box.min.y > startY ||
        box.max.y < CANAL_BED_Y - 0.2)
    ) {
      continue;
    }
    groundRaycaster.intersectObject(mesh, false, groundHits);
  }

  let bestY = -Infinity;
  const minAllowed = inCanal && allowCanalBed ? CANAL_BED_Y - 0.1 : -0.45;
  for (let i = 0; i < groundHits.length; i++) {
    const y = groundHits[i].point.y;
    // Ignora tetos/estruturas altas (> 1.2m); fora do canal ignora leito fundo (< -0.45m)
    if (y <= 1.2 && y >= minAllowed && y > bestY) {
      bestY = y;
    }
  }

  if (inCanal && allowCanalBed) {
    // Se houver ponte/passarela logo abaixo do jogador, mantém nela; senão permite entrar até o leito do canal
    if (bestY >= WATER_SURFACE_Y - 0.05 && referenceY >= bestY - 0.25) {
      return bestY;
    }
    return CANAL_BED_Y + 0.05;
  }

  return bestY > -Infinity ? bestY : 0;
}

const stepRaycaster = new THREE.Raycaster();
stepRaycaster.near = 0;
stepRaycaster.far = 0.9;
stepRaycaster.firstHitOnly = false;
const stepRayOrigin = new THREE.Vector3();
const stepHits = [];
const stepFaceNormal = new THREE.Vector3();

function findWalkableStepY(x, z, minY, maxY) {
  const startY = maxY + 0.08;
  stepRayOrigin.set(x, startY, z);
  stepRaycaster.set(stepRayOrigin, downDir);
  stepRaycaster.far = (startY - minY) + 0.14;
  stepHits.length = 0;

  for (let i = 0; i < colliderMeshes.length; i++) {
    const mesh = colliderMeshes[i];
    const box = mesh.userData.worldBox;
    if (
      box &&
      (x < box.min.x ||
        x > box.max.x ||
        z < box.min.z ||
        z > box.max.z ||
        box.min.y > startY ||
        box.max.y < minY - 0.05)
    ) {
      continue;
    }
    stepRaycaster.intersectObject(mesh, false, stepHits);
  }

  let bestY = null;
  for (let i = 0; i < stepHits.length; i++) {
    const h = stepHits[i];
    const hy = h.point.y;
    if (hy < minY || hy > maxY) continue;
    if (h.face) {
      stepFaceNormal.copy(h.face.normal).transformDirection(h.object.matrixWorld);
      if (stepFaceNormal.y < 0.65) continue;
    }
    if (bestY === null || hy > bestY) {
      bestY = hy;
    }
  }
  return bestY;
}

function probeStepSurfaceAhead(cx, cz, dirX, dirZ, minY, maxY) {
  let bestY = null;
  const offsets = [0.0, 0.22, 0.42];
  for (let i = 0; i < offsets.length; i++) {
    const d = offsets[i];
    const y = findWalkableStepY(cx + dirX * d, cz + dirZ * d, minY, maxY);
    if (y !== null && (bestY === null || y > bestY)) {
      bestY = y;
    }
  }
  return bestY;
}

function getSurfaceHeightAt(x, z, startY = stadiumBounds.max.y + 30) {
  downRaycaster.set(new THREE.Vector3(x, startY, z), downDir);
  downRaycaster.firstHitOnly = false;
  const hits = downRaycaster.intersectObjects(colliderMeshes, false);
  if (hits.length > 0) {
    // Escolhe o impacto mais alto abaixo de startY (ou o mais próximo do centro)
    return hits[0].point.y;
  }
  return stadiumBounds.min.y + 2;
}

// Para o centro do campo, pega o impacto mais baixo (o gramado, ignorando qualquer teto/estrutura acima)
function getPitchHeightAt(x, z) {
  downRaycaster.set(new THREE.Vector3(x, stadiumBounds.max.y + 30, z), downDir);
  downRaycaster.firstHitOnly = false;
  const hits = downRaycaster.intersectObjects(colliderMeshes, false);
  if (hits.length > 0) {
    // Se houver cobertura acima, o gramado é o impacto mais baixo acima da base do estádio
    const lowest = hits[hits.length - 1];
    // Se houver múltiplos hits, pega o primeiro hit acima do chão interno (normal apontando para cima)
    for (let i = hits.length - 1; i >= 0; i--) {
      if (hits[i].face && hits[i].face.normal.y > 0.35) {
        return hits[i].point.y;
      }
    }
    return lowest.point.y;
  }
  return 0;
}

function lookAtPoint(target) {
  const eyePos = new THREE.Vector3(
    player.position.x,
    player.position.y + EYE_HEIGHT,
    player.position.z
  );
  const dir = new THREE.Vector3().subVectors(target, eyePos).normalize();
  player.yaw = Math.atan2(-dir.x, -dir.z);
  player.pitch = Math.asin(THREE.MathUtils.clamp(dir.y, -0.85, 0.85));
  player.targetYaw = player.yaw;
  player.targetPitch = player.pitch;
  player.avatarYaw = player.yaw;
}

function updateWaterImmersion(inWater, submerged) {
  const prevSubmerged = player.submerged;
  const prevInWater = player.inWater;
  player.inWater = inWater;
  player.submerged = submerged;

  if (waterOverlay) {
    waterOverlay.classList.toggle('submerged', submerged);
    waterOverlay.classList.toggle('surface', inWater && !submerged);
  }
  if (underwaterBubbles) {
    underwaterBubbles.visible = inWater;
  }
  if (prevSubmerged !== submerged) {
    applySceneFog(submerged);
    if (submerged) playWaterBubble();
  }
  if (prevInWater !== inWater || prevSubmerged !== submerged) {
    updateModeUI();
  }
}

function updateModeUI() {
  const mobile = isTouchViewport();
  if (player.flyMode) {
    modeIndicator.textContent = mobile ? 'Modo: Voando' : 'Modo: Voando (F)';
    modeIndicator.classList.remove('mode-water');
  } else if (player.submerged) {
    modeIndicator.textContent = 'Modo: Mergulhando';
    modeIndicator.classList.add('mode-water');
  } else if (player.inWater) {
    modeIndicator.textContent = 'Modo: Nadando';
    modeIndicator.classList.add('mode-water');
  } else {
    modeIndicator.textContent = 'Modo: Caminhando';
    modeIndicator.classList.remove('mode-water');
  }

  if (touchFlyBtn) touchFlyBtn.classList.toggle('active', player.flyMode);
  if (touchJumpBtn) {
    touchJumpBtn.textContent = player.flyMode ? 'Subir' : player.inWater ? 'Subir / Sair' : 'Pular';
  }
  if (touchDescendBtn) {
    const showDescend = player.flyMode || player.inWater;
    touchDescendBtn.classList.toggle('hidden', !showDescend);
    touchDescendBtn.textContent = player.inWater ? 'Mergulhar' : 'Descer';
  }
}

function teleportTo(preset, notify = true) {
  if (!modelLoaded) return;
  updateWaterImmersion(false, false);
  player.activeLadder = null;
  player.eyeHeight = EYE_HEIGHT;
  player.visualStepOffset = 0;
  player.stepClimbY = 0;
  player.stepClimbTimer = 0;

  if (preset === 'center') {
    const y = getPitchHeightAt(0, 0);
    player.position.set(0, y + 0.15, 0);
    player.velocity.set(0, 0, 0);
    setFlyMode(false, false);
    lookAtPoint(new THREE.Vector3(-19, y + 6, 53));
    if (notify) showToast('Teleporte: Centro do Campo');
  } else if (preset === 'sideline') {
    const y = getPitchHeightAt(-39.5, 12.5);
    player.position.set(-39.5, y + 0.15, 12.5);
    player.velocity.set(0, 0, 0);
    setFlyMode(false, false);
    lookAtPoint(new THREE.Vector3(42, y + 4, 15));
    if (notify) showToast('Teleporte: Lateral (Pavilhão Social)');
  } else if (preset === 'stands') {
    const sx = 44.3;
    const sz = 15.8;
    const y = getSurfaceHeightAt(sx, sz, 25);
    player.position.set(sx, y + 0.25, sz);
    player.velocity.set(0, 0, 0);
    setFlyMode(false, false);
    lookAtPoint(new THREE.Vector3(-55, 6, 18));
    if (notify) showToast('Teleporte: Arquibancada Leste');
  } else if (preset === 'aerial') {
    player.position.set(-96, 72, 118);
    player.velocity.set(0, 0, 0);
    setFlyMode(true, false);
    lookAtPoint(new THREE.Vector3(6, 4, -6));
    if (notify) showToast('Teleporte: Vista Aérea (Modo Voo)');
  } else if (preset === 'entrance') {
    // Ponto exato da R. Dr. João Pessoa (670) vendo a entrada recuada "ESTÁDIO BENTO FREITAS",
    // o avanço do Pavilhão Social com galeria caminhável embaixo, a rampa e o recuo ao norte!
    const ex = -84.6;
    const ez = 45.2;
    const y = getSurfaceHeightAt(ex, ez, 12);
    player.position.set(ex, y + 0.15, ez);
    player.velocity.set(0, 0, 0);
    setFlyMode(false, false);
    lookAtPoint(new THREE.Vector3(-67.0, 4.8, 16.0));
    if (notify) showToast('Teleporte: Entrada Principal e Galeria das Sociais');
  } else if (preset === 'posto') {
    // Esquina NE: Posto do Brasil, Rua General Neto e ponte do Canal do Pepino
    const px = 76.0;
    const pz = -124.0;
    const y = getSurfaceHeightAt(px, pz, 12);
    player.position.set(px, y + 0.15, pz);
    player.velocity.set(0, 0, 0);
    setFlyMode(false, false);
    lookAtPoint(new THREE.Vector3(60, 4.5, -104));
    if (notify) showToast('Teleporte: Posto do Brasil / Esquina NE');
  } else if (preset === 'canal') {
    // Margem gramada do Canal do Pepino ao lado da passarela de madeira (antes do Portão 11) — 1 passo para entrar na água!
    const cx = 101.8;
    const cz = 59.9;
    const y = getSurfaceHeightAt(cx, cz, 8);
    player.position.set(cx, y + 0.15, cz);
    player.velocity.set(0, 0, 0);
    setFlyMode(false, false);
    lookAtPoint(new THREE.Vector3(107.7, -0.5, 59.9));
    if (notify) showToast('Teleporte: Canal do Pepino (pule na água para nadar!)');
  }
  if (typeof pavChairState !== 'undefined') {
    pavChairState.needsForceUpdate = true;
    if (preset === 'sideline' || preset === 'entrance' || preset === 'stands') {
      loadPavSocialChairsLazy();
    }
  }
  player.cameraBoomDist = player.targetBoomDist;
  updateSceneDistanceCulling(true);
  markShadowsDirty();
}

function setFlyMode(enabled, notify = true) {
  player.flyMode = enabled;
  if (enabled) player.activeLadder = null;
  player.velocity.set(0, 0, 0);
  if (enabled && (player.inWater || player.submerged)) {
    updateWaterImmersion(false, false);
  }
  updateSceneDistanceCulling(true);
  const mobile = isTouchViewport();
  updateModeUI();
  if (notify) {
    showToast(
      enabled
        ? (mobile ? 'Modo Voo ativado (use Subir e Descer)' : 'Modo Voo ativado (Espaço sobe, C/Ctrl desce)')
        : 'Modo Caminhada ativado'
    );
  }
}

// Carregamento do modelo GLB exato da pasta raiz (com decodificador Draco local para download compacto)
const dracoLoader = new DRACOLoader();
dracoLoader.setDecoderPath('/draco/');
const loader = new GLTFLoader();
loader.setDRACOLoader(dracoLoader);
const maxAnisotropy = renderer.capabilities.getMaxAnisotropy();

function setLoadingUI(text, percent) {
  loadingStatus.textContent = text;
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  progressBar.style.width = `${clamped}%`;
  progressPercent.textContent = `${clamped}%`;
}

function worldToStadiumXZ(wx, wz) {
  return {
    x: -wx * SIN_AZ + wz * COS_AZ,
    y: wx * COS_AZ + wz * SIN_AZ,
  };
}

const INTERIOR_PITCH_MATERIALS = new Set([
  'Mat_Pitch_Turf',
  'Mat_Goal_Net',
  'Mat_CornerFlag',
  'Mat_Pitch_Win_Glass',
]);

function buildSpatialRenderChunks(meshes) {
  const CHUNK_SIZE = 75.0;
  const spatialGroup = new THREE.Group();
  spatialGroup.name = 'Stadium_Spatial_Chunks';
  const tempPosA = new THREE.Vector3();
  const tempPosB = new THREE.Vector3();
  const tempPosC = new THREE.Vector3();

  for (let i = 0; i < meshes.length; i++) {
    const mesh = meshes[i];
    if (mesh.name === 'World_Mat_Canal_Water') {
      mesh.visible = false;
      continue;
    }

    const firstMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const matName = firstMat?.name || '';
    const baseCastShadow = mesh.castShadow && !NO_SHADOW_CASTER_MATERIALS.has(matName);
    const isDetailProp = DETAIL_PROP_MATERIALS.has(matName);
    const inPitchZone = INTERIOR_PITCH_MATERIALS.has(matName);

    mesh.updateMatrixWorld(true);
    _cullTmpBox.setFromObject(mesh);
    const spanX = _cullTmpBox.max.x - _cullTmpBox.min.x;
    const spanZ = _cullTmpBox.max.z - _cullTmpBox.min.z;

    const geo = mesh.geometry;
    const posAttr = geo.attributes?.position;
    const indexAttr = geo.index;
    const triCount = posAttr ? (indexAttr ? indexAttr.count : posAttr.count) / 3 : 0;

    if (!posAttr || triCount <= 700 || Math.max(spanX, spanZ) <= 55.0) {
      _cullTmpBox.getBoundingSphere(_cullTmpSphere);
      const st = worldToStadiumXZ(_cullTmpSphere.center.x, _cullTmpSphere.center.z);
      const isLowExteriorOnly =
        !inPitchZone &&
        _cullTmpBox.max.y < 10.5 &&
        (Math.abs(st.x) - _cullTmpSphere.radius > 66 || Math.abs(st.y) - _cullTmpSphere.radius > 78);
      mesh.castShadow = baseCastShadow;
      renderVisibilityItems.push({
        mesh,
        center: _cullTmpSphere.center.clone(),
        radius: _cullTmpSphere.radius,
        baseCastShadow,
        isDetailProp,
        inPitchZone,
        isLowExteriorOnly,
      });
      continue;
    }

    const cellTris = new Map();
    const mw = mesh.matrixWorld;
    for (let t = 0; t < triCount; t++) {
      const t3 = t * 3;
      const i0 = indexAttr ? indexAttr.getX(t3) : t3;
      const i1 = indexAttr ? indexAttr.getX(t3 + 1) : t3 + 1;
      const i2 = indexAttr ? indexAttr.getX(t3 + 2) : t3 + 2;

      tempPosA.fromBufferAttribute(posAttr, i0).applyMatrix4(mw);
      tempPosB.fromBufferAttribute(posAttr, i1).applyMatrix4(mw);
      tempPosC.fromBufferAttribute(posAttr, i2).applyMatrix4(mw);

      const cx = (tempPosA.x + tempPosB.x + tempPosC.x) / 3;
      const cz = (tempPosA.z + tempPosB.z + tempPosC.z) / 3;
      const key = `${Math.floor(cx / CHUNK_SIZE)}_${Math.floor(cz / CHUNK_SIZE)}`;
      let bucket = cellTris.get(key);
      if (!bucket) {
        bucket = [];
        cellTris.set(key, bucket);
      }
      bucket.push(i0, i1, i2);
    }

    if (cellTris.size <= 1) {
      _cullTmpBox.getBoundingSphere(_cullTmpSphere);
      const st = worldToStadiumXZ(_cullTmpSphere.center.x, _cullTmpSphere.center.z);
      const isLowExteriorOnly =
        !inPitchZone &&
        _cullTmpBox.max.y < 10.5 &&
        (Math.abs(st.x) - _cullTmpSphere.radius > 66 || Math.abs(st.y) - _cullTmpSphere.radius > 78);
      mesh.castShadow = baseCastShadow;
      renderVisibilityItems.push({
        mesh,
        center: _cullTmpSphere.center.clone(),
        radius: _cullTmpSphere.radius,
        baseCastShadow,
        isDetailProp,
        inPitchZone,
        isLowExteriorOnly,
      });
      continue;
    }

    const maxVertexIndex = posAttr.count - 1;
    const UseUint32 = maxVertexIndex > 65535;
    for (const [, indicesArr] of cellTris) {
      const chunkGeo = new THREE.BufferGeometry();
      for (const attrName of Object.keys(geo.attributes)) {
        chunkGeo.setAttribute(attrName, geo.attributes[attrName]);
      }
      const typedIndices = UseUint32 ? new Uint32Array(indicesArr) : new Uint16Array(indicesArr);
      chunkGeo.setIndex(new THREE.BufferAttribute(typedIndices, 1));

      // Calcula boundingBox / boundingSphere exatas apenas dos vértices usados por este bloco espacial
      const box = new THREE.Box3();
      for (let k = 0; k < indicesArr.length; k++) {
        _cullTmpVec.fromBufferAttribute(posAttr, indicesArr[k]);
        box.expandByPoint(_cullTmpVec);
      }
      chunkGeo.boundingBox = box;
      const localSphere = new THREE.Sphere();
      box.getBoundingSphere(localSphere);
      chunkGeo.boundingSphere = localSphere;

      const chunkMesh = new THREE.Mesh(chunkGeo, mesh.material);
      chunkMesh.matrixAutoUpdate = false;
      chunkMesh.matrix.copy(mw);
      chunkMesh.matrixWorld.copy(mw);
      chunkMesh.castShadow = baseCastShadow;
      chunkMesh.receiveShadow = mesh.receiveShadow;
      chunkMesh.frustumCulled = true;
      spatialGroup.add(chunkMesh);

      const worldBox = box.clone().applyMatrix4(mw);
      const worldSphere = new THREE.Sphere();
      worldBox.getBoundingSphere(worldSphere);
      const st = worldToStadiumXZ(worldSphere.center.x, worldSphere.center.z);
      const isLowExteriorOnly =
        !inPitchZone &&
        worldBox.max.y < 10.5 &&
        (Math.abs(st.x) - worldSphere.radius > 66 || Math.abs(st.y) - worldSphere.radius > 78);
      renderVisibilityItems.push({
        mesh: chunkMesh,
        center: worldSphere.center,
        radius: worldSphere.radius,
        baseCastShadow,
        isDetailProp,
        inPitchZone,
        isLowExteriorOnly,
      });
    }

    // Malha original gigante fica oculta para renderização (permanece intacta para colisão BVH)
    mesh.visible = false;
    mesh.castShadow = false;
  }

  scene.add(spatialGroup);
  updateSceneDistanceCulling(true);
}

function updateSceneDistanceCulling(force = false) {
  if (renderVisibilityItems.length === 0) return;
  const camPos = camera.position;
  if (!force && camPos.distanceToSquared(lastCullCamPos) < 2.25) return;
  lastCullCamPos.copy(camPos);

  const q = QUALITY_PRESETS[currentQualityKey];
  const farShadowDist = q.farShadowDist;
  const propMaxDist = q.propMaxDist;

  const camSt = worldToStadiumXZ(camPos.x, camPos.z);
  const camInsidePitchLow =
    !player.flyMode && isPlaying && camPos.y < 5.0 && Math.abs(camSt.x) < 40 && Math.abs(camSt.y) < 54;
  const camOutsideLow =
    !player.flyMode && isPlaying && camPos.y < 5.8 && (Math.abs(camSt.x) > 70 || Math.abs(camSt.y) > 82);

  if (canalWaterMesh) {
    canalWaterMesh.visible = !camInsidePitchLow;
  }

  for (let i = 0; i < renderVisibilityItems.length; i++) {
    const item = renderVisibilityItems[i];
    const surfDist = Math.max(0, item.center.distanceTo(camPos) - item.radius);
    let visible = true;
    if (item.isDetailProp && surfDist > propMaxDist) {
      visible = false;
    } else if (item.isLowExteriorOnly && camInsidePitchLow) {
      visible = false;
    } else if (item.inPitchZone && camOutsideLow) {
      visible = false;
    }
    if (item.mesh.visible !== visible) {
      item.mesh.visible = visible;
    }
    const wantShadow = item.baseCastShadow && visible && surfDist <= farShadowDist;
    if (item.mesh.castShadow !== wantShadow) {
      item.mesh.castShadow = wantShadow;
    }
  }
}

loader.load(
  MODEL_URL,
  async (gltf) => {
    setLoadingUI('Preparando geometria e texturas do estádio...', 75);

    const stadium = gltf.scene;
    stadium.scale.setScalar(STADIUM_SCALE);
    stadium.updateMatrixWorld(true);

    const meshes = [];
    stadium.traverse((child) => {
      if (child.isMesh) {
        child.castShadow = true;
        child.receiveShadow = true;
        meshes.push(child);
        const hasColorAttr = Boolean(child.geometry?.attributes?.color);
        const mats = Array.isArray(child.material) ? child.material : [child.material];
        for (const mat of mats) {
          if (!mat) continue;
          if (!stadiumMaterials.has(mat)) {
            mat.userData.hasBakedColorMap = Boolean(mat.map);
            mat.userData.hasVertexColors = hasColorAttr;
            stadiumMaterials.add(mat);
          }
          // DoubleSide apenas em materiais finos/abertos; sólidos fechados usam FrontSide para menos custo de GPU
          mat.side = DOUBLE_SIDE_MATERIALS.has(mat.name) ? THREE.DoubleSide : THREE.FrontSide;
          if (mat.name === 'Mat_Chainlink_Mesh') {
            mat.transparent = true;
            mat.alphaTest = 0.25;
            mat.depthWrite = true;
            mat.forceSinglePass = true;
            if (mat.map) {
              mat.map.anisotropy = Math.min(maxAnisotropy, QUALITY_PRESETS[currentQualityKey].anisotropy);
            }
            child.castShadow = false;
            chainlinkMeshMaterial = mat;
          }
          if (mat.name === 'Mat_Goal_Net') {
            mat.transparent = true;
            mat.alphaTest = 0.02;
            mat.depthWrite = false;
            mat.roughness = 0.85;
            mat.metalness = 0.0;
            if (mat.map) {
              mat.map.anisotropy = Math.min(maxAnisotropy, QUALITY_PRESETS[currentQualityKey].anisotropy);
            }
          }
          if (mat.name === 'Mat_Balcony_Glass') {
            mat.forceSinglePass = true;
          }
          if (mat.name === 'Mat_SalaoHonra_Glass') {
            mat.transparent = true;
            mat.opacity = 0.40;
            mat.roughness = 0.08;
            mat.metalness = 0.18;
            mat.depthWrite = false;
            mat.forceSinglePass = true;
          }
          if (NO_SHADOW_CASTER_MATERIALS.has(mat.name)) {
            child.castShadow = false;
          }
          if (mat.name === 'Mat_Scoreboard_Bulb') {
            scoreboardBulbMat = mat;
          }
          if (mat.name === 'Mat_Lamp_Glow') {
            lampGlowMat = mat;
            lampGlowMat.emissiveIntensity = TIME_PRESETS[currentPresetIndex].lampEmissive ?? 0.5;
          }
          if (mat.name === 'Mat_Pitch_Win_Glass') {
            mat.transparent = true;
            mat.opacity = 0.22;
            mat.roughness = 0.08;
            mat.metalness = 0.15;
            mat.depthWrite = false;
            mat.forceSinglePass = true;
            child.castShadow = false;
          }
          registerLitMaterial(mat);
          mat.needsUpdate = true;
        }
      }
    });

    const activeQ = QUALITY_PRESETS[currentQualityKey];
    applyProceduralPBRMaterials(stadiumMaterials, activeQ.texSize, Math.min(maxAnisotropy, activeQ.anisotropy));

    scene.add(stadium);
    stadiumBounds.setFromObject(stadium);
    stadiumBounds.getSize(stadiumSize);
    stadiumBounds.getCenter(stadiumCenter);

    buildSpatialRenderChunks(meshes);

    // Substitui a superfície plana de água do canal por água animada translúcida + bolhas subaquáticas
    canalWaterMesh = createCanalWaterSurface();
    scene.add(canalWaterMesh);
    underwaterBubbles = createUnderwaterBubbles();
    scene.add(underwaterBubbles);

    // Cria as 4 portas metálicas articuladas interativas abaixo das escadas de emergência da Arquibancada Sul
    createSouthEmergencyDoors();
    createPlayerAvatar();

    // Posiciona refletores noturnos exatos nas 3 torres reais + fileira na cobertura do Pavilhão Social
    const corners = [
      [62.22, 31.8, -3.34],   // Torre NE (Leste-Norte)
      [44.12, 31.8, 47.54],   // Torre SE (Leste-Sul)
      [-38.87, 32.8, -48.86], // Torre NW (Oeste-Norte)
      [-64.62, 17.5, 17.55],  // Refletores na cobertura do Pavilhão Social (SW)
    ];
    floodLights.forEach((light, i) => {
      light.position.set(...corners[i]);
    });
    floodlightBeams = createFloodlightBeams(corners);
    floodlightBeams.visible = TIME_PRESETS[currentPresetIndex].floodIntensity > 0;
    scene.add(floodlightBeams);
    if (scoreboardBulbMat) {
      const isNightNow = TIME_PRESETS[currentPresetIndex].floodIntensity > 0;
      scoreboardBulbMat.emissive.setHex(isNightNow ? 0xffd27d : 0x000000);
      scoreboardBulbMat.emissiveIntensity = isNightNow ? 0.95 : 0.0;
    }

    // Constrói árvore BVH para colisão em tempo real na malha exata do GLB (ignorando NoCollide_ e água do canal)
    setLoadingUI('Construindo malha de colisão exata (BVH)...', 88);
    await new Promise((r) => setTimeout(r, 40));

    for (let i = 0; i < meshes.length; i++) {
      const mesh = meshes[i];
      if (mesh.name === 'World_Mat_Canal_Water') {
        continue;
      }
      if (mesh.name && mesh.name.startsWith('NoCollide_')) {
        continue;
      }
      mesh.geometry.computeBoundsTree();
      mesh.updateMatrixWorld(true);
      const worldScale = new THREE.Vector3();
      mesh.getWorldScale(worldScale);
      mesh.userData.invMatrix = mesh.matrixWorld.clone().invert();
      mesh.userData.uniformScale = (worldScale.x + worldScale.y + worldScale.z) / 3;
      mesh.userData.worldBox = new THREE.Box3().setFromObject(mesh);
      colliderMeshes.push(mesh);
    }

    // Cria placas cadastrais após colliderMeshes pronto para medir altura exata dos telhados
    createSouthCadastreLabels();

    modelLoaded = true;
    setLoadingUI('Estádio pronto!', 100);

    // Posiciona jogador no centro do gramado
    teleportTo('center', false);

    setTimeout(() => {
      loadingScreen.classList.add('hidden');
      menuScreen.classList.remove('hidden');
      scheduleLazyChairLoad();
    }, 250);
  },
  (xhr) => {
    if (xhr.lengthComputable && xhr.total > 0) {
      const pct = (xhr.loaded / xhr.total) * 70;
      const mbLoaded = (xhr.loaded / (1024 * 1024)).toFixed(1);
      const mbTotal = (xhr.total / (1024 * 1024)).toFixed(1);
      setLoadingUI(`Baixando estádio GLB (${mbLoaded} MB / ${mbTotal} MB)...`, pct);
    } else {
      setLoadingUI('Carregando modelo 3D do estádio...', 35);
    }
  },
  (err) => {
    console.error('Erro ao carregar modelo GLB:', err);
    setLoadingUI(
      'Erro ao carregar o arquivo .glb. Verifique o console do navegador.',
      0
    );
  }
);

// Colisão de cápsula contra a malha exata do GLB via three-mesh-bvh
const tempBox = new THREE.Box3();
const tempSegment = new THREE.Line3();
const tempVector = new THREE.Vector3();
const tempVector2 = new THREE.Vector3();
const triPoint = new THREE.Vector3();
const capsulePoint = new THREE.Vector3();
const worldStart = new THREE.Vector3();
const worldEnd = new THREE.Vector3();
const localStartOrig = new THREE.Vector3();

const playerWorldBox = new THREE.Box3();

function resolveCollisions() {
  // Cápsula em coordenadas de mundo:
  // start = esfera inferior (pés + radius)
  // end   = esfera superior (cabeça - radius)
  worldStart.set(
    player.position.x,
    player.position.y + PLAYER_RADIUS,
    player.position.z
  );
  worldEnd.set(
    player.position.x,
    player.position.y + PLAYER_HEIGHT - PLAYER_RADIUS,
    player.position.z
  );

  playerWorldBox.min.set(
    player.position.x - PLAYER_RADIUS - 0.1,
    player.position.y - 0.1,
    player.position.z - PLAYER_RADIUS - 0.1
  );
  playerWorldBox.max.set(
    player.position.x + PLAYER_RADIUS + 0.1,
    player.position.y + PLAYER_HEIGHT + 0.1,
    player.position.z + PLAYER_RADIUS + 0.1
  );

  let hitGround = false;

  for (let i = 0; i < colliderMeshes.length; i++) {
    const mesh = colliderMeshes[i];
    if (mesh.userData.worldBox && !mesh.userData.worldBox.intersectsBox(playerWorldBox)) {
      continue;
    }
    const bvh = mesh.geometry.boundsTree;
    if (!bvh) continue;

    const invMatrix = mesh.userData.invMatrix;
    const scale = mesh.userData.uniformScale;
    const localRadius = PLAYER_RADIUS / scale;

    tempSegment.start.copy(worldStart).applyMatrix4(invMatrix);
    tempSegment.end.copy(worldEnd).applyMatrix4(invMatrix);
    localStartOrig.copy(tempSegment.start);

    tempBox.makeEmpty();
    tempBox.expandByPoint(tempSegment.start);
    tempBox.expandByPoint(tempSegment.end);
    tempBox.min.addScalar(-localRadius);
    tempBox.max.addScalar(localRadius);

    bvh.shapecast({
      intersectsBounds: (box) => box.intersectsBox(tempBox),
      intersectsTriangle: (tri) => {
        const dist = tri.closestPointToSegment(tempSegment, triPoint, capsulePoint);
        if (dist < localRadius) {
          const depth = localRadius - dist;
          tempVector.subVectors(capsulePoint, triPoint);
          const lenSq = tempVector.lengthSq();
          if (lenSq > 1e-12) {
            tempVector.multiplyScalar(depth / Math.sqrt(lenSq));
          } else {
            // Fallback usando a normal do triângulo se o ponto coincidir
            tri.getNormal(tempVector).multiplyScalar(depth);
          }

          tempSegment.start.add(tempVector);
          tempSegment.end.add(tempVector);

          // Atualiza AABB local para próximas checagens
          tempBox.min.add(tempVector);
          tempBox.max.add(tempVector);
        }
      },
    });

    // Converte deslocamento resolvido de volta para coordenadas de mundo
    tempVector2
      .copy(tempSegment.start)
      .applyMatrix4(mesh.matrixWorld)
      .sub(worldStart);

    if (tempVector2.lengthSq() > 1e-10) {
      // Verifica se empurrou para cima o suficiente para considerar solo/degrau
      if (tempVector2.y > 0.0005 && tempVector2.y > Math.hypot(tempVector2.x, tempVector2.z) * 0.35) {
        hitGround = true;
      }

      worldStart.add(tempVector2);
      worldEnd.add(tempVector2);
    }
  }

  // Colisão dinâmica contra as portas/portões articulados (bloqueiam quando fechados, liberam passagem quando abertos!)
  for (let i = 0; i < interactiveDoors.length; i++) {
    const doorEntry = interactiveDoors[i];
    const leafList = doorEntry.leaves || [doorEntry];
    for (let li = 0; li < leafList.length; li++) {
      const d = leafList[li];
      const doorW = d.width ?? DOOR_W;
      const doorH = d.height ?? DOOR_H;
      const doorThick = d.thick ?? DOOR_THICK;
      const doorBaseY = d.hingeWorld.y;
      if (worldStart.y - PLAYER_RADIUS > doorBaseY + doorH + 0.05 || worldEnd.y + PLAYER_RADIUS < doorBaseY) {
        continue;
      }
      const dx = worldStart.x - d.hingeWorld.x;
      const dz = worldStart.z - d.hingeWorld.z;
      if (dx * dx + dz * dz > (doorW + PLAYER_RADIUS + 0.4) ** 2) {
        continue;
      }
      const theta = d.baseYaw + d.angle;
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      const lx = dx * c - dz * s;
      const lz = dx * s + dz * c;

      const minX = d.hingeSide > 0 ? -doorW : 0;
      const maxX = d.hingeSide > 0 ? 0 : doorW;
      const halfT = doorThick * 0.5;
      const clx = Math.max(minX, Math.min(maxX, lx));
      const clz = Math.max(-halfT, Math.min(halfT, lz));
      const ex = lx - clx;
      const ez = lz - clz;
      const distSq = ex * ex + ez * ez;

      if (distSq < PLAYER_RADIUS * PLAYER_RADIUS) {
        let plx = 0;
        let plz = 0;
        if (distSq > 1e-8) {
          const dist = Math.sqrt(distSq);
          const push = PLAYER_RADIUS - dist;
          plx = (ex / dist) * push;
          plz = (ez / dist) * push;
        } else {
          plz = (lz >= 0 ? 1 : -1) * (PLAYER_RADIUS + halfT);
        }
        const pwx = plx * c + plz * s;
        const pwz = -plx * s + plz * c;
        worldStart.x += pwx;
        worldStart.z += pwz;
        worldEnd.x += pwx;
        worldEnd.z += pwz;
      }
    }
  }

  player.position.set(worldStart.x, worldStart.y - PLAYER_RADIUS, worldStart.z);
  return hitGround;
}

// Controles de entrada (Mouse com Pointer Lock ou arrastar + Multi-Touch Mobile + Teclado)
function enterGame() {
  if (!modelLoaded) return;
  isPlaying = true;
  menuScreen.classList.add('hidden');
  hud.classList.remove('hidden');
  updateTouchControlsVisibility();
  updateSceneDistanceCulling(true);

  // Em celulares/tablets, tenta travar em tela cheia + modo paisagem (horizontal)
  if (isTouchViewport()) {
    try {
      const fsPromise = document.documentElement.requestFullscreen?.();
      Promise.resolve(fsPromise)
        .then(() => screen.orientation?.lock?.('landscape'))
        .catch(() => {
          screen.orientation?.lock?.('landscape')?.catch?.(() => {});
        });
    } catch {
      // iOS/navegadores sem suporte usam o aviso #rotate-screen automaticamente
    }
    updateOrientationGuard();
    return;
  }

  if (typeof canvas.requestPointerLock === 'function') {
    try {
      const maybePromise = canvas.requestPointerLock();
      if (maybePromise && typeof maybePromise.catch === 'function') {
        maybePromise.catch(() => {
          showToast('Modo arrastar ativo: segure o botão do mouse para olhar ao redor');
        });
      }
    } catch {
      showToast('Modo arrastar ativo: segure o botão do mouse para olhar ao redor');
    }
  }
}

function resetJoystick() {
  touchInput.joyPointerId = null;
  touchInput.joyX = 0;
  touchInput.joyY = 0;
  touchInput.sprint = false;
  if (joystickKnob) joystickKnob.style.transform = 'translate(0px, 0px)';
}

function exitToMenu() {
  isPlaying = false;
  isDraggingLook = false;
  lookPointerId = null;
  touchInput.jump = false;
  touchInput.descend = false;
  resetJoystick();
  keys.clear();
  if (playerAvatar) playerAvatar.root.visible = false;
  hud.classList.add('hidden');
  updateTouchControlsVisibility();
  updateSceneDistanceCulling(true);
  if (modelLoaded) {
    menuScreen.classList.remove('hidden');
    playBtn.textContent = 'Continuar Exploração';
  }
  if (document.pointerLockElement === canvas && document.exitPointerLock) {
    document.exitPointerLock();
  }
}

playBtn.addEventListener('click', enterGame);
if (hudMenuBtn) hudMenuBtn.addEventListener('click', exitToMenu);
if (interactPrompt) {
  interactPrompt.addEventListener('click', (e) => {
    e.stopPropagation();
    if (activeDoor) {
      toggleDoor(activeDoor);
    } else if (nearLadder && !player.activeLadder) {
      startClimbingLadder(nearLadder.ladder, nearLadder.fromTop);
    }
  });
}

// Joystick analógico virtual (dedo esquerdo — multi-touch independente)
if (joystickZone && joystickKnob) {
  const maxRadius = 42;

  function updateJoystickFromEvent(e) {
    const rect = joystickZone.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    let dx = e.clientX - cx;
    let dy = e.clientY - cy;
    const dist = Math.hypot(dx, dy);
    if (dist > maxRadius) {
      dx = (dx / dist) * maxRadius;
      dy = (dy / dist) * maxRadius;
    }
    joystickKnob.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
    const normDist = Math.min(1, dist / maxRadius);
    if (normDist < 0.14) {
      touchInput.joyX = 0;
      touchInput.joyY = 0;
      touchInput.sprint = false;
    } else {
      touchInput.joyX = dx / maxRadius;
      touchInput.joyY = -dy / maxRadius;
      touchInput.sprint = normDist > 0.86;
    }
  }

  joystickZone.addEventListener('pointerdown', (e) => {
    if (!isPlaying) return;
    e.preventDefault();
    e.stopPropagation();
    touchInput.joyPointerId = e.pointerId;
    joystickZone.setPointerCapture?.(e.pointerId);
    updateJoystickFromEvent(e);
  });

  joystickZone.addEventListener('pointermove', (e) => {
    if (e.pointerId !== touchInput.joyPointerId) return;
    e.preventDefault();
    updateJoystickFromEvent(e);
  });

  const endJoy = (e) => {
    if (e.pointerId !== touchInput.joyPointerId) return;
    resetJoystick();
  };
  joystickZone.addEventListener('pointerup', endJoy);
  joystickZone.addEventListener('pointercancel', endJoy);
}

// Botões táteis (Pular/Subir, Descer, Voar, Clima)
if (touchJumpBtn) {
  touchJumpBtn.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    e.stopPropagation();
    touchInput.jump = true;
  });
  const endJump = () => {
    touchInput.jump = false;
  };
  touchJumpBtn.addEventListener('pointerup', endJump);
  touchJumpBtn.addEventListener('pointercancel', endJump);
  touchJumpBtn.addEventListener('pointerleave', endJump);
}

if (touchDescendBtn) {
  touchDescendBtn.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    e.stopPropagation();
    touchInput.descend = true;
  });
  const endDesc = () => {
    touchInput.descend = false;
  };
  touchDescendBtn.addEventListener('pointerup', endDesc);
  touchDescendBtn.addEventListener('pointercancel', endDesc);
  touchDescendBtn.addEventListener('pointerleave', endDesc);
}

if (touchFlyBtn) {
  touchFlyBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    setFlyMode(!player.flyMode, true);
  });
}

if (touchViewBtn) {
  touchViewBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    setThirdPerson(!player.thirdPerson, true);
  });
}

if (viewToggleBtn) {
  viewToggleBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    setThirdPerson(!player.thirdPerson, true);
  });
}

document.querySelectorAll('.view-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    setThirdPerson(btn.getAttribute('data-view') === 'third', true);
  });
});

window.addEventListener(
  'wheel',
  (e) => {
    if (!isPlaying || !player.thirdPerson || !modelLoaded) return;
    player.targetBoomDist = THREE.MathUtils.clamp(
      player.targetBoomDist + e.deltaY * 0.0038,
      THIRD_PERSON_MIN_DIST,
      THIRD_PERSON_MAX_DIST
    );
  },
  { passive: true }
);

if (touchTimeBtn) {
  touchTimeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    applyTimePreset(currentPresetIndex + 1, true);
  });
}

document.querySelectorAll('.weather-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const idx = Number(btn.getAttribute('data-weather'));
    if (!Number.isNaN(idx)) applyTimePreset(idx, true);
  });
});

document.querySelectorAll('.chip-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.getAttribute('data-teleport');
    teleportTo(target, true);
    enterGame();
  });
});

document.addEventListener('pointerlockchange', () => {
  const wasLocked = isPointerLocked;
  isPointerLocked = document.pointerLockElement === canvas;
  if (isPointerLocked) {
    isPlaying = true;
    // Ignora picos iniciais do mouse nos primeiros 120ms após travar o ponteiro
    pointerLockWarmupUntil = performance.now() + 120;
    menuScreen.classList.add('hidden');
    hud.classList.remove('hidden');
  } else if (wasLocked) {
    exitToMenu();
  }
});

// Rotação por arraste no canvas (desktop sem Pointer Lock + dedo direito no celular)
let pointerDownX = 0;
let pointerDownY = 0;
canvas.addEventListener('pointerdown', (e) => {
  if (!isPlaying) return;
  if (isPointerLocked) {
    if (e.button === 0 && activeDoor) {
      toggleDoor(activeDoor);
    } else if (e.button === 0 && nearLadder && !player.activeLadder) {
      startClimbingLadder(nearLadder.ladder, nearLadder.fromTop);
    }
    return;
  }
  if (e.pointerType === 'mouse' && e.button !== 0) return;
  if (e.pointerId === touchInput.joyPointerId) return;
  isDraggingLook = true;
  lookPointerId = e.pointerId;
  pointerDownX = e.clientX;
  pointerDownY = e.clientY;
  lastPointerX = e.clientX;
  lastPointerY = e.clientY;
  canvas.setPointerCapture?.(e.pointerId);
});

canvas.addEventListener('pointermove', (e) => {
  if (!isPlaying || isPointerLocked || !isDraggingLook) return;
  if (e.pointerId !== lookPointerId) return;
  const sens = BASE_MOUSE_SENS * mouseSensMultiplier * (e.pointerType === 'touch' ? 1.85 : 1.0);
  const dx = THREE.MathUtils.clamp(e.clientX - lastPointerX, -45, 45);
  const dy = THREE.MathUtils.clamp(e.clientY - lastPointerY, -45, 45);
  lastPointerX = e.clientX;
  lastPointerY = e.clientY;
  player.targetYaw -= dx * sens;
  player.targetPitch -= dy * sens;
  player.targetPitch = THREE.MathUtils.clamp(player.targetPitch, -Math.PI * 0.42, Math.PI * 0.42);
});

const endLookPointer = (e) => {
  if (e.pointerId !== lookPointerId) return;
  const moved = Math.hypot(e.clientX - pointerDownX, e.clientY - pointerDownY);
  if (e.type === 'pointerup' && moved < 6 && activeDoor) {
    toggleDoor(activeDoor);
  } else if (e.type === 'pointerup' && moved < 6 && nearLadder && !player.activeLadder) {
    startClimbingLadder(nearLadder.ladder, nearLadder.fromTop);
  }
  isDraggingLook = false;
  lookPointerId = null;
};
canvas.addEventListener('pointerup', endLookPointer);
canvas.addEventListener('pointercancel', endLookPointer);

window.addEventListener('blur', () => {
  isDraggingLook = false;
  lookPointerId = null;
  resetJoystick();
  keys.clear();
});

document.addEventListener('mousemove', (e) => {
  if (!isPlaying || !isPointerLocked) return;

  // Descarta picos espúrios de movimento que ocorrem no Windows/Chrome ao travar o ponteiro
  if (performance.now() < pointerLockWarmupUntil) return;
  if (Math.abs(e.movementX) > 150 || Math.abs(e.movementY) > 150) return;

  const sens = BASE_MOUSE_SENS * mouseSensMultiplier;
  const dx = THREE.MathUtils.clamp(e.movementX, -45, 45);
  const dy = THREE.MathUtils.clamp(e.movementY, -45, 45);

  player.targetYaw -= dx * sens;
  player.targetPitch -= dy * sens;
  player.targetPitch = THREE.MathUtils.clamp(player.targetPitch, -Math.PI * 0.42, Math.PI * 0.42);
});

window.addEventListener('keydown', (e) => {
  keys.add(e.code);

  if (!modelLoaded) return;

  if (e.code === 'Escape' && isPlaying && !isPointerLocked) {
    exitToMenu();
    return;
  }

  if (e.code === 'KeyF' && !e.repeat) {
    setFlyMode(!player.flyMode, true);
  } else if (e.code === 'KeyV' && !e.repeat) {
    setThirdPerson(!player.thirdPerson, true);
  } else if ((e.code === 'KeyO' || e.code === 'Enter') && !e.repeat && isPlaying && activeDoor) {
    toggleDoor(activeDoor);
  } else if ((e.code === 'KeyO' || e.code === 'Enter') && !e.repeat && isPlaying && nearLadder && !player.activeLadder) {
    startClimbingLadder(nearLadder.ladder, nearLadder.fromTop);
  } else if (e.code === 'KeyT' && !e.repeat) {
    applyTimePreset(currentPresetIndex + 1, true);
  } else if (e.code === 'KeyG' && !e.repeat) {
    const order = ['low', 'medium', 'high'];
    const nextKey = order[(order.indexOf(currentQualityKey) + 1) % order.length];
    applyQualityPreset(nextKey, true);
  } else if (e.code === 'KeyM' && !e.repeat) {
    soundEnabled = !soundEnabled;
    showToast(soundEnabled ? 'Som de passos ativado' : 'Som de passos silenciado');
  } else if (e.code === 'KeyH' && !e.repeat) {
    hudHints.classList.toggle('hidden');
  } else if ((e.code === 'Minus' || e.code === 'NumpadSubtract' || e.code === 'BracketLeft') && !e.repeat) {
    setMouseSensitivity(mouseSensMultiplier - 0.15, true);
  } else if ((e.code === 'Equal' || e.code === 'NumpadAdd' || e.code === 'BracketRight') && !e.repeat) {
    setMouseSensitivity(mouseSensMultiplier + 0.15, true);
  } else if (e.code === 'Digit1' && !e.repeat) {
    teleportTo('center', true);
  } else if (e.code === 'Digit2' && !e.repeat) {
    teleportTo('sideline', true);
  } else if (e.code === 'Digit3' && !e.repeat) {
    teleportTo('stands', true);
  } else if (e.code === 'Digit4' && !e.repeat) {
    teleportTo('aerial', true);
  } else if (e.code === 'Digit5' && !e.repeat) {
    teleportTo('entrance', true);
  } else if (e.code === 'Digit6' && !e.repeat) {
    teleportTo('posto', true);
  } else if (e.code === 'Digit7' && !e.repeat) {
    teleportTo('canal', true);
  }
});

window.addEventListener('keyup', (e) => {
  keys.delete(e.code);
});

window.addEventListener('resize', () => {
  const q = QUALITY_PRESETS[currentQualityKey];
  const pixelRatio = Math.min(window.devicePixelRatio || 1, q.pixelRatioMax);
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  if (csm) csm.updateFrustums();
  markShadowsDirty();
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(window.innerWidth, window.innerHeight);
  if (composer) {
    composer.setPixelRatio(pixelRatio);
    composer.setSize(window.innerWidth, window.innerHeight);
    if (fxaaPass) {
      fxaaPass.material.uniforms.resolution.value.set(
        1 / Math.max(1, window.innerWidth * pixelRatio),
        1 / Math.max(1, window.innerHeight * pixelRatio)
      );
    }
  }
  updateOrientationGuard();
});

window.addEventListener('orientationchange', () => {
  setTimeout(updateOrientationGuard, 80);
});

updateOrientationGuard();

// Atualização física e movimentação do jogador
const forwardVec = new THREE.Vector3();
const rightVec = new THREE.Vector3();
const moveVec = new THREE.Vector3();

function updatePlayer(dt) {
  if (!modelLoaded || isMobilePortraitBlocked()) return;

  const isForward = keys.has('KeyW') || keys.has('ArrowUp');
  const isBackward = keys.has('KeyS') || keys.has('ArrowDown');
  const isLeft = keys.has('KeyA') || keys.has('ArrowLeft');
  const isRight = keys.has('KeyD') || keys.has('ArrowRight');
  const isTurnLeft = keys.has('KeyQ');
  const isTurnRight = keys.has('KeyE');
  const isSprint = keys.has('ShiftLeft') || keys.has('ShiftRight') || touchInput.sprint;
  const isJump = keys.has('Space') || touchInput.jump;
  const isDescend = keys.has('ControlLeft') || keys.has('KeyC') || touchInput.descend;

  // Giro suave opcional pelo teclado (Q / E)
  if (isPlaying) {
    const turnSpeed = 1.85;
    if (isTurnLeft) player.targetYaw += turnSpeed * dt;
    if (isTurnRight) player.targetYaw -= turnSpeed * dt;
  }

  // Suavização responsiva da câmera para evitar trancos e perda de orientação
  const smoothFactor = 1 - Math.exp(-26 * dt);
  player.yaw += (player.targetYaw - player.yaw) * smoothFactor;
  player.pitch += (player.targetPitch - player.pitch) * smoothFactor;

  // Direções horizontais baseadas no yaw da câmera
  forwardVec.set(-Math.sin(player.yaw), 0, -Math.cos(player.yaw));
  rightVec.set(Math.cos(player.yaw), 0, -Math.sin(player.yaw));

  moveVec.set(0, 0, 0);
  if (isPlaying) {
    if (isForward) moveVec.add(forwardVec);
    if (isBackward) moveVec.sub(forwardVec);
    if (isRight) moveVec.add(rightVec);
    if (isLeft) moveVec.sub(rightVec);

    // Soma entrada analógica do joystick virtual mobile
    if (Math.abs(touchInput.joyY) > 0.01) {
      moveVec.addScaledVector(forwardVec, touchInput.joyY);
    }
    if (Math.abs(touchInput.joyX) > 0.01) {
      moveVec.addScaledVector(rightVec, touchInput.joyX);
    }
  }

  const moveLenSq = moveVec.lengthSq();
  const hasHorizontalInput = moveLenSq > 0.0001;
  if (moveLenSq > 1.0) {
    moveVec.normalize();
  }

  const elapsedSec = performance.now() * 0.001;
  let cameraRoll = 0;

  if (player.flyMode) {
    const speed = isSprint ? FLY_SPRINT_SPEED : FLY_SPEED;
    const step = speed * dt;
    player.position.addScaledVector(moveVec, step);
    if (isPlaying && isJump) player.position.y += step;
    if (isPlaying && isDescend) player.position.y -= step;
    if (player.position.y < 1.25) {
      const minFlyY = Math.max(0, getGroundFloorY(player.position.x, player.position.z, player.position.y, false));
      if (player.position.y < minFlyY) {
        player.position.y = minFlyY;
      }
    }
    player.onGround = false;
    updateWaterImmersion(false, false);
  } else if (player.activeLadder) {
    const ladder = player.activeLadder;
    const joyClimb = Math.abs(touchInput.joyY) > 0.2 ? touchInput.joyY : 0;
    const climbInput = THREE.MathUtils.clamp((isForward ? 1 : 0) - (isBackward ? 1 : 0) + joyClimb, -1, 1);
    const climbSpeed = isSprint ? 7.5 : 4.8;
    player.position.x = ladder.climbPosXZ.x;
    player.position.z = ladder.climbPosXZ.z;
    player.position.y += climbInput * climbSpeed * dt;
    player.velocity.set(0, 0, 0);
    player.onGround = false;
    updateWaterImmersion(false, false);

    if (Math.abs(climbInput) > 0.1) {
      player.stepAccum += dt * (isSprint ? 3.4 : 2.2);
      if (player.stepAccum >= 1) {
        player.stepAccum = 0;
        playFootstep(isSprint);
      }
    }

    if (climbInput > 0 && player.position.y >= ladder.deckTopY) {
      player.position.set(ladder.topStandPos.x, ladder.deckTopY + 0.02, ladder.topStandPos.z);
      resolveCollisions();
      player.onGround = true;
      player.activeLadder = null;
      updateDoorPrompt();
      showToast('Plataforma dos refletores — pressione [O] perto da escada para descer');
    } else if (climbInput < 0 && player.position.y <= 0.12) {
      const exitY = Math.max(0, getGroundFloorY(ladder.baseExitPos.x, ladder.baseExitPos.z, 0.2, true));
      player.position.set(ladder.baseExitPos.x, exitY + 0.02, ladder.baseExitPos.z);
      resolveCollisions();
      player.onGround = true;
      player.activeLadder = null;
      updateDoorPrompt();
    } else if (isJump && player.position.y < 1.8) {
      const exitY = Math.max(0, getGroundFloorY(ladder.baseExitPos.x, ladder.baseExitPos.z, 0.2, true));
      player.position.set(ladder.baseExitPos.x, exitY + 0.02, ladder.baseExitPos.z);
      resolveCollisions();
      player.onGround = true;
      player.activeLadder = null;
      updateDoorPrompt();
    }
  } else {
    const canalInfo = getCanalDistanceAndFlow(player.position.x, player.position.z);
    const inCanalXZ =
      player.position.z >= -148.0 &&
      player.position.z <= 218.5 &&
      canalInfo.dist <= CANAL_HALF_WIDTH - 0.15;

    const wasInWater = player.inWater;
    const nowInWater = wasInWater
      ? inCanalXZ && player.position.y < WATER_SURFACE_Y - 0.04
      : inCanalXZ && player.position.y < WATER_SURFACE_Y - 0.14;

    if (nowInWater && !wasInWater) {
      // Mergulho / entrada na água com amortecimento e splash
      player.velocity.y = Math.max(-3.6, player.velocity.y * 0.35);
      player.waterRipple = 1.0;
      playWaterSplash(1.0);
      if (!player.swimHintShown) {
        player.swimHintShown = true;
        showToast('Na água! WASD nadar • Espaço subir/sair • C/Ctrl mergulhar');
      }
    }

    if (nowInWater) {
      const swimSpeed = isSprint ? SWIM_SPRINT_SPEED : SWIM_SPEED;
      const targetVx = moveVec.x * swimSpeed + canalInfo.dirX * 0.32;
      const targetVz = moveVec.z * swimSpeed + canalInfo.dirZ * 0.32;
      const horizLerp = 1 - Math.exp(-5.0 * dt);
      player.velocity.x += (targetVx - player.velocity.x) * horizLerp;
      player.velocity.z += (targetVz - player.velocity.z) * horizLerp;

      const floatY = WATER_SURFACE_Y - 0.54;
      let targetVy = THREE.MathUtils.clamp((floatY - player.position.y) * 2.5, -2.2, 2.2);
      let jumpedOut = false;

      if (isPlaying && isJump) {
        if (player.position.y >= WATER_SURFACE_Y - 0.48) {
          // Impulso forte na superfície para escalar/sair facilmente para a margem do canal
          player.velocity.y = 10.6;
          player.waterRipple = 1.0;
          playWaterSplash(0.75);
          jumpedOut = true;
        } else {
          targetVy = SWIM_VERTICAL_SPEED;
        }
      } else if (isPlaying && isDescend) {
        targetVy = -SWIM_VERTICAL_SPEED;
      }

      if (!jumpedOut) {
        const vertLerp = 1 - Math.exp(-5.5 * dt);
        player.velocity.y += (targetVy - player.velocity.y) * vertLerp;
      }

      const subDt = dt / PHYSICS_STEPS;
      for (let s = 0; s < PHYSICS_STEPS; s++) {
        player.position.x += player.velocity.x * subDt;
        player.position.z += player.velocity.z * subDt;
        player.position.y += player.velocity.y * subDt;
        resolveCollisions();
      }

      // Nunca deixa atravessar o fundo/leito do canal
      const bedMinY = CANAL_BED_Y + 0.05;
      if (player.position.y < bedMinY) {
        player.position.y = bedMinY;
        if (player.velocity.y < 0) player.velocity.y = 0;
      }

      player.onGround = false;

      // Ondulações, balanço de nado e som de braçadas
      const swimMoveSpeed = Math.hypot(player.velocity.x, player.velocity.z);
      const targetRipple = hasHorizontalInput ? (isSprint ? 0.95 : 0.72) : 0.32;
      player.waterRipple = THREE.MathUtils.lerp(player.waterRipple, targetRipple, Math.min(1, dt * 4));

      if (hasHorizontalInput) {
        const strokeRate = isSprint ? 5.6 : 3.8;
        player.bobTimer += dt * strokeRate;
        player.swimStrokeAccum += dt * (isSprint ? 2.1 : 1.35);
        if (player.swimStrokeAccum >= 1) {
          player.swimStrokeAccum = 0;
          playSwimStroke(isSprint);
        }
        cameraRoll = Math.sin(player.bobTimer) * (isSprint ? 0.032 : 0.02);
      } else {
        player.bobTimer += dt * 1.8;
        player.swimStrokeAccum = 0.65;
        cameraRoll = Math.sin(elapsedSec * 1.4) * 0.008;
      }

      const stillInWater = !jumpedOut && isInsideCanalXZ(player.position.x, player.position.z, -0.1) && player.position.y < WATER_SURFACE_Y - 0.04;
      const nextEyeY = player.position.y + player.eyeHeight;
      const isSubmerged = stillInWater && nextEyeY < WATER_SURFACE_Y + 0.03;
      updateWaterImmersion(stillInWater, isSubmerged);
    } else {
      const speed = isSprint ? SPRINT_SPEED : WALK_SPEED;
      player.velocity.x = 0;
      player.velocity.z = 0;
      player.waterRipple = Math.max(0, player.waterRipple - dt * 1.6);

      // Pulo
      if (isPlaying && isJump && player.onGround) {
        player.velocity.y = JUMP_SPEED;
        player.onGround = false;
        player.stepClimbTimer = 0;
      }
      if (!hasHorizontalInput) {
        player.stepClimbTimer = 0;
      } else if (player.stepClimbTimer > 0) {
        player.stepClimbTimer = Math.max(0, player.stepClimbTimer - dt);
      }

      // Substeps para colisão precisa com degraus, paredes e arquibancadas
      const frameStartY = player.position.y;
      const frameWasGrounded = player.onGround;
      const subDt = dt / PHYSICS_STEPS;
      let groundedThisFrame = false;

      for (let s = 0; s < PHYSICS_STEPS; s++) {
        const prevX = player.position.x;
        const prevY = player.position.y;
        const prevZ = player.position.z;
        const wasStepGrounded = frameWasGrounded || groundedThisFrame;

        // Gravidade
        player.velocity.y -= GRAVITY * subDt;

        // Movimento horizontal + vertical
        const stepMoveX = moveVec.x * speed * subDt;
        const stepMoveZ = moveVec.z * speed * subDt;
        const intendedDist = Math.hypot(stepMoveX, stepMoveZ);
        player.position.x += stepMoveX;
        player.position.z += stepMoveZ;
        player.position.y += player.velocity.y * subDt;

        let hitGround = resolveCollisions();
        const actualProgress = (player.position.x - prevX) * moveVec.x + (player.position.z - prevZ) * moveVec.z;

        // Mantém apoio da borda do pé ao transpor a quina de um degrau recém-subido
        if (player.stepClimbTimer > 0 && hasHorizontalInput && player.position.y < player.stepClimbY - 0.005) {
          const carryY = probeStepSurfaceAhead(
            player.position.x, player.position.z, moveVec.x, moveVec.z,
            player.stepClimbY - 0.04, player.stepClimbY + 0.04
          );
          if (carryY !== null) {
            player.position.y = carryY;
            resolveCollisions();
            player.velocity.y = 0;
            hitGround = true;
          }
        }

        // Subida automática de degraus altos (ex.: arquibancada 0.48m > PLAYER_RADIUS 0.42m) sem pular
        if (wasStepGrounded && hasHorizontalInput && player.velocity.y <= 0.25 && intendedDist > 1e-5 && actualProgress < intendedDist * 0.72) {
          const normX = player.position.x;
          const normY = player.position.y;
          const normZ = player.position.z;

          player.position.set(prevX, prevY + MAX_STEP_UP, prevZ);
          resolveCollisions();
          if (player.position.y >= prevY + 0.36) {
            player.position.x += stepMoveX;
            player.position.z += stepMoveZ;
            resolveCollisions();
            const stepProgress = (player.position.x - prevX) * moveVec.x + (player.position.z - prevZ) * moveVec.z;
            if (stepProgress > actualProgress + Math.max(0.002, intendedDist * 0.15)) {
              const stepY = probeStepSurfaceAhead(
                player.position.x, player.position.z, moveVec.x, moveVec.z,
                prevY + 0.025, prevY + MAX_STEP_UP + 0.03
              );
              if (stepY !== null) {
                player.position.y = stepY;
                resolveCollisions();
                const finalProgress = (player.position.x - prevX) * moveVec.x + (player.position.z - prevZ) * moveVec.z;
                if (finalProgress > actualProgress + 0.001 && player.position.y >= prevY + 0.02 && player.position.y <= prevY + MAX_STEP_UP + 0.04) {
                  player.position.y = Math.max(player.position.y, stepY);
                  player.velocity.y = 0;
                  hitGround = true;
                  player.stepClimbY = stepY;
                  player.stepClimbTimer = 0.22;
                } else {
                  player.position.set(normX, normY, normZ);
                }
              } else {
                player.position.set(normX, normY, normZ);
              }
            } else {
              player.position.set(normX, normY, normZ);
            }
          } else {
            player.position.set(normX, normY, normZ);
          }
        }

        if (hitGround && player.velocity.y <= 0) {
          player.velocity.y = 0;
          groundedThisFrame = true;
        }
      }

      if (groundedThisFrame && player.stepClimbTimer > 0 && !isJump && player.position.y > frameStartY + 0.04) {
        player.visualStepOffset = THREE.MathUtils.clamp(
          player.visualStepOffset - (player.position.y - frameStartY),
          -0.60,
          0.25
        );
      }

      // Garante que o jogador nunca atravesse ou fique abaixo do solo (permitindo entrar na água do canal)
      if (player.position.y < 1.25) {
        const minWalkY = getGroundFloorY(player.position.x, player.position.z, player.position.y, true);
        if (player.position.y < minWalkY) {
          player.position.y = minWalkY;
          if (player.velocity.y < 0) player.velocity.y = 0;
          groundedThisFrame = true;
        }
      }

      player.onGround = groundedThisFrame;

      // Engata automaticamente na escada do refletor ao caminhar de frente contra ela na base
      if (!player.activeLadder && player.position.y < 1.8 && hasHorizontalInput) {
        for (let li = 0; li < FLOODLIGHT_LADDERS.length; li++) {
          const lad = FLOODLIGHT_LADDERS[li];
          const dxC = player.position.x - lad.climbPosXZ.x;
          const dzC = player.position.z - lad.climbPosXZ.z;
          if (dxC * dxC + dzC * dzC < 1.15 * 1.15) {
            const toLadX = lad.ladderWorld.x - player.position.x;
            const toLadZ = lad.ladderWorld.z - player.position.z;
            const toLen = Math.hypot(toLadX, toLadZ) || 1;
            if ((moveVec.x * toLadX + moveVec.z * toLadZ) / toLen > 0.35) {
              startClimbingLadder(lad, false);
              break;
            }
          }
        }
      }

      // Rede de segurança caso saia muito fora dos limites do estádio
      if (player.position.y < stadiumBounds.min.y - 35) {
        teleportTo('center', false);
        showToast('Retornando ao centro do campo');
      }

      // Balanço suave da cabeça e som de passos ao caminhar
      if (player.onGround && hasHorizontalInput) {
        const strideRate = isSprint ? 13.5 : 8.5;
        player.bobTimer += dt * strideRate;
        player.stepAccum += dt * (isSprint ? 3.2 : 1.95);
        if (player.stepAccum >= 1) {
          player.stepAccum = 0;
          playFootstep(isSprint);
        }
      } else {
        player.bobTimer = THREE.MathUtils.lerp(player.bobTimer, 0, Math.min(1, dt * 8));
        player.stepAccum = 0.7;
      }

      updateWaterImmersion(false, false);
    }
  }

  // Limita caminhada, nado e voo para não ultrapassar os 4 recortes do mapa (Oeste, Leste, Sul e Norte)
  const eastMaxX = getEastMapMaxX(player.position.z);
  if (player.position.x > eastMaxX) {
    player.position.x = eastMaxX;
    if (player.velocity.x > 0) player.velocity.x = 0;
  }
  const stadPos = worldToStadiumXZ(player.position.x, player.position.z);
  if (stadPos.y < WEST_MAP_MIN_U) {
    const push = WEST_MAP_MIN_U - stadPos.y;
    player.position.x += push * COS_AZ;
    player.position.z += push * SIN_AZ;
    const vn = player.velocity.x * COS_AZ + player.velocity.z * SIN_AZ;
    if (vn < 0) {
      player.velocity.x -= vn * COS_AZ;
      player.velocity.z -= vn * SIN_AZ;
    }
  }
  const clampedU = Math.max(WEST_MAP_MIN_U, stadPos.y);
  const southMinV = getSouthMapMinV(clampedU);
  const northMaxV = getNorthMapMaxV(clampedU);
  const curV = -stadPos.x;
  if (curV < southMinV) {
    const pushNorth = southMinV - curV;
    player.position.x += pushNorth * SIN_AZ;
    player.position.z -= pushNorth * COS_AZ;
    const vnSouth = player.velocity.x * SIN_AZ - player.velocity.z * COS_AZ;
    if (vnSouth < 0) {
      player.velocity.x -= vnSouth * SIN_AZ;
      player.velocity.z += vnSouth * COS_AZ;
    }
  } else if (curV > northMaxV) {
    const pushSouth = curV - northMaxV;
    player.position.x -= pushSouth * SIN_AZ;
    player.position.z += pushSouth * COS_AZ;
    const vnNorth = player.velocity.x * SIN_AZ - player.velocity.z * COS_AZ;
    if (vnNorth > 0) {
      player.velocity.x -= vnNorth * SIN_AZ;
      player.velocity.z += vnNorth * COS_AZ;
    }
  }

  // Transição suave da altura dos olhos entre caminhada (1.65m) e nado (0.85m)
  const targetEyeH = player.inWater ? SWIM_EYE_HEIGHT : EYE_HEIGHT;
  player.eyeHeight += (targetEyeH - player.eyeHeight) * (1 - Math.exp(-7.5 * dt));
  if (Math.abs(player.visualStepOffset) > 0.0005) {
    player.visualStepOffset *= Math.exp(-16 * dt);
  } else {
    player.visualStepOffset = 0;
  }

  let bobOffset = 0;
  if (player.inWater) {
    bobOffset = Math.sin(player.bobTimer) * (hasHorizontalInput ? 0.055 : 0.032) + Math.sin(elapsedSec * 2.1) * 0.025;
  } else if (!player.flyMode && player.onGround && hasHorizontalInput) {
    bobOffset = Math.sin(player.bobTimer) * (isSprint ? 0.065 : 0.038);
  }

  if (player.thirdPerson) {
    updatePlayerAvatar(dt, moveVec, hasHorizontalInput, isSprint, elapsedSec);
    updateThirdPersonCamera(dt, cameraRoll);
  } else {
    if (playerAvatar && playerAvatar.root.visible) {
      playerAvatar.root.visible = false;
    }
    camera.position.set(
      player.position.x,
      player.position.y + player.eyeHeight + bobOffset + player.visualStepOffset,
      player.position.z
    );
    camera.rotation.set(player.pitch, player.yaw, cameraRoll, 'YXZ');
  }

  // Reconfirma estado submerso com a posição final da câmera
  if (player.inWater) {
    const finalSubmerged = camera.position.y < WATER_SURFACE_Y + 0.03;
    if (finalSubmerged !== player.submerged) {
      updateWaterImmersion(true, finalSubmerged);
    }
  }
}

function wrapAngleRad(angle) {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function updatePlayerAvatar(dt, moveDir, hasMoveInput, isSprint, elapsedSec) {
  const av = createPlayerAvatar();
  if (!av) return;

  av.root.position.set(player.position.x, player.position.y + player.visualStepOffset, player.position.z);

  // Gira o personagem suavemente na direção do deslocamento horizontal (ou voltado para a escada)
  if (player.activeLadder) {
    const fDir = player.activeLadder.poleFacingDir;
    const desiredYaw = Math.atan2(-fDir.x, -fDir.z);
    const diff = wrapAngleRad(desiredYaw - player.avatarYaw);
    player.avatarYaw += diff * (1 - Math.exp(-16 * dt));
  } else if (hasMoveInput) {
    const desiredYaw = Math.atan2(-moveDir.x, -moveDir.z);
    const diff = wrapAngleRad(desiredYaw - player.avatarYaw);
    player.avatarYaw += diff * (1 - Math.exp(-13 * dt));
  }
  av.root.rotation.y = player.avatarYaw;

  const { hipGroup, headGroup, leftArmPivot, rightArmPivot, leftLegPivot, rightLegPivot } = av;

  if (player.inWater) {
    // Postura de nado na água do Canal do Pepino
    const strokeSpeed = hasMoveInput ? (isSprint ? 10.5 : 7.0) : 2.6;
    player.avatarAnimTime += dt * strokeSpeed;
    const t = player.avatarAnimTime;
    hipGroup.position.y = 0.72 + Math.sin(elapsedSec * 2.2) * 0.035;
    hipGroup.rotation.x = -1.16 + Math.sin(t) * 0.06;
    headGroup.rotation.x = 0.62;
    if (hasMoveInput) {
      leftArmPivot.rotation.x = Math.sin(t) * 1.15 - 0.55;
      rightArmPivot.rotation.x = Math.sin(t + Math.PI) * 1.15 - 0.55;
      leftArmPivot.rotation.z = -0.22;
      rightArmPivot.rotation.z = 0.22;
      leftLegPivot.rotation.x = Math.sin(t * 1.7) * 0.42;
      rightLegPivot.rotation.x = -Math.sin(t * 1.7) * 0.42;
    } else {
      leftArmPivot.rotation.x = -0.35 + Math.sin(t) * 0.28;
      rightArmPivot.rotation.x = -0.35 + Math.cos(t) * 0.28;
      leftArmPivot.rotation.z = -0.32;
      rightArmPivot.rotation.z = 0.32;
      leftLegPivot.rotation.x = Math.sin(t) * 0.22;
      rightLegPivot.rotation.x = -Math.sin(t) * 0.22;
    }
  } else if (player.flyMode) {
    // Postura de voo com leve inclinação para frente conforme deslocamento
    const hoverT = elapsedSec * 3.0;
    const moveFactor = hasMoveInput ? (isSprint ? 1.0 : 0.65) : 0.0;
    const targetLean = -0.38 * moveFactor;
    hipGroup.rotation.x += (targetLean - hipGroup.rotation.x) * (1 - Math.exp(-10 * dt));
    hipGroup.position.y = 0.84 + Math.sin(hoverT) * 0.04;
    headGroup.rotation.x = -hipGroup.rotation.x * 0.55;
    leftArmPivot.rotation.x = 0.28 * moveFactor + Math.sin(hoverT) * 0.05;
    rightArmPivot.rotation.x = 0.28 * moveFactor - Math.sin(hoverT) * 0.05;
    leftArmPivot.rotation.z = -0.18 - 0.14 * moveFactor;
    rightArmPivot.rotation.z = 0.18 + 0.14 * moveFactor;
    leftLegPivot.rotation.x = -0.15 * moveFactor + 0.12;
    rightLegPivot.rotation.x = -0.28 * moveFactor - 0.05;
  } else if (player.activeLadder) {
    // Subida/descida animada sincronizada com a altura na escada do refletor
    const phase = player.position.y * 4.2;
    const armWave = Math.sin(phase);
    const legWave = Math.cos(phase);
    hipGroup.position.y = 0.84;
    hipGroup.rotation.x += (0.04 - hipGroup.rotation.x) * (1 - Math.exp(-12 * dt));
    headGroup.rotation.x = -0.22;
    leftArmPivot.rotation.x = -1.65 + armWave * 0.45;
    rightArmPivot.rotation.x = -1.65 - armWave * 0.45;
    leftArmPivot.rotation.z = -0.10;
    rightArmPivot.rotation.z = 0.10;
    leftLegPivot.rotation.x = -0.25 + legWave * 0.42;
    rightLegPivot.rotation.x = -0.25 - legWave * 0.42;
  } else if (!player.onGround) {
    // No ar (pulo / descida)
    hipGroup.rotation.x += (-0.08 - hipGroup.rotation.x) * (1 - Math.exp(-10 * dt));
    hipGroup.position.y = 0.84;
    headGroup.rotation.x = 0.04;
    leftArmPivot.rotation.x = -0.45;
    rightArmPivot.rotation.x = 0.35;
    leftArmPivot.rotation.z = -0.26;
    rightArmPivot.rotation.z = 0.26;
    leftLegPivot.rotation.x = 0.42;
    rightLegPivot.rotation.x = -0.32;
  } else if (hasMoveInput) {
    // Caminhada ou corrida na malha do estádio
    const strideRate = isSprint ? 13.5 : 8.5;
    const swingAmp = isSprint ? 0.82 : 0.54;
    player.avatarAnimTime += dt * strideRate;
    const s = Math.sin(player.avatarAnimTime);
    const bounce = Math.abs(Math.cos(player.avatarAnimTime)) * (isSprint ? 0.055 : 0.032);
    hipGroup.position.y = 0.84 + bounce;
    hipGroup.rotation.x += ((isSprint ? -0.14 : -0.04) - hipGroup.rotation.x) * (1 - Math.exp(-12 * dt));
    headGroup.rotation.x = isSprint ? 0.08 : 0.02;
    leftLegPivot.rotation.x = s * swingAmp;
    rightLegPivot.rotation.x = -s * swingAmp;
    leftArmPivot.rotation.x = -s * (swingAmp * 0.85);
    rightArmPivot.rotation.x = s * (swingAmp * 0.85);
    leftArmPivot.rotation.z = -0.08;
    rightArmPivot.rotation.z = 0.08;
  } else {
    // Parado com respiração leve
    const settle = 1 - Math.exp(-12 * dt);
    hipGroup.position.y = 0.84 + Math.sin(elapsedSec * 2.0) * 0.012;
    hipGroup.rotation.x += (0 - hipGroup.rotation.x) * settle;
    headGroup.rotation.x += (0 - headGroup.rotation.x) * settle;
    leftLegPivot.rotation.x += (0 - leftLegPivot.rotation.x) * settle;
    rightLegPivot.rotation.x += (0 - rightLegPivot.rotation.x) * settle;
    leftArmPivot.rotation.x += (0 - leftArmPivot.rotation.x) * settle;
    rightArmPivot.rotation.x += (0 - rightArmPivot.rotation.x) * settle;
    leftArmPivot.rotation.z += (-0.07 - leftArmPivot.rotation.z) * settle;
    rightArmPivot.rotation.z += (0.07 - rightArmPivot.rotation.z) * settle;
  }
}

const boomRaycaster = new THREE.Raycaster();
boomRaycaster.firstHitOnly = true;
const _boomOrigin = new THREE.Vector3();
const _boomDir = new THREE.Vector3();
const _boomShoulderDir = new THREE.Vector3();
const _boomHits = [];

function castCameraBoomRay(origin, dir, maxDist) {
  boomRaycaster.set(origin, dir);
  boomRaycaster.near = 0.05;
  boomRaycaster.far = maxDist;
  _boomHits.length = 0;
  const ray = boomRaycaster.ray;
  for (let i = 0; i < colliderMeshes.length; i++) {
    const mesh = colliderMeshes[i];
    if (!mesh.visible) continue;
    const box = mesh.userData.worldBox;
    if (box && !ray.intersectsBox(box)) continue;
    boomRaycaster.intersectObject(mesh, false, _boomHits);
  }
  if (_boomHits.length === 0) return Infinity;
  let closest = Infinity;
  for (let i = 0; i < _boomHits.length; i++) {
    if (_boomHits[i].distance < closest) closest = _boomHits[i].distance;
  }
  return closest;
}

function updateThirdPersonCamera(dt, cameraRoll) {
  const pivotH = player.inWater ? SWIM_EYE_HEIGHT + 0.18 : 1.48;
  _boomOrigin.set(player.position.x, player.position.y + pivotH + player.visualStepOffset, player.position.z);

  // Deslocamento lateral suave para o ombro direito (evitando atravessar paredes)
  _boomShoulderDir.set(Math.cos(player.yaw), 0, -Math.sin(player.yaw));
  const shoulderHit = castCameraBoomRay(_boomOrigin, _boomShoulderDir, THIRD_PERSON_SHOULDER_OFFSET + 0.24);
  const shoulderShift =
    shoulderHit < Infinity
      ? Math.max(0, Math.min(THIRD_PERSON_SHOULDER_OFFSET, shoulderHit - 0.24))
      : THIRD_PERSON_SHOULDER_OFFSET;
  _boomOrigin.addScaledVector(_boomShoulderDir, shoulderShift);

  // Direção oposta ao olhar da câmera
  const cp = Math.cos(player.pitch);
  _boomDir
    .set(Math.sin(player.yaw) * cp, -Math.sin(player.pitch), Math.cos(player.yaw) * cp)
    .normalize();

  const hitDist = castCameraBoomRay(_boomOrigin, _boomDir, player.targetBoomDist + 0.35);
  const allowedDist =
    hitDist < Infinity
      ? Math.max(0.52, Math.min(player.targetBoomDist, hitDist - 0.28))
      : player.targetBoomDist;

  const boomLerp =
    allowedDist < player.cameraBoomDist
      ? 1 - Math.exp(-28 * dt)
      : 1 - Math.exp(-10 * dt);
  player.cameraBoomDist += (allowedDist - player.cameraBoomDist) * boomLerp;

  camera.position.copy(_boomOrigin).addScaledVector(_boomDir, player.cameraBoomDist);

  // Garante que a câmera não afunde abaixo do piso em níveis baixos
  if (!player.flyMode && !player.inWater && camera.position.y < 1.8) {
    const floorY = getGroundFloorY(camera.position.x, camera.position.z, camera.position.y, false);
    if (camera.position.y < floorY + 0.26) {
      camera.position.y = floorY + 0.26;
    }
  }

  camera.rotation.set(player.pitch, player.yaw, cameraRoll * 0.35, 'YXZ');

  if (playerAvatar) {
    // Oculta o avatar apenas se a câmera for espremida muito perto da cabeça contra uma parede
    playerAvatar.root.visible = player.cameraBoomDist >= 0.72;
  }
}

function getCompassLabel(yaw) {
  // Direção horizontal da câmera: (-sin(yaw), -cos(yaw)) onde -Z = Norte, +X = Leste, +Z = Sul, -X = Oeste
  const fx = -Math.sin(yaw);
  const fz = -Math.cos(yaw);
  const deg = ((Math.atan2(fx, -fz) * 180) / Math.PI + 360) % 360;
  if (deg >= 337.5 || deg < 22.5) return 'Norte (Arq. Norte / Prédios)';
  if (deg < 67.5) return 'Nordeste (Posto / Ambulância)';
  if (deg < 112.5) return 'Leste (Arq. Leste / Canal)';
  if (deg < 157.5) return 'Sudeste (Av. JK / Curva SE)';
  if (deg < 202.5) return 'Sul (A Maior e Mais Fiel)';
  if (deg < 247.5) return 'Sudoeste (Entrada / Butuí)';
  if (deg < 292.5) return 'Oeste (Pavilhão / R. João Pessoa)';
  return 'Noroeste (Cabines / 7 de Setembro)';
}

// ---------------------------------------------------------------------------
// Lazy Loading + 3 Níveis de LOD + Frustum/Distance Culling para Cadeiras
// ---------------------------------------------------------------------------
const pavChairState = {
  loadStarted: false,
  loaded: false,
  lod0Mesh: null,
  lod1Mesh: null,
  lod2Mesh: null,
  matrices: [],
  centers: null,
  lastCamPos: new THREE.Vector3(1e9, 1e9, 1e9),
  lastCamQuat: new THREE.Quaternion(),
  needsForceUpdate: false,
};

const _chairProjScreen = new THREE.Matrix4();
const _chairFrustum = new THREE.Frustum();
const _chairSphere = new THREE.Sphere(new THREE.Vector3(), 0.68);
const _chairTmpPos = new THREE.Vector3();

function createChairPBRMaterial(baseMat) {
  const chairMat = baseMat.clone();
  chairMat.side = THREE.DoubleSide;
  chairMat.roughness = 0.36;
  chairMat.metalness = 0.24;
  chairMat.envMapIntensity = 1.45;
  const grainCanvas = document.createElement('canvas');
  grainCanvas.width = 128;
  grainCanvas.height = 128;
  const gCtx = grainCanvas.getContext('2d');
  const gImg = gCtx.createImageData(128, 128);
  for (let p = 0; p < gImg.data.length; p += 4) {
    const v = 118 + Math.floor(Math.random() * 20);
    gImg.data[p] = v;
    gImg.data[p + 1] = v;
    gImg.data[p + 2] = v;
    gImg.data[p + 3] = 255;
  }
  gCtx.putImageData(gImg, 0, 0);
  const grainTex = new THREE.CanvasTexture(grainCanvas);
  grainTex.wrapS = THREE.RepeatWrapping;
  grainTex.wrapT = THREE.RepeatWrapping;
  grainTex.repeat.set(3, 3);
  chairMat.bumpMap = grainTex;
  chairMat.bumpScale = 0.0022;
  chairMat.needsUpdate = true;
  return chairMat;
}

function loadPavSocialChairsLazy() {
  if (pavChairState.loadStarted) return;
  pavChairState.loadStarted = true;
  loader.load(
    CHAIRS_URL,
    (chairsGltf) => {
      const root = chairsGltf.scene;
      root.scale.setScalar(STADIUM_SCALE);
      root.updateMatrixWorld(true);

      let lod0Geo = null;
      let lod1Geo = null;
      let lod2Geo = null;
      let rawMat = null;
      const nodes = [];

      root.traverse((child) => {
        if (!child.isMesh) return;
        if (child.name === 'Pav_Chair_Proto_LOD1') {
          lod1Geo = child.geometry;
          if (!rawMat) rawMat = Array.isArray(child.material) ? child.material[0] : child.material;
        } else if (child.name === 'Pav_Chair_Proto_LOD2') {
          lod2Geo = child.geometry;
          if (!rawMat) rawMat = Array.isArray(child.material) ? child.material[0] : child.material;
        } else if (child.name && child.name.startsWith('NoCollide_Pav_Chair_')) {
          if (!lod0Geo) lod0Geo = child.geometry;
          if (!rawMat) rawMat = Array.isArray(child.material) ? child.material[0] : child.material;
          nodes.push(child);
        }
      });

      if (!lod0Geo || !rawMat || nodes.length === 0) return;
      if (!lod1Geo) lod1Geo = lod0Geo;
      if (!lod2Geo) lod2Geo = lod1Geo;

      const chairMat = createChairPBRMaterial(rawMat);
      if (lod0Geo.attributes && lod0Geo.attributes.color) {
        chairMat.vertexColors = true;
      }
      registerLitMaterial(chairMat);

      const count = nodes.length;
      const matrices = new Array(count);
      const centers = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const mw = nodes[i].matrixWorld.clone();
        matrices[i] = mw;
        _chairTmpPos.setFromMatrixPosition(mw);
        centers[i * 3] = _chairTmpPos.x;
        centers[i * 3 + 1] = _chairTmpPos.y + 0.45;
        centers[i * 3 + 2] = _chairTmpPos.z;
      }

      // Adia criação dos pools em 1 frame para zero engasgo após o download
      requestAnimationFrame(() => {
        const makePool = (poolName, geo, castShadow) => {
          const im = new THREE.InstancedMesh(geo, chairMat, count);
          im.name = poolName;
          im.count = 0;
          im.visible = false;
          im.frustumCulled = false;
          im.castShadow = castShadow;
          im.receiveShadow = true;
          scene.add(im);
          return im;
        };

        pavChairState.matrices = matrices;
        pavChairState.centers = centers;
        pavChairState.lod0Mesh = makePool('Pav_Chairs_LOD0', lod0Geo, true);
        pavChairState.lod1Mesh = makePool('Pav_Chairs_LOD1', lod1Geo, false);
        pavChairState.lod2Mesh = makePool('Pav_Chairs_LOD2', lod2Geo, false);
        pavChairState.loaded = true;
        pavChairState.needsForceUpdate = true;
        updatePavChairLODs(true);
        markShadowsDirty();
      });
    },
    undefined,
    () => {
      pavChairState.loadStarted = false;
    }
  );
}

function scheduleLazyChairLoad() {
  if (pavChairState.loadStarted) return;
  if (typeof window.requestIdleCallback === 'function') {
    window.requestIdleCallback(() => loadPavSocialChairsLazy(), { timeout: 1400 });
  } else {
    setTimeout(loadPavSocialChairsLazy, 600);
  }
}

function updatePavChairLODs(force = false) {
  if (!pavChairState.loaded) return;
  const camPos = camera.position;
  const camQuat = camera.quaternion;
  const movedSq = camPos.distanceToSquared(pavChairState.lastCamPos);
  const rotDiff = 1.0 - Math.abs(camQuat.dot(pavChairState.lastCamQuat));
  if (!force && !pavChairState.needsForceUpdate && movedSq < 0.1225 && rotDiff < 0.00035) {
    return;
  }

  pavChairState.needsForceUpdate = false;
  pavChairState.lastCamPos.copy(camPos);
  pavChairState.lastCamQuat.copy(camQuat);

  camera.updateMatrixWorld();
  _chairProjScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  _chairFrustum.setFromProjectionMatrix(_chairProjScreen);

  const { matrices, centers, lod0Mesh, lod1Mesh, lod2Mesh } = pavChairState;
  const count = matrices.length;
  let n0 = 0;
  let n1 = 0;
  let n2 = 0;

  const q = QUALITY_PRESETS[currentQualityKey];
  const maxDistSq = q.chairMaxDistSq;
  const lod0DistSq = q.chairLod0DistSq;

  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    _chairSphere.center.set(centers[i3], centers[i3 + 1], centers[i3 + 2]);
    if (!_chairFrustum.intersectsSphere(_chairSphere)) continue;

    const d2 = _chairSphere.center.distanceToSquared(camPos);
    if (d2 > maxDistSq) continue;
    if (d2 <= lod0DistSq) {
      lod0Mesh.setMatrixAt(n0++, matrices[i]); // Hero detalhada + sombra
    } else if (d2 <= 2304) {
      lod1Mesh.setMatrixAt(n1++, matrices[i]); // LOD médio
    } else {
      lod2Mesh.setMatrixAt(n2++, matrices[i]); // Proxy ultra-leve (~60 tris)
    }
  }

  lod0Mesh.count = n0;
  lod0Mesh.visible = n0 > 0;
  if (n0 > 0) lod0Mesh.instanceMatrix.needsUpdate = true;

  lod1Mesh.count = n1;
  lod1Mesh.visible = n1 > 0;
  if (n1 > 0) lod1Mesh.instanceMatrix.needsUpdate = true;

  lod2Mesh.count = n2;
  lod2Mesh.visible = n2 > 0;
  if (n2 > 0) lod2Mesh.instanceMatrix.needsUpdate = true;
}

// Loop principal
const clock = new THREE.Clock();
let fpsFrames = 0;
let fpsTimer = 0;

function animate() {
  requestAnimationFrame(animate);

  const dt = Math.min(clock.getDelta(), 0.05);
  const nowSec = performance.now() * 0.001;

  // Anima superfície da água do Canal do Pepino, nuvens, vento e bolhas subaquáticas
  skyUniforms.uTime.value = nowSec;
  windUniforms.uWindTime.value = nowSec;
  waterUniforms.uTime.value = nowSec;
  waterUniforms.uPlayerPos.value.copy(player.position);
  waterUniforms.uPlayerRipple.value = player.waterRipple;
  updateRainSystem(dt);

  if (underwaterBubbles && underwaterBubbles.visible && bubbleBaseOffsets) {
    const attr = underwaterBubbles.geometry.getAttribute('position');
    const spanY = WATER_SURFACE_Y - CANAL_BED_Y;
    for (let i = 0; i < bubbleBaseOffsets.length; i++) {
      const b = bubbleBaseOffsets[i];
      const relY = ((b.oy + nowSec * b.speed) % spanY);
      const bx = player.position.x + b.ox + Math.sin(nowSec * 1.8 + b.phase) * 0.14;
      const by = CANAL_BED_Y + relY;
      const bz = player.position.z + b.oz + Math.cos(nowSec * 1.5 + b.phase) * 0.14;
      attr.setXYZ(i, bx, by, bz);
    }
    attr.needsUpdate = true;
  }

  if (modelLoaded) {
    if (!isPlaying) {
      // Movimento suave de câmera no menu inicial antes de entrar
      const t = performance.now() * 0.00018;
      camera.position.set(
        Math.cos(t) * 86,
        36,
        Math.sin(t) * 74
      );
      camera.lookAt(0, 4, 0);
    } else {
      updatePlayer(dt);
      updateInteractiveDoors(dt);
      updateLadderProximity();
    }
  }

  if (cadastreLabelsGroup) {
    cadastreLabelsGroup.visible = modelLoaded && isPlaying && (player.flyMode || camera.position.y > 10.5);
  }

  camera.updateMatrixWorld();
  skyUniforms.uInvProj.value.copy(camera.projectionMatrixInverse);
  skyUniforms.uCamWorld.value.copy(camera.matrixWorld);
  updateSceneDistanceCulling(false);
  updatePavChairLODs(false);

  if (csm && modelLoaded) {
    shadowFramesElapsed++;
    const q = QUALITY_PRESETS[currentQualityKey];
    const camMovedSq = camera.position.distanceToSquared(lastShadowCamPos);
    const quatDot = Math.abs(camera.quaternion.dot(lastShadowCamQuat));
    const camChanged = camMovedSq > 0.09 || quatDot < 0.9996;
    if (shadowsDirty || (camChanged && shadowFramesElapsed >= q.shadowUpdateInterval)) {
      csm.update();
      renderer.shadowMap.needsUpdate = true;
      shadowsDirty = false;
      shadowFramesElapsed = 0;
      lastShadowCamPos.copy(camera.position);
      lastShadowCamQuat.copy(camera.quaternion);
    }
  }

  if (composer) {
    composer.render();
  } else {
    renderer.render(scene, camera);
  }

  // Atualiza indicadores do HUD
  fpsFrames++;
  fpsTimer += dt;
  if (fpsTimer >= 0.35) {
    const fps = Math.round(fpsFrames / fpsTimer);
    fpsIndicator.textContent = `${fps} FPS`;
    coordsIndicator.textContent = `X: ${player.position.x.toFixed(1)} | Y: ${player.position.y.toFixed(1)} | Z: ${player.position.z.toFixed(1)}`;
    if (compassIndicator) {
      compassIndicator.textContent = `Direção: ${getCompassLabel(player.yaw)}`;
    }
    fpsFrames = 0;
    fpsTimer = 0;
  }
}

animate();
