import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  computeBoundsTree,
  disposeBoundsTree,
  acceleratedRaycast,
} from 'three-mesh-bvh';

// Ativa aceleração BVH nativa no Three.js
THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

const MODEL_URL = '/Estadio_Bento_Freitas_Blender.glb?v=35';
const STADIUM_SCALE = 1.0; // Modelo do Blender já em escala real (1 unidade = 1 metro)

// Física do jogador (em metros)
const PLAYER_RADIUS = 0.42;
const PLAYER_HEIGHT = 1.78;
const EYE_HEIGHT = 1.65;
const WALK_SPEED = 7.0;
const SPRINT_SPEED = 16.0;
const FLY_SPEED = 20.0;
const FLY_SPRINT_SPEED = 45.0;
const JUMP_SPEED = 8.2;
const GRAVITY = 22.0;
const PHYSICS_STEPS = 5;

// Elementos de UI
const canvas = document.getElementById('game-canvas');
const loadingScreen = document.getElementById('loading-screen');
const loadingStatus = document.getElementById('loading-status');
const progressBar = document.getElementById('progress-bar');
const progressPercent = document.getElementById('progress-percent');
const menuScreen = document.getElementById('menu-screen');
const playBtn = document.getElementById('play-btn');
const hud = document.getElementById('hud');
const hudHints = document.getElementById('hud-hints');
const modeIndicator = document.getElementById('mode-indicator');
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
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  72,
  window.innerWidth / window.innerHeight,
  0.15,
  1500
);
camera.rotation.order = 'YXZ';

// Ambiente PBR sutil para realçar materiais do modelo GLB
const pmremGenerator = new THREE.PMREMGenerator(renderer);
scene.environment = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.45;

// Céu procedural (Shader Dome)
const skyUniforms = {
  topColor: { value: new THREE.Color(0x1e2952) },
  horizonColor: { value: new THREE.Color(0xf97316) },
  bottomColor: { value: new THREE.Color(0x1f1924) },
  sunDirection: { value: new THREE.Vector3(0.6, 0.22, -0.76).normalize() },
  sunColor: { value: new THREE.Color(0xffd2a6) },
  sunSize: { value: 0.9985 },
};

const skyMaterial = new THREE.ShaderMaterial({
  uniforms: skyUniforms,
  side: THREE.BackSide,
  depthWrite: false,
  vertexShader: `
    varying vec3 vWorldDir;
    void main() {
      vec4 worldPos = modelMatrix * vec4(position, 1.0);
      vWorldDir = normalize(position);
      gl_Position = projectionMatrix * viewMatrix * worldPos;
    }
  `,
  fragmentShader: `
    uniform vec3 topColor;
    uniform vec3 horizonColor;
    uniform vec3 bottomColor;
    uniform vec3 sunDirection;
    uniform vec3 sunColor;
    uniform float sunSize;
    varying vec3 vWorldDir;

    void main() {
      vec3 dir = normalize(vWorldDir);
      float h = dir.y;
      vec3 col = mix(horizonColor, topColor, pow(max(h, 0.0), 0.55));
      col = mix(col, bottomColor, pow(max(-h, 0.0), 0.6));

      float sunDot = max(dot(dir, normalize(sunDirection)), 0.0);
      float sunGlow = pow(sunDot, 28.0) * 0.45;
      float sunDisc = smoothstep(sunSize, sunSize + 0.0008, sunDot);
      col += sunColor * (sunGlow + sunDisc * 1.4);

      gl_FragColor = vec4(col, 1.0);
    }
  `,
});

const skyDome = new THREE.Mesh(new THREE.SphereGeometry(900, 32, 20), skyMaterial);
scene.add(skyDome);

// Luzes principais
const hemiLight = new THREE.HemisphereLight(0xffdcb8, 0x2d3a2e, 1.1);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xffb88c, 2.2);
sunLight.position.set(140, 75, -160);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(2048, 2048);
sunLight.shadow.camera.near = 20;
sunLight.shadow.camera.far = 550;
sunLight.shadow.camera.left = -210;
sunLight.shadow.camera.right = 210;
sunLight.shadow.camera.top = 210;
sunLight.shadow.camera.bottom = -210;
sunLight.shadow.bias = -0.0005;
sunLight.shadow.normalBias = 0.04;
scene.add(sunLight);

const fillLight = new THREE.DirectionalLight(0x88b4ff, 0.55);
fillLight.position.set(-120, 60, 120);
scene.add(fillLight);

// Refletores noturnos do estádio
const floodLights = [];
const floodPositions = [
  [75, 48, 65],
  [-75, 48, 65],
  [75, 48, -65],
  [-75, 48, -65],
];
for (const [fx, fy, fz] of floodPositions) {
  const light = new THREE.PointLight(0xfff4e0, 0, 260, 1.2);
  light.position.set(fx, fy, fz);
  scene.add(light);
  floodLights.push(light);
}

// Presets de iluminação / horário
const TIME_PRESETS = [
  {
    name: 'Pôr do Sol',
    topColor: 0x1b264f,
    horizonColor: 0xe86b3a,
    bottomColor: 0x1e1620,
    sunDir: new THREE.Vector3(0.62, 0.22, -0.75).normalize(),
    sunColor: 0xffd09b,
    sunLightColor: 0xffae78,
    sunIntensity: 2.35,
    hemiSky: 0xffcfa8,
    hemiGround: 0x2a312c,
    hemiIntensity: 1.05,
    fillIntensity: 0.55,
    floodIntensity: 0,
    fogColor: 0x5c3a3a,
    fogDensity: 0.0011,
    exposure: 1.08,
    envIntensity: 0.45,
  },
  {
    name: 'Dia Ensolarado',
    topColor: 0x2563eb,
    horizonColor: 0xbfdbfe,
    bottomColor: 0x334155,
    sunDir: new THREE.Vector3(0.42, 0.82, -0.38).normalize(),
    sunColor: 0xfff8dc,
    sunLightColor: 0xfff6e5,
    sunIntensity: 2.6,
    hemiSky: 0xdbeafe,
    hemiGround: 0x3b4d38,
    hemiIntensity: 1.25,
    fillIntensity: 0.65,
    floodIntensity: 0,
    fogColor: 0xcbdcf5,
    fogDensity: 0.0007,
    exposure: 1.02,
    envIntensity: 0.55,
  },
  {
    name: 'Noite de Jogo',
    topColor: 0x050914,
    horizonColor: 0x16223d,
    bottomColor: 0x05070d,
    sunDir: new THREE.Vector3(-0.5, 0.55, 0.66).normalize(),
    sunColor: 0x94a3b8,
    sunLightColor: 0x7da2d6,
    sunIntensity: 0.75,
    hemiSky: 0x3b5280,
    hemiGround: 0x15201c,
    hemiIntensity: 0.75,
    fillIntensity: 0.35,
    floodIntensity: 680,
    fogColor: 0x0d1526,
    fogDensity: 0.0014,
    exposure: 1.15,
    envIntensity: 0.25,
  },
];

let currentPresetIndex = 0;

function applyTimePreset(index, notify = false) {
  currentPresetIndex = (index + TIME_PRESETS.length) % TIME_PRESETS.length;
  const p = TIME_PRESETS[currentPresetIndex];

  skyUniforms.topColor.value.setHex(p.topColor);
  skyUniforms.horizonColor.value.setHex(p.horizonColor);
  skyUniforms.bottomColor.value.setHex(p.bottomColor);
  skyUniforms.sunDirection.value.copy(p.sunDir);
  skyUniforms.sunColor.value.setHex(p.sunColor);

  sunLight.color.setHex(p.sunLightColor);
  sunLight.intensity = p.sunIntensity;
  sunLight.position.copy(p.sunDir).multiplyScalar(220);

  hemiLight.color.setHex(p.hemiSky);
  hemiLight.groundColor.setHex(p.hemiGround);
  hemiLight.intensity = p.hemiIntensity;

  fillLight.intensity = p.fillIntensity;

  for (const fl of floodLights) {
    fl.intensity = p.floodIntensity;
  }

  scene.fog = new THREE.FogExp2(p.fogColor, p.fogDensity);
  renderer.toneMappingExposure = p.exposure;
  scene.environmentIntensity = p.envIntensity;

  timeIndicator.textContent = `Clima: ${p.name}`;
  if (notify) showToast(`Horário alterado: ${p.name}`);
}

applyTimePreset(0, false);

// Estado do cenário e colisores
const colliderMeshes = [];
const stadiumBounds = new THREE.Box3();
const stadiumSize = new THREE.Vector3();
const stadiumCenter = new THREE.Vector3();
let modelLoaded = false;

// Estado do jogador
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
  bobTimer: 0,
  stepAccum: 0,
};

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

// Raycast vertical para encontrar altura exata do piso/arquibancada no modelo GLB
const downRaycaster = new THREE.Raycaster();
const downDir = new THREE.Vector3(0, -1, 0);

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
}

function teleportTo(preset, notify = true) {
  if (!modelLoaded) return;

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
  }
}

function setFlyMode(enabled, notify = true) {
  player.flyMode = enabled;
  player.velocity.set(0, 0, 0);
  const mobile = isTouchViewport();
  modeIndicator.textContent = enabled
    ? (mobile ? 'Modo: Voando' : 'Modo: Voando (F)')
    : 'Modo: Caminhando';
  if (touchFlyBtn) touchFlyBtn.classList.toggle('active', enabled);
  if (touchJumpBtn) touchJumpBtn.textContent = enabled ? 'Subir' : 'Pular';
  if (touchDescendBtn) touchDescendBtn.classList.toggle('hidden', !enabled);
  if (notify) {
    showToast(
      enabled
        ? (mobile ? 'Modo Voo ativado (use Subir e Descer)' : 'Modo Voo ativado (Espaço sobe, C/Ctrl desce)')
        : 'Modo Caminhada ativado'
    );
  }
}

// Carregamento do modelo GLB exato da pasta raiz
const loader = new GLTFLoader();
const maxAnisotropy = renderer.capabilities.getMaxAnisotropy();

function setLoadingUI(text, percent) {
  loadingStatus.textContent = text;
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  progressBar.style.width = `${clamped}%`;
  progressPercent.textContent = `${clamped}%`;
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
        const mats = Array.isArray(child.material) ? child.material : [child.material];
        for (const mat of mats) {
          if (!mat) continue;
          // Melhora nitidez das texturas em ângulos rasantes sem alterar a aparência original
          for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap']) {
            if (mat[key]) {
              mat[key].anisotropy = maxAnisotropy;
            }
          }
          // Garante visibilidade de superfícies finas vistas por dentro/fora
          mat.side = THREE.DoubleSide;
          mat.needsUpdate = true;
        }
      }
    });

    scene.add(stadium);
    stadiumBounds.setFromObject(stadium);
    stadiumBounds.getSize(stadiumSize);
    stadiumBounds.getCenter(stadiumCenter);

    // Posiciona refletores noturnos nas 3 torres reais + fileira na cobertura do Pavilhão Social
    const corners = [
      [62, 36, -4],   // Torre NE (Leste-Norte)
      [44, 36, 48],   // Torre SE (Leste-Sul)
      [-31, 36, -39], // Torre NW (Oeste-Norte)
      [-52, 20, 26],  // Refletores na cobertura do Pavilhão Social (SW)
    ];
    floodLights.forEach((light, i) => {
      light.position.set(...corners[i]);
    });

    // Constrói árvore BVH para colisão em tempo real na malha exata do GLB (ignorando NoCollide_ como copas/redes)
    setLoadingUI('Construindo malha de colisão exata (BVH)...', 88);
    await new Promise((r) => setTimeout(r, 40));

    for (let i = 0; i < meshes.length; i++) {
      const mesh = meshes[i];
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

    modelLoaded = true;
    setLoadingUI('Estádio pronto!', 100);

    // Posiciona jogador no centro do gramado
    teleportTo('center', false);

    setTimeout(() => {
      loadingScreen.classList.add('hidden');
      menuScreen.classList.remove('hidden');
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
  hud.classList.add('hidden');
  updateTouchControlsVisibility();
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

if (touchTimeBtn) {
  touchTimeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    applyTimePreset(currentPresetIndex + 1, true);
  });
}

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
canvas.addEventListener('pointerdown', (e) => {
  if (!isPlaying || isPointerLocked) return;
  if (e.pointerType === 'mouse' && e.button !== 0) return;
  if (e.pointerId === touchInput.joyPointerId) return;
  isDraggingLook = true;
  lookPointerId = e.pointerId;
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
  } else if (e.code === 'KeyT' && !e.repeat) {
    applyTimePreset(currentPresetIndex + 1, true);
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
  }
});

window.addEventListener('keyup', (e) => {
  keys.delete(e.code);
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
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

  if (player.flyMode) {
    const speed = isSprint ? FLY_SPRINT_SPEED : FLY_SPEED;
    const step = speed * dt;
    player.position.addScaledVector(moveVec, step);
    if (isPlaying && isJump) player.position.y += step;
    if (isPlaying && isDescend) player.position.y -= step;
    player.onGround = false;
  } else {
    const speed = isSprint ? SPRINT_SPEED : WALK_SPEED;

    // Pulo
    if (isPlaying && isJump && player.onGround) {
      player.velocity.y = JUMP_SPEED;
      player.onGround = false;
    }

    // Substeps para colisão precisa com degraus, paredes e arquibancadas
    const subDt = dt / PHYSICS_STEPS;
    let groundedThisFrame = false;

    for (let s = 0; s < PHYSICS_STEPS; s++) {
      // Gravidade
      player.velocity.y -= GRAVITY * subDt;

      // Movimento horizontal + vertical
      player.position.x += moveVec.x * speed * subDt;
      player.position.z += moveVec.z * speed * subDt;
      player.position.y += player.velocity.y * subDt;

      const hitGround = resolveCollisions();
      if (hitGround && player.velocity.y <= 0) {
        player.velocity.y = 0;
        groundedThisFrame = true;
      }
    }

    player.onGround = groundedThisFrame;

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
  }

  // Atualiza câmera em primeira pessoa
  const bobOffset =
    !player.flyMode && player.onGround && hasHorizontalInput
      ? Math.sin(player.bobTimer) * (isSprint ? 0.065 : 0.038)
      : 0;

  camera.position.set(
    player.position.x,
    player.position.y + EYE_HEIGHT + bobOffset,
    player.position.z
  );
  camera.rotation.set(player.pitch, player.yaw, 0, 'YXZ');

  // Mantém o sky dome sempre centrado na câmera
  skyDome.position.copy(camera.position);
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

// Loop principal
const clock = new THREE.Clock();
let fpsFrames = 0;
let fpsTimer = 0;

function animate() {
  requestAnimationFrame(animate);

  const dt = Math.min(clock.getDelta(), 0.05);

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
      skyDome.position.copy(camera.position);
    } else {
      updatePlayer(dt);
    }
  }

  renderer.render(scene, camera);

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
