// Webcam hand tracking: joins your fingertips with glowing lines.
//
// Each frame:  video frame -> MediaPipe finds 21 points per hand -> draw on a canvas.
// The video is processed in the browser and is not uploaded.

// ---------- Settings to play with ----------
const COLOURS = ["#ff9f43", "#ffe066", "#5ef08a", "#4dd8ff", "#c77dff"]; // thumb .. little finger
const HAND_COLOURS = ["#ffe066", "#ff6bd6"]; // left-hand and right-hand side of the screen
const SMOOTHING = 0.45; // 0 = raw and jittery, 0.9 = very smooth but laggy
const SPARKS = true;

// ---------- MediaPipe (version pinned so an update can't break the app) ----------
const LIB = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0";
const MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Point numbers: 0 is the wrist, then four per finger running from base to tip.
const TIPS = [4, 8, 12, 16, 20];
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("stage");
const ctx = canvas.getContext("2d");

let landmarker = null;
let running = false;
let stream = null;
let hands = []; // hands in the latest frame, left to right, points in pixels
let sparks = [];
let lastVideoTime = -1;
let frameTimes = [];
let blackSince = null;

// ---------- Start-up ----------
async function loadModel() {
  const { FilesetResolver, HandLandmarker } = await import(`${LIB}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${LIB}/wasm`);
  const create = (delegate) =>
    HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODEL, delegate },
      runningMode: "VIDEO",
      numHands: 2,
    });
  try {
    return await create("GPU");
  } catch (err) {
    console.warn("GPU not available, using the CPU instead", err);
    return await create("CPU");
  }
}

function say(text, isError = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", isError);
}

function explainCameraError(err) {
  const reasons = {
    NotAllowedError:
      "The camera is blocked. Click the camera icon in the address bar and allow it, then check Windows Settings > Privacy > Camera.",
    NotFoundError:
      "The browser can't see any camera. Windows hasn't detected the webcam: try another USB port, then look in Device Manager.",
    NotReadableError:
      "The camera was found but wouldn't start. Usually another program is using it, or the driver has failed. Close other camera apps, then unplug and replug it.",
    AbortError: "The camera stopped while starting. Unplug it, plug it back in and try again.",
  };
  return `${reasons[err.name] ?? "The camera didn't start."}\n(${err.name}: ${err.message})`;
}

async function startCamera(deviceId) {
  stop();
  say("Starting the camera…");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
      },
    });
    video.srcObject = stream;
    $("mirror").checked = true;
    await video.play();
    await listCameras();
    begin();
  } catch (err) {
    console.error(err);
    stop();
    say(explainCameraError(err), true);
  }
}

async function startFile(file) {
  stop();
  try {
    video.srcObject = null;
    video.src = URL.createObjectURL(file);
    video.loop = true;
    $("mirror").checked = false;
    await video.play();
    begin();
  } catch (err) {
    console.error(err);
    stop();
    say("That video wouldn't play. Try an MP4 (H.264) file.", true);
  }
}

async function listCameras() {
  const all = await navigator.mediaDevices.enumerateDevices();
  const current = stream?.getVideoTracks()[0]?.getSettings().deviceId;
  $("cameras").replaceChildren(
    ...all
      .filter((d) => d.kind === "videoinput")
      .map((d, i) => new Option(d.label || `Camera ${i + 1}`, d.deviceId, false, d.deviceId === current)),
  );
}

function begin() {
  running = true;
  hands = [];
  sparks = [];
  frameTimes = [];
  lastVideoTime = -1;
  blackSince = null;
  $("start").hidden = true;
  $("stats").hidden = false;
  $("controls").hidden = false;
  $("cameras").parentElement.hidden = !stream;
  requestAnimationFrame(loop);
}

function stop() {
  running = false;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.pause();
  if (video.src) URL.revokeObjectURL(video.src);
  video.removeAttribute("src");
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("start").hidden = false;
  $("stats").hidden = true;
  $("controls").hidden = true;
  say("Ready.");
}

// ---------- Main loop ----------
function loop(now) {
  if (!running) return;
  // Only run the model when the camera has delivered a new frame.
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }
    const result = landmarker.detectForVideo(video, now);
    hands = toScreen(result.landmarks);
    frameTimes = [...frameTimes.filter((t) => now - t < 1000), now];
    updateStats();
  }
  draw();
  checkForBlackPicture(now);
  requestAnimationFrame(loop);
}

// MediaPipe gives positions from 0 to 1. Convert to pixels, mirror and smooth them.
function toScreen(landmarks) {
  const mirror = $("mirror").checked;
  const near = canvas.width * 0.15;
  return landmarks
    .map((points) => {
      const raw = points.map((p) => ({
        x: (mirror ? 1 - p.x : p.x) * canvas.width,
        y: p.y * canvas.height,
      }));
      const previous = hands.find((h) => distance(h[0], raw[0]) < near);
      if (!previous) return raw;
      return raw.map((p, i) => ({
        x: previous[i].x * SMOOTHING + p.x * (1 - SMOOTHING),
        y: previous[i].y * SMOOTHING + p.y * (1 - SMOOTHING),
      }));
    })
    .sort((a, b) => a[0].x - b[0].x);
}

// ---------- Gestures ----------
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const palmSize = (h) => distance(h[0], h[9]) || 1; // makes measurements independent of distance

function gesture(h) {
  const palm = palmSize(h);
  if (distance(h[4], h[8]) < palm * 0.3 && distance(h[8], h[5]) > palm * 0.4) return "Pinch";
  // A finger is straight when its tip is further from the wrist than its middle joint.
  const straight = [8, 12, 16, 20].map((tip) => distance(h[tip], h[0]) > distance(h[tip - 2], h[0]) * 1.1);
  const count = straight.filter(Boolean).length;
  if (count === 0) return "Fist";
  if (count === 4) return "Open";
  if (count === 1 && straight[0]) return "Point";
  if (count === 2 && straight[0] && straight[1]) return "Peace";
  return "Other";
}

// How far apart the fingertips are: about 0% for a fist, about 100% for a stretched hand.
function spread(h) {
  let total = 0;
  for (let i = 0; i < 4; i++) total += distance(h[TIPS[i]], h[TIPS[i + 1]]);
  const ratio = total / 4 / palmSize(h);
  return Math.round(Math.min(1, Math.max(0, (ratio - 0.2) / 0.5)) * 100);
}

function updateStats() {
  $("s-hands").textContent = hands.length;
  $("s-fps").textContent = frameTimes.length;
  $("s-gesture").textContent = hands.map(gesture).join(" / ") || "None";
  $("s-spread").textContent = hands.map((h) => `${spread(h)}%`).join(" / ") || "0%";
}

// ---------- Drawing ----------
function draw() {
  const { width, height } = canvas;
  ctx.globalCompositeOperation = "source-over";
  ctx.fillStyle = "#0e1116";
  ctx.fillRect(0, 0, width, height);

  if ($("show-video").checked) {
    ctx.save();
    if ($("mirror").checked) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, width, height);
    ctx.restore();
    ctx.fillStyle = "rgb(0 0 0 / 0.35)"; // dim the picture so the lines stand out
    ctx.fillRect(0, 0, width, height);
  }

  ctx.globalCompositeOperation = "lighter"; // overlapping light adds up, like a glow
  ctx.lineCap = "round";
  const unit = width / 1280;

  hands.forEach((h, n) => {
    for (const [a, b] of BONES) glow(h[a], h[b], HAND_COLOURS[n % 2], 1.5 * unit);
  });

  if (hands.length === 2) {
    const [left, right] = hands;
    if ($("mode").value === "web") {
      TIPS.forEach((a, i) => TIPS.forEach((b) => glow(left[a], right[b], COLOURS[i], 1.2 * unit)));
    } else {
      TIPS.forEach((tip, i) => glow(left[tip], right[tip], COLOURS[i], 3 * unit));
    }
  }

  for (const h of hands) {
    TIPS.forEach((tip, i) => {
      dot(h[tip], 5 * unit, "#ffffff");
      if (SPARKS && Math.random() < 0.5) addSpark(h[tip], COLOURS[i], unit);
    });
  }
  drawSparks(unit);
}

// Three strokes, wide and faint to thin and bright. Much faster than canvas shadows.
function glow(a, b, colour, size) {
  ctx.strokeStyle = colour;
  for (const [scale, alpha] of [[6, 0.12], [3, 0.25], [1, 1]]) {
    ctx.globalAlpha = alpha;
    ctx.lineWidth = size * scale;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function dot(p, radius, colour) {
  ctx.fillStyle = colour;
  ctx.beginPath();
  ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function addSpark(p, colour, unit) {
  if (sparks.length > 300) return;
  const angle = Math.random() * Math.PI * 2;
  const speed = (0.5 + Math.random() * 2) * unit;
  sparks.push({ x: p.x, y: p.y, dx: Math.cos(angle) * speed, dy: Math.sin(angle) * speed, life: 1, colour });
}

function drawSparks(unit) {
  sparks = sparks.filter((s) => (s.life -= 0.035) > 0);
  for (const s of sparks) {
    s.x += s.dx;
    s.y += s.dy;
    ctx.globalAlpha = s.life;
    dot(s, 2 * unit, s.colour);
  }
  ctx.globalAlpha = 1;
}

// ---------- Webcam health check ----------
// A faulty or covered camera can "work" while sending only black. Spot that and say so.
const tiny = document.createElement("canvas");
tiny.width = tiny.height = 8;
const tinyCtx = tiny.getContext("2d", { willReadFrequently: true });
let nextCheck = 0;

function checkForBlackPicture(now) {
  if (!stream || now < nextCheck) return;
  nextCheck = now + 500;
  tinyCtx.drawImage(video, 0, 0, 8, 8);
  const pixels = tinyCtx.getImageData(0, 0, 8, 8).data;
  const isBlack = pixels.every((value, i) => i % 4 === 3 || value < 8);
  if (!isBlack) {
    blackSince = null;
  } else if (blackSince === null) {
    blackSince = now;
  } else if (now - blackSince > 4000) {
    stop();
    say(
      "The camera is connected but only sending a black picture. Check for a lens cover, turn on a light, try another USB port, then try the driver change in Device Manager.",
      true,
    );
  }
}

// ---------- Buttons ----------
$("btn-camera").addEventListener("click", () => startCamera());
$("btn-stop").addEventListener("click", stop);
$("cameras").addEventListener("change", (e) => startCamera(e.target.value));
$("mirror").addEventListener("change", () => (hands = []));
$("controls").addEventListener("submit", (e) => e.preventDefault());
$("file").addEventListener("change", (e) => {
  const [file] = e.target.files;
  e.target.value = ""; // lets you pick the same file twice
  if (file) startFile(file);
});

try {
  landmarker = await loadModel();
  $("btn-camera").disabled = false;
  $("file").disabled = false;
  $("file-label").removeAttribute("aria-disabled");
  say("Ready.");
} catch (err) {
  console.error(err);
  say(`The hand-tracking model didn't load. Check your internet connection and refresh.\n(${err.message ?? err})`, true);
}
