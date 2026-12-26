// Webcam hand tracking: joins your fingertips with glowing lines, makes your eyes glow and
// turns a single raised finger into a light saber.
//
// Each frame:  video frame -> MediaPipe finds your hands and face -> draw on a canvas.
// The video is processed in the browser and is not uploaded.

// ---------- Settings to play with ----------
const COLOURS = ["#ff9f43", "#ffe066", "#5ef08a", "#4dd8ff", "#c77dff"]; // thumb .. little finger
const HAND_COLOURS = ["#ffe066", "#ff6bd6"]; // left-hand and right-hand side of the screen
const SMOOTHING = 0.45; // 0 = raw and jittery, 0.9 = very smooth but laggy
const SPARKS = true;
const LOW_NOTE = 130; // pitch in Hz with your hands together
const HIGH_NOTE = 1040; // pitch in Hz with your hands far apart
const VOLUME = 0.15; // 0 = silent, 1 = very loud
const TONE = "triangle"; // try "sine" (soft), "square" (buzzy) or "sawtooth" (harsh)
const EYE_COLOUR = "255, 25, 15"; // red, green, blue, each from 0 to 255
const EYE_PULSES = 1; // pulses per second (keep it under 3: fast flashing can trigger seizures)
const EYE_SIZE = 1; // size of the glow around each eye
const MAX_FACES = 1; // raise this to light up more people, though it may run slower
const SABER_COLOURS = ["#2f7dff", "#ff2020"]; // hand on the left, hand on the right
const SABER_LENGTH = 3; // in finger lengths
const SABER_HUM = 95; // pitch of the hum in Hz (small speakers struggle below about 80)
const SABER_VOLUME = 0.3; // 0 = silent, 1 = very loud
const CLASH_VOLUME = 0.6; // loudness of two sabers hitting, from 0 to 1
const RECORD_DELAY = 3; // seconds to get into position after pressing Record

// ---------- MediaPipe (version pinned so an update can't break the app) ----------
const LIB = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0";
const HAND_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const FACE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// Point numbers: 0 is the wrist, then four per finger running from base to tip.
const TIPS = [4, 8, 12, 16, 20];
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

// The face model finds 478 points. These trace each eye's outline, corner to corner and back.
const EYES = [
  {
    outline: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    corners: [33, 133], lids: [159, 145], iris: 468, irisEdge: 469,
  },
  {
    outline: [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    corners: [263, 362], lids: [386, 374], iris: 473, irisEdge: 474,
  },
];

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("stage");
const ctx = canvas.getContext("2d");

let handTracker = null;
let faceTracker = null;
let running = false;
let stream = null;
let hands = []; // hands in the latest frame, left to right, points in pixels
let faces = []; // faces in the latest check, points in pixels
let faceTurn = false;
const sabers = [0, 1].map(() => ({
  lit: false,
  grown: 0, // 0 = put away, 1 = fully extended
  hand: null, // the hand holding it in the latest frame
  wrist: null, // where that hand was last seen
  since: 0, // when the finger last changed between raised and lowered
  raised: false,
  base: null, // fingertip
  reach: null, // arrow from the fingertip to the end of the blade
  speed: 0, // 0 = still, 1 = fast swing
  colour: SABER_COLOURS[0],
  trail: [],
  voice: null,
}));
const clash = {
  touching: false,
  point: null, // where the blades meet
  flash: 0, // brightness of the flash, fading from 1 to 0
  hitAt: 0,
  flashedAt: 0,
  before: null, // both blades in the previous frame
};
let sparks = [];
let lastVideoTime = -1;
let frameTimes = [];
let blackSince = null;

// ---------- Start-up ----------
async function loadModels() {
  const { FilesetResolver, HandLandmarker, FaceLandmarker } = await import(`${LIB}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${LIB}/wasm`);
  handTracker = await loadTracker(HandLandmarker, files, HAND_MODEL, { numHands: 2 });
  try {
    faceTracker = await loadTracker(FaceLandmarker, files, FACE_MODEL, { numFaces: MAX_FACES });
  } catch (err) {
    // The hands still work without it, so carry on.
    console.warn("The face model didn't load, so glowing eyes are off", err);
    $("glow-eyes").checked = false;
    $("glow-eyes").disabled = true;
  }
}

async function loadTracker(Tracker, files, model, options) {
  const create = (delegate) =>
    Tracker.createFromOptions(files, {
      baseOptions: { modelAssetPath: model, delegate },
      runningMode: "VIDEO",
      ...options,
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

const onPhone = matchMedia("(pointer: coarse)").matches;

function explainCameraError(err) {
  const phoneReasons = {
    NotAllowedError:
      "The camera is blocked. Tap the icon beside the web address, allow the camera, then refresh. If that doesn't help, check your browser has camera permission in your phone's settings.",
    NotReadableError: "Another app is using the camera. Close it, then try again.",
  };
  const pcReasons = {
    NotAllowedError:
      "The camera is blocked. Click the camera icon in the address bar and allow it, then check Windows Settings > Privacy > Camera.",
    NotFoundError:
      "The browser can't see any camera. Windows hasn't detected the webcam: try another USB port, then look in Device Manager.",
    NotReadableError:
      "The camera was found but wouldn't start. Usually another program is using it, or the driver has failed. Close other camera apps, then unplug and replug it.",
    AbortError: "The camera stopped while starting. Unplug it, plug it back in and try again.",
  };
  const reasons = onPhone ? { ...pcReasons, ...phoneReasons } : pcReasons;
  return `${reasons[err.name] ?? "The camera didn't start."}\n(${err.name}: ${err.message})`;
}

function explainTrackingError(err) {
  // Edge's enhanced security slows down sites you don't visit often, and that breaks the hand tracker.
  const advice = navigator.userAgent.includes("Edg/")
    ? "In Edge, this usually means enhanced security is on for this site. Click the icon just left of the web address, choose \"Enhance security for this site\" and turn it off. Then refresh the page. Or use Chrome."
    : "Refresh the page to try again. If it keeps happening, try a different browser.";
  return `The hand tracking stopped working. ${advice}\n(${err.message ?? err})`;
}

async function startCamera(deviceId) {
  stop();
  startSound();
  if (!navigator.mediaDevices) {
    say("Browsers only allow the camera on a secure address, starting with https:// (or localhost on this PC).", true);
    return;
  }
  say("Starting the camera…");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: "user" }), // selfie camera first
      },
    });
    stream.getVideoTracks()[0].addEventListener("ended", () => {
      stop();
      say("The camera was disconnected. Plug it back in and start again.", true);
    });
    video.srcObject = stream;
    // A selfie view looks right mirrored, but a phone's back camera doesn't.
    $("mirror").checked = stream.getVideoTracks()[0].getSettings().facingMode !== "environment";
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
  startSound();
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
  faces = [];
  sparks = [];
  frameTimes = [];
  lastVideoTime = -1;
  showPictureSize();
  blackSince = null;
  $("start").hidden = true;
  $("stats").hidden = false;
  $("controls").hidden = false;
  $("cameras").parentElement.hidden = !stream;
  keepScreenOn();
  requestAnimationFrame(loop);
}

// Your hands are in the air, not on the screen, so a phone would otherwise go to sleep.
let wakeLock = null;
async function keepScreenOn() {
  try {
    wakeLock = await navigator.wakeLock?.request("screen");
  } catch (err) {
    console.warn("Couldn't keep the screen on", err); // low battery, for example
  }
}

function stop() {
  running = false;
  wakeLock?.release();
  wakeLock = null;
  stopRecording();
  silence();
  resetSabers();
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
      showPictureSize();
    }
    try {
      hands = toScreen(handTracker.detectForVideo(video, now).landmarks, hands, SMOOTHING).sort(
        (a, b) => a[0].x - b[0].x,
      );
      // Look for faces on every other frame, which leaves more time for the hands.
      faceTurn = !faceTurn;
      if (!$("glow-eyes").checked) faces = [];
      else if (faceTurn) faces = toScreen(faceTracker.detectForVideo(video, now).faceLandmarks, faces, 0.25);
    } catch (err) {
      // Without this, the picture would just freeze on the first frame.
      console.error(err);
      stop();
      say(explainTrackingError(err), true);
      return;
    }
    frameTimes = [...frameTimes.filter((t) => now - t < 1000), now];
    updateStats();
    updateSabers(now);
    updateSound();
  }
  draw(now);
  checkForBlackPicture(now);
  requestAnimationFrame(loop);
}

// MediaPipe gives positions from 0 to 1. Convert to pixels, mirror and smooth them.
// "before" is the same list from the previous frame.
function toScreen(landmarks, before, smoothing) {
  const mirror = $("mirror").checked;
  const near = canvas.width * 0.15;
  return landmarks.map((points) => {
    const raw = points.map((p) => ({
      x: (mirror ? 1 - p.x : p.x) * canvas.width,
      y: p.y * canvas.height,
      z: p.z * canvas.width, // depth: smaller is nearer the camera
    }));
    const previous = before.find((b) => distance(b[0], raw[0]) < near);
    if (!previous) return raw;
    return raw.map((p, i) => ({
      x: previous[i].x * smoothing + p.x * (1 - smoothing),
      y: previous[i].y * smoothing + p.y * (1 - smoothing),
      z: previous[i].z * smoothing + p.z * (1 - smoothing),
    }));
  });
}

// ---------- Gestures ----------
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const palmSize = (h) => distance(h[0], h[9]) || 1; // makes measurements independent of distance

// Which fingers are straight, from index to little finger. Including depth means
// a finger still counts when it leans towards the camera.
const depthDistance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
function straightFingers(h) {
  // A finger is straight when its tip is further from the wrist than its middle joint.
  return [8, 12, 16, 20].filter((tip) => depthDistance(h[tip], h[0]) > depthDistance(h[tip - 2], h[0]) * 1.1);
}

function gesture(h) {
  const palm = palmSize(h);
  if (distance(h[4], h[8]) < palm * 0.3 && distance(h[8], h[5]) > palm * 0.4) return "Pinch";
  const straight = straightFingers(h);
  if (straight.length === 0) return "Fist";
  if (straight.length === 4) return "Open";
  if (straight.length === 1) return "Point";
  if (straight.length === 2 && straight[0] === 8 && straight[1] === 12) return "Peace";
  return "Other";
}

// How far apart the fingertips are: about 0% for a fist, about 100% for a stretched hand.
function spread(h) {
  let total = 0;
  for (let i = 0; i < 4; i++) total += distance(h[TIPS[i]], h[TIPS[i + 1]]);
  const ratio = total / 4 / palmSize(h);
  return Math.round(Math.min(1, Math.max(0, (ratio - 0.2) / 0.5)) * 100);
}

// The size the camera is sending, and the most it says it can do. If these are very
// different, or the maximum is lower than it should be, suspect the USB connection.
function showPictureSize() {
  const most = stream?.getVideoTracks()[0]?.getCapabilities?.();
  const limit = most?.width?.max ? ` (max ${most.width.max} × ${most.height.max})` : "";
  $("s-picture").textContent = `${video.videoWidth} × ${video.videoHeight}${limit}`;
}

function updateStats() {
  $("s-hands").textContent = hands.length;
  $("s-fps").textContent = frameTimes.length;
  $("s-gesture").textContent = hands.map(gesture).join(" / ") || "None";
  $("s-spread").textContent = hands.map((h) => `${spread(h)}%`).join(" / ") || "0%";
  $("s-eyes").textContent = faces.length * 2;
}

// ---------- Light sabers ----------
// Runs once per camera frame: works out which hands are holding a saber and where it points.
let lastSaberTime = 0;

function updateSabers(now) {
  const dt = Math.min(0.2, Math.max(0.001, (now - lastSaberTime) / 1000)); // seconds since last frame
  lastSaberTime = now;

  // Give each hand the saber it had before: the one last seen nearest to it.
  for (const s of sabers) s.hand = null;
  for (const h of hands) {
    const free = sabers.filter((s) => !s.hand);
    const gap = (s) => (s.wrist ? distance(s.wrist, h[0]) : canvas.width * 0.4);
    free.sort((a, b) => gap(a) - gap(b));
    free[0].hand = h;
    free[0].wrist = h[0];
  }

  for (const s of sabers) {
    const straight = s.hand ? straightFingers(s.hand) : [];
    const raised = $("saber").checked && straight.length === 1;
    if (raised !== s.raised) {
      s.raised = raised;
      s.since = now;
    }
    // Wait a moment before switching, so a blurred frame in a fast swing doesn't put it out.
    const wait = raised ? 100 : 250;
    const swap = raised !== s.lit && now - s.since >= wait;

    let speed = 0;
    if (raised) {
      const tip = straight[0];
      const knuckle = s.hand[tip - 3];
      const reach = {
        x: (s.hand[tip].x - knuckle.x) * SABER_LENGTH,
        y: (s.hand[tip].y - knuckle.y) * SABER_LENGTH,
      };
      const before = s.lit && end(s);
      if (s.lit) {
        reach.x = (reach.x + s.reach.x) / 2; // steady the blade
        reach.y = (reach.y + s.reach.y) / 2;
      }
      s.base = s.hand[tip];
      s.reach = reach;
      // Screen widths per second at the end of the blade, ignoring small wobbles.
      if (before) speed = Math.min(1, Math.max(0, (distance(before, end(s)) / canvas.width / dt - 0.15) / 2.5));
    }
    s.speed = Math.max(speed, s.speed * Math.exp(-dt / 0.15)); // quick to rise, slower to fall

    if (swap) {
      s.lit = raised;
      if (raised) {
        s.colour = SABER_COLOURS[s.base.x < canvas.width / 2 ? 0 : 1];
        s.trail = [];
      }
      if ($("sound").checked) swoosh(s, raised);
    }
  }
  updateClash(now);
  sabers.forEach(updateHum);
}

// Do the blades meet? The camera can't judge depth well, so crossing on screen counts.
function updateClash(now) {
  const armed = sabers.every((s) => s.lit && s.grown > 0);
  const blades = armed ? sabers.map(blade) : null;
  const unit = Math.max(canvas.width, canvas.height) / 1280;
  let hit = null;

  if (blades) {
    // A fast swing can pass right through between two frames, so check the steps in between too.
    const steps = clash.before && !clash.touching ? [0.2, 0.4, 0.6, 0.8, 1] : [1];
    for (const step of steps) {
      const [a, b] = blades.map((to, i) => (step === 1 ? to : between(clash.before[i], to, step)));
      const meet = meeting(a, b);
      // They let go a little further apart than they catch, so a wobble isn't a second hit.
      if (meet.gap < (clash.touching ? 40 : 20) * unit) {
        hit = meet;
        break;
      }
    }
  }

  if (hit) {
    clash.point = hit.point;
    if (!clash.touching && now - clash.hitAt > 150) {
      clash.hitAt = now;
      const force = 0.5 + 0.5 * Math.max(...sabers.map((s) => s.speed));
      if ($("sound").checked) clashSound(force);
      for (const s of sabers) s.speed = Math.max(s.speed, 0.7 * force); // the hum flares up as well
      // At most about two flashes a second, however fast the hits come.
      if (now - clash.flashedAt > 450) {
        clash.flashedAt = now;
        clash.flash = force;
      }
      if (SPARKS) for (let i = 0; i < 45; i++) addSpark(hit.point, i % 3 ? "#fff1c4" : "#ff9f43", unit, 4);
    } else if (SPARKS) {
      for (let i = 0; i < 3; i++) addSpark(hit.point, "#fff1c4", unit, 2.5);
    }
  }
  clash.touching = Boolean(hit);
  clash.before = blades;
  updateCrackle();
}

// The part of the blade that is out so far.
function blade(s) {
  const eased = 1 - (1 - s.grown) ** 2;
  return { base: s.base, tip: { x: s.base.x + s.reach.x * eased, y: s.base.y + s.reach.y * eased } };
}

function between(from, to, step) {
  const mix = (a, b) => ({ x: a.x + (b.x - a.x) * step, y: a.y + (b.y - a.y) * step });
  return { base: mix(from.base, to.base), tip: mix(from.tip, to.tip) };
}

// Where two blades cross or, if they don't, where they come closest and how big the gap is.
function meeting(a, b) {
  const p = { x: a.tip.x - a.base.x, y: a.tip.y - a.base.y };
  const q = { x: b.tip.x - b.base.x, y: b.tip.y - b.base.y };
  const apart = { x: b.base.x - a.base.x, y: b.base.y - a.base.y };
  const turn = p.x * q.y - p.y * q.x; // 0 when the blades are parallel
  if (turn !== 0) {
    const alongA = (apart.x * q.y - apart.y * q.x) / turn; // 0 = fingertip, 1 = end of the blade
    const alongB = (apart.x * p.y - apart.y * p.x) / turn;
    if (alongA >= 0 && alongA <= 1 && alongB >= 0 && alongB <= 1) {
      return { gap: 0, point: { x: a.base.x + p.x * alongA, y: a.base.y + p.y * alongA } };
    }
  }
  const ends = [[a.base, b], [a.tip, b], [b.base, a], [b.tip, a]];
  return ends
    .map(([from, line]) => {
      const near = nearestOn(line, from);
      return { gap: distance(from, near), point: { x: (from.x + near.x) / 2, y: (from.y + near.y) / 2 } };
    })
    .sort((x, y) => x.gap - y.gap)[0];
}

function nearestOn({ base, tip }, p) {
  const line = { x: tip.x - base.x, y: tip.y - base.y };
  const lengthSquared = line.x ** 2 + line.y ** 2 || 1;
  const along = ((p.x - base.x) * line.x + (p.y - base.y) * line.y) / lengthSquared;
  const kept = Math.min(1, Math.max(0, along));
  return { x: base.x + line.x * kept, y: base.y + line.y * kept };
}

const end = (s) => ({ x: s.base.x + s.reach.x, y: s.base.y + s.reach.y });
const saberOut = () => sabers.some((s) => s.lit);

function resetSabers() {
  for (const s of sabers) {
    Object.assign(s, { lit: false, raised: false, grown: 0, speed: 0, wrist: null, trail: [] });
    updateHum(s);
  }
  Object.assign(clash, { touching: false, flash: 0, before: null });
  updateCrackle();
}

// ---------- Sound ----------
// One continuous note. An oscillator makes the tone and a gain node sets its volume.
let audio = null;
let oscillator = null;
let volume = null;
let clashVoice = null;
let recordedSound = null; // a second output, which only the recorder listens to

// Browsers only allow sound after a click, so this runs from the Start buttons.
function startSound() {
  if (!audio) {
    audio = new AudioContext();
    oscillator = new OscillatorNode(audio, { type: TONE, frequency: LOW_NOTE });
    volume = new GainNode(audio, { gain: 0 });
    recordedSound = new MediaStreamAudioDestinationNode(audio);
    oscillator.connect(volume).connect(audio.destination);
    volume.connect(recordedSound);
    oscillator.start();
    const limiter = new DynamicsCompressorNode(audio, { threshold: -10, ratio: 12 });
    limiter.connect(audio.destination);
    limiter.connect(recordedSound);
    for (const s of sabers) s.voice = makeSaberVoice(limiter);
    clashVoice = makeClashVoice(limiter);
  }
  audio.resume();
}

function silence() {
  volume?.gain.setTargetAtTime(0, audio.currentTime, 0.05); // fade out, to avoid a click
  $("s-pitch").textContent = "Silent";
}

function updateSound() {
  if (hands.length !== 2 || !$("sound").checked || saberOut()) {
    silence();
    return;
  }
  // Measure between the middles of the two palms, as a share of the picture width.
  const [left, right] = hands;
  const gap = distance(left[9], right[9]) / canvas.width;
  const amount = Math.min(1, Math.max(0, (gap - 0.1) / 0.6)); // 0 = together, 1 = far apart

  // Multiplying, not adding, makes equal hand movements sound like equal musical steps.
  const pitch = LOW_NOTE * (HIGH_NOTE / LOW_NOTE) ** amount;
  oscillator.frequency.setTargetAtTime(pitch, audio.currentTime, 0.03); // glide to the new note
  volume.gain.setTargetAtTime(VOLUME, audio.currentTime, 0.05);
  $("s-pitch").textContent = `${Math.round(pitch)} Hz`;
}

// Tracking pauses when you switch to another tab, so don't leave a note droning on.
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) {
    if (running) keepScreenOn(); // the browser lets go of it whenever you leave the page
    return;
  }
  silence();
  for (const s of sabers) s.voice?.level.gain.setTargetAtTime(0, audio.currentTime, 0.05);
  clashVoice?.level.gain.setTargetAtTime(0, audio.currentTime, 0.05);
});

// Each saber has its own always-running hum, turned up only while the blade is out:
//   two buzzy oscillators -> filter -> pulse -> level -> left/right position
//   hiss (random noise)   -> filter -> swing ----^
function makeSaberVoice(output) {
  const pan = new StereoPannerNode(audio);
  const level = new GainNode(audio, { gain: 0 });
  level.connect(pan).connect(output);

  const filter = new BiquadFilterNode(audio, { type: "lowpass", frequency: 450, Q: 2 });
  const pulse = new GainNode(audio, { gain: 0.7 });
  filter.connect(pulse).connect(level);

  // Slightly mistuned from each other, which gives the slow throb.
  const hums = [1, 1.012].map((ratio) => {
    const hum = new OscillatorNode(audio, { type: "sawtooth", frequency: SABER_HUM * ratio });
    hum.connect(filter);
    hum.start();
    return { hum, ratio };
  });
  // A slow wave that turns the volume up and down, for the pulse.
  const wave = new OscillatorNode(audio, { frequency: 4 });
  const depth = new GainNode(audio, { gain: 0.3 });
  wave.connect(depth).connect(pulse.gain);
  wave.start();

  const noise = new AudioBuffer({ length: audio.sampleRate * 2, sampleRate: audio.sampleRate });
  const samples = noise.getChannelData(0);
  for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
  const hiss = new AudioBufferSourceNode(audio, { buffer: noise, loop: true });
  const hissFilter = new BiquadFilterNode(audio, { type: "bandpass", frequency: 500, Q: 1.2 });
  const swing = new GainNode(audio, { gain: 0 });
  hiss.connect(hissFilter).connect(swing).connect(level);
  hiss.start();

  return { pan, level, filter, hums, noise, hissFilter, swing };
}

// Bends the hum to match the movement: faster is higher, brighter, louder and more windy.
function updateHum(s) {
  if (!s.voice) return;
  const { pan, level, filter, hums, hissFilter, swing } = s.voice;
  const at = audio.currentTime;
  const on = s.lit && $("sound").checked;
  level.gain.setTargetAtTime(on ? SABER_VOLUME * (0.6 + 0.4 * s.speed) : 0, at, on ? 0.12 : 0.06);
  if (!s.lit) return;

  const tip = end(s);
  const height = Math.min(1, Math.max(0, 1 - tip.y / canvas.height)); // raising the blade lifts the note
  const pitch = SABER_HUM * (0.92 + 0.16 * height + 0.6 * s.speed);
  for (const { hum, ratio } of hums) hum.frequency.setTargetAtTime(pitch * ratio, at, 0.05);
  filter.frequency.setTargetAtTime(450 + 1800 * s.speed, at, 0.05);
  hissFilter.frequency.setTargetAtTime(400 + 1400 * s.speed, at, 0.05);
  swing.gain.setTargetAtTime(1.6 * s.speed, at, 0.05);
  const side = Math.min(1, Math.max(0, tip.x / canvas.width)) * 2 - 1;
  pan.pan.setTargetAtTime(side * 0.7, at, 0.05);
}

// The blade opening or closing: a rush of hiss with a rising (or falling) tone under it.
function swoosh(s, opening) {
  const { pan, noise } = s.voice;
  const at = audio.currentTime;
  const length = opening ? 0.55 : 0.4;

  const loudness = new GainNode(audio, { gain: 0 });
  loudness.gain.setValueAtTime(0.0001, at);
  loudness.gain.exponentialRampToValueAtTime(SABER_VOLUME * 2, at + (opening ? 0.05 : 0.02));
  loudness.gain.exponentialRampToValueAtTime(SABER_VOLUME, at + length * 0.6);
  loudness.gain.exponentialRampToValueAtTime(0.0001, at + length);
  loudness.connect(pan);

  const hiss = new AudioBufferSourceNode(audio, { buffer: noise });
  const hissFilter = new BiquadFilterNode(audio, { type: "bandpass", Q: 1.5 });
  hissFilter.frequency.setValueAtTime(opening ? 400 : 3000, at);
  if (opening) hissFilter.frequency.exponentialRampToValueAtTime(3800, at + 0.15);
  hissFilter.frequency.exponentialRampToValueAtTime(opening ? 900 : 250, at + length);
  const hissLevel = new GainNode(audio, { gain: 2.5 });
  hiss.connect(hissFilter).connect(hissLevel).connect(loudness);

  const tone = new OscillatorNode(audio, { type: "sawtooth" });
  const toneFilter = new BiquadFilterNode(audio, { type: "lowpass", frequency: 900 });
  const toneLevel = new GainNode(audio, { gain: 0.4 });
  tone.frequency.setValueAtTime(opening ? 45 : SABER_HUM * 1.6, at);
  if (opening) tone.frequency.exponentialRampToValueAtTime(SABER_HUM * 2.4, at + 0.16);
  tone.frequency.exponentialRampToValueAtTime(opening ? SABER_HUM : 35, at + length);
  tone.connect(toneFilter).connect(toneLevel).connect(loudness);

  for (const source of [hiss, tone]) {
    source.start(at);
    source.stop(at + length);
  }
  tone.onended = () => loudness.disconnect(); // tidy up afterwards
}

// Blades pressed together spit and crackle: a loop of random clicks, turned up while they touch.
function makeClashVoice(output) {
  const rate = audio.sampleRate;
  const crackle = new AudioBuffer({ length: rate * 2, sampleRate: rate });
  const samples = crackle.getChannelData(0);
  for (let i = 0; i < samples.length; i++) {
    if (Math.random() > 140 / rate) continue; // about 140 clicks a second
    const loudness = 0.3 + 0.7 * Math.random();
    const length = rate * (0.001 + 0.004 * Math.random());
    for (let j = 0; j < length && i + j < samples.length; j++) {
      samples[i + j] += (Math.random() * 2 - 1) * loudness * (1 - j / length);
    }
  }
  // Rounds off the loudest peaks, so hits are punchy without distorting your speakers.
  const curve = Float32Array.from({ length: 1025 }, (_, i) => 0.42 * Math.tanh(((i - 512) / 512) * 2.2));
  const cap = new WaveShaperNode(audio, { curve });
  const pan = new StereoPannerNode(audio);
  cap.connect(pan).connect(output);
  const level = new GainNode(audio, { gain: 0 });
  const filter = new BiquadFilterNode(audio, { type: "highpass", frequency: 900 });
  const loop = new AudioBufferSourceNode(audio, { buffer: crackle, loop: true });
  loop.connect(filter).connect(level).connect(cap);
  loop.start();
  return { crackle, cap, pan, level };
}

function updateCrackle() {
  if (!clashVoice) return;
  const at = audio.currentTime;
  const on = clash.touching && $("sound").checked;
  const movement = Math.max(...sabers.map((s) => s.speed)); // grinding the blades makes it fiercer
  clashVoice.level.gain.setTargetAtTime(on ? CLASH_VOLUME * (0.5 + 0.7 * movement) : 0, at, on ? 0.02 : 0.08);
  if (on) clashVoice.pan.pan.setTargetAtTime(((clash.point.x / canvas.width) * 2 - 1) * 0.6, at, 0.05);
}

// The hit itself is four sounds at once: a sharp crack, a falling electric buzz, a burst of
// rough noise and a sizzling tail. Each hit is pitched slightly differently.
function clashSound(force) {
  const at = audio.currentTime;
  const { cap, pan, crackle } = clashVoice;
  pan.pan.setValueAtTime(((clash.point.x / canvas.width) * 2 - 1) * 0.6, at);
  const tune = 0.85 + 0.3 * Math.random();
  const noise = sabers[0].voice.noise;

  // Starts almost instantly, then dies away over "length" seconds.
  const fade = (loudness, length) => {
    const gain = new GainNode(audio, { gain: 0 });
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(loudness * CLASH_VOLUME * force, at + 0.004);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + length);
    gain.connect(cap);
    return gain;
  };
  const play = (source, length, offset) => {
    if (offset === undefined) source.start(at);
    else source.start(at, offset); // a different part of the noise each time
    source.stop(at + length);
  };

  const crack = new AudioBufferSourceNode(audio, { buffer: noise });
  crack.connect(new BiquadFilterNode(audio, { type: "highpass", frequency: 1800 })).connect(fade(1.3, 0.09));
  play(crack, 0.09, Math.random());

  const burst = new AudioBufferSourceNode(audio, { buffer: noise });
  const burstFilter = new BiquadFilterNode(audio, { type: "bandpass", Q: 0.9 });
  burstFilter.frequency.setValueAtTime(1500 * tune, at);
  burstFilter.frequency.exponentialRampToValueAtTime(280 * tune, at + 0.4);
  burst.connect(burstFilter).connect(fade(2, 0.45));
  play(burst, 0.45, Math.random());

  const buzzLevel = fade(0.9, 0.5);
  const buzzFilter = new BiquadFilterNode(audio, { type: "lowpass", Q: 3 });
  buzzFilter.frequency.setValueAtTime(3200, at);
  buzzFilter.frequency.exponentialRampToValueAtTime(350, at + 0.45);
  buzzFilter.connect(buzzLevel);
  for (const [pitch, type] of [[310, "sawtooth"], [437, "square"]]) { // clashing notes sound harsh
    const buzz = new OscillatorNode(audio, { type });
    buzz.frequency.setValueAtTime(pitch * tune, at);
    buzz.frequency.exponentialRampToValueAtTime(pitch * tune * 0.3, at + 0.35);
    buzz.connect(buzzFilter);
    play(buzz, 0.5);
  }

  const sizzle = new AudioBufferSourceNode(audio, { buffer: crackle });
  sizzle.connect(new BiquadFilterNode(audio, { type: "highpass", frequency: 1500 })).connect(fade(1.8, 0.8));
  play(sizzle, 0.8, Math.random());
}

// ---------- Drawing ----------
function draw(now) {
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
  const unit = Math.max(width, height) / 1280; // keeps lines the same thickness either way up

  for (const face of faces) for (const eye of EYES) drawEye(face, eye, now);

  hands.forEach((h, n) => {
    for (const [a, b] of BONES) glow(h[a], h[b], HAND_COLOURS[n % 2], 1.5 * unit);
  });

  if (hands.length === 2 && !saberOut()) {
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

  ctx.globalCompositeOperation = "source-over"; // keeps the blade its true colour over a bright picture
  const seconds = Math.min(0.1, (now - lastDrawTime) / 1000);
  lastDrawTime = now;
  for (const s of sabers) drawSaber(s, now, seconds, unit);
  drawClash(seconds, unit);
}

let lastDrawTime = 0;

function drawSaber(s, now, seconds, unit) {
  // Slide out over a quarter of a second, and back in the same way.
  s.grown = Math.min(1, Math.max(0, s.grown + (s.lit ? 4 : -4) * seconds));
  if (s.grown === 0) return;
  const { base, tip } = blade(s);

  // The blur left behind by a swing: fading slices between recent blade positions.
  s.trail = [...s.trail.slice(-7), { base, tip }];
  ctx.fillStyle = s.colour;
  for (let i = 1; i < s.trail.length; i++) {
    const [a, b] = [s.trail[i - 1], s.trail[i]];
    ctx.globalAlpha = (i / s.trail.length) * 0.3;
    ctx.beginPath();
    ctx.moveTo(a.base.x, a.base.y);
    ctx.lineTo(a.tip.x, a.tip.y);
    ctx.lineTo(b.tip.x, b.tip.y);
    ctx.lineTo(b.base.x, b.base.y);
    ctx.fill();
  }

  // Coloured glow, then a white-hot core. The slight shimmer matches the hum.
  const size = (9 + 0.7 * Math.sin(now / 40)) * unit;
  const layers = [[6, 0.1, s.colour], [4, 0.18, s.colour], [2.4, 0.5, s.colour], [1, 1, "#ffffff"]];
  for (const [scale, alpha, colour] of layers) {
    ctx.strokeStyle = colour;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = size * scale;
    ctx.beginPath();
    ctx.moveTo(base.x, base.y);
    ctx.lineTo(tip.x, tip.y);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

// A burst of light where the blades hit, settling to a steady glow while they stay together.
function drawClash(seconds, unit) {
  clash.flash = Math.max(0, clash.flash - seconds * 3);
  const strength = Math.max(clash.flash, clash.touching ? 0.35 : 0);
  if (strength === 0) return;
  halo(clash.point, (60 + 130 * strength) * unit, "255, 226, 160", strength);
  halo(clash.point, (25 + 45 * strength) * unit, "255, 255, 255", Math.min(1, strength * 1.4));
}

// A soft red halo, a red fill inside the eyelids and a hot spot over the iris.
function drawEye(face, eye, now) {
  const width = distance(face[eye.corners[0]], face[eye.corners[1]]);
  const height = distance(face[eye.lids[0]], face[eye.lids[1]]);
  const open = Math.min(1, Math.max(0, (height / width - 0.08) / 0.12)); // 0 = shut, 1 = open
  const pulse = 0.6 + 0.4 * Math.sin((now / 1000) * EYE_PULSES * Math.PI * 2); // 0.2 to 1 and back
  const strength = pulse * open;
  if (strength === 0) return; // eyes shut, so no glow

  const centre = face[eye.iris];
  ctx.save();
  ctx.globalCompositeOperation = "source-over"; // paint over the eye, or bright eyes would look pink
  halo(centre, width * (0.9 + 0.5 * pulse) * EYE_SIZE, EYE_COLOUR, 0.6 * strength);

  ctx.beginPath();
  for (const i of eye.outline) ctx.lineTo(face[i].x, face[i].y);
  ctx.closePath();
  ctx.fillStyle = `rgba(${EYE_COLOUR}, ${0.85 * strength})`;
  ctx.fill();
  ctx.clip(); // keep the hot spot inside the eyelids
  halo(centre, distance(centre, face[eye.irisEdge]) * 1.4, "255, 190, 150", strength);
  ctx.restore();
}

// A round patch of light that fades out towards its edge.
function halo(p, radius, colour, alpha) {
  const light = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, radius);
  light.addColorStop(0, `rgba(${colour}, ${alpha})`);
  light.addColorStop(0.4, `rgba(${colour}, ${alpha * 0.4})`);
  light.addColorStop(1, `rgba(${colour}, 0)`);
  ctx.fillStyle = light;
  ctx.fillRect(p.x - radius, p.y - radius, radius * 2, radius * 2);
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

function addSpark(p, colour, unit, force = 1) {
  if (sparks.length > 300) return;
  const angle = Math.random() * Math.PI * 2;
  const speed = (0.5 + Math.random() * 2) * unit * force;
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

// ---------- Recording ----------
// Records the canvas and the effects' sound. Your microphone isn't used.
let countdown = null; // timer, while counting down
let recorder = null; // the recording in progress

function toggleRecording() {
  if (countdown || recorder) stopRecording();
  else countDown(RECORD_DELAY);
}

function countDown(seconds) {
  countdown = null;
  $("countdown").hidden = seconds <= 0;
  $("countdown").textContent = seconds;
  if (seconds <= 0) {
    startRecording();
    return;
  }
  $("btn-record").textContent = "Cancel";
  countdown = setTimeout(countDown, 1000, seconds - 1);
}

function startRecording() {
  // MP4 plays almost anywhere. WebM is the fallback for browsers that can't make one.
  const format = [
    "video/mp4;codecs=avc1.640028,mp4a.40.2",
    "video/mp4;codecs=avc1.640028,opus",
    "video/webm",
  ].find((type) => MediaRecorder.isTypeSupported(type));
  const picture = canvas.captureStream(30);
  const both = new MediaStream([...picture.getVideoTracks(), ...recordedSound.stream.getAudioTracks()]);
  const recording = new MediaRecorder(both, { mimeType: format, videoBitsPerSecond: 8_000_000 });

  const parts = [];
  recording.addEventListener("dataavailable", (e) => parts.push(e.data));
  recording.addEventListener("stop", () => {
    picture.getTracks().forEach((t) => t.stop());
    if (recorder === recording) stopRecording(); // it ended by itself, so tidy up the button
    save(new Blob(parts, { type: format }), format.includes("mp4") ? "mp4" : "webm");
  });
  recording.start(1000); // hand over the video in one-second pieces
  recorder = recording;

  const started = performance.now();
  const showTime = () => {
    if (recorder !== recording) return;
    const seconds = Math.floor((performance.now() - started) / 1000);
    const clock = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
    $("btn-record").textContent = `Finish ${clock}`;
    setTimeout(showTime, 250);
  };
  $("btn-record").classList.add("recording");
  showTime();
}

function stopRecording() {
  clearTimeout(countdown);
  countdown = null;
  const recording = recorder;
  recorder = null;
  if (recording && recording.state !== "inactive") recording.stop();
  $("countdown").hidden = true;
  $("btn-record").classList.remove("recording");
  $("btn-record").textContent = "Record";
}

// Saves to the browser's Downloads folder, named with the date and time.
function save(blob, extension) {
  const now = new Date();
  const two = (n) => String(n).padStart(2, "0");
  const date = `${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}`;
  const time = `${two(now.getHours())}-${two(now.getMinutes())}-${two(now.getSeconds())}`;
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `hand-tracking ${date} ${time}.${extension}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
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
$("btn-record").addEventListener("click", toggleRecording);
$("btn-options").addEventListener("click", () => {
  const open = $("controls").classList.toggle("open");
  $("btn-options").setAttribute("aria-expanded", open);
});
$("sound").addEventListener("change", () => {
  updateSound();
  sabers.forEach(updateHum);
});
$("cameras").addEventListener("change", (e) => startCamera(e.target.value));
$("mirror").addEventListener("change", () => {
  hands = faces = [];
  resetSabers();
});
$("controls").addEventListener("submit", (e) => e.preventDefault());
$("file").addEventListener("change", (e) => {
  const [file] = e.target.files;
  e.target.value = ""; // lets you pick the same file twice
  if (file) startFile(file);
});

try {
  await loadModels();
  $("btn-camera").disabled = false;
  $("file").disabled = false;
  $("file-label").removeAttribute("aria-disabled");
  say("Ready.");
} catch (err) {
  console.error(err);
  say(`The hand-tracking model didn't load. Check your internet connection and refresh.\n(${err.message ?? err})`, true);
}
