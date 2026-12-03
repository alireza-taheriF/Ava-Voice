const STEPS = ["معرفی", "پروژه", "مدل", "استقرار", "شکست", "همکاری"];
const steps = document.getElementById("steps");
const log = document.getElementById("log");
const caption = document.getElementById("caption");
const status = document.getElementById("status");
const stageEl = document.getElementById("stage");
const feel = document.getElementById("feel");
const startForm = document.getElementById("start-form");
const turnForm = document.getElementById("turn-form");
const summary = document.getElementById("summary");
const answer = document.getElementById("answer");
const mic = document.getElementById("mic");
const send = document.getElementById("send");
const startBtn = document.getElementById("start");
const auto = document.getElementById("auto");
const canvas = document.getElementById("orb");
const gl = canvas.getContext("webgl", { alpha: true, antialias: true, premultipliedAlpha: false });

STEPS.forEach((label) => {
  const li = document.createElement("li");
  li.title = label;
  steps.appendChild(li);
});

let sessionId = null;
let busy = false;
let listening = false;
let recognition = null;
let interrupted = false;
let playDone = null;
let speakingSince = 0;
let bargeHits = 0;
let micStream = null;
let micAnalyser = null;
const audio = new Audio();
let audioCtx = null;
let analyser = null;
let source = null;

function paintSteps(index, done) {
  [...steps.children].forEach((li, i) => {
    li.classList.toggle("on", done || i < index);
    li.classList.toggle("now", !done && i === index);
  });
}

function say(who, text) {
  const li = document.createElement("li");
  li.className = who;
  li.textContent = text;
  log.appendChild(li);
  li.scrollIntoView({ block: "nearest" });
}

function setBusy(on, label) {
  busy = on;
  startBtn.disabled = on;
  send.disabled = on;
  answer.disabled = on;
  status.textContent = label || "";
  document.body.classList.toggle("thinking", on && !listening);
}

function ensureAudio() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AC();
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    source = audioCtx.createMediaElementSource(audio);
    source.connect(analyser);
    analyser.connect(audioCtx.destination);
  }
  if (audioCtx.state === "suspended") audioCtx.resume();
}

function play(url) {
  ensureAudio();
  return new Promise((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      playDone = null;
      audio.removeEventListener("ended", done);
      audio.removeEventListener("error", done);
      document.body.classList.remove("speaking");
      mic.textContent = "صحبت کنم";
      resolve();
    };
    playDone = done;
    audio.addEventListener("ended", done);
    audio.addEventListener("error", done);
    audio.src = url;
    document.body.classList.add("speaking");
    mic.textContent = "صحبت کنم";
    audio.play().catch(done);
  });
}

async function armMic() {
  if (micStream || !navigator.mediaDevices) return;
  ensureAudio();
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true },
    });
  } catch (_) {
    return;
  }
  const src = audioCtx.createMediaStreamSource(micStream);
  micAnalyser = audioCtx.createAnalyser();
  micAnalyser.fftSize = 512;
  src.connect(micAnalyser);
}

function micLevel() {
  if (!micAnalyser) return 0;
  const raw = new Uint8Array(micAnalyser.fftSize);
  micAnalyser.getByteTimeDomainData(raw);
  let sum = 0;
  for (let i = 0; i < raw.length; i++) {
    const v = (raw[i] - 128) / 128;
    sum += v * v;
  }
  return Math.sqrt(sum / raw.length);
}

function applyTurn(data, who) {
  caption.textContent = data.text;
  stageEl.textContent = data.done ? "پایان" : data.stage_label;
  if (data.candidate_emotion_label) {
    feel.hidden = false;
    feel.textContent = "حس داوطلب: " + data.candidate_emotion_label + " · لحن آوا: " + data.stance_label;
  } else {
    feel.hidden = false;
    feel.textContent = "لحن آوا: " + data.stance_label;
  }
  paintSteps(data.stage, data.done);
  say(who, data.text);
  if (data.done && data.scores) showScores(data.scores);
}

function showScores(scores) {
  const labels = { intro: "معرفی", project: "پروژه", model: "مدل", serve: "استقرار", failure: "شکست", collab: "همکاری" };
  summary.hidden = false;
  summary.replaceChildren();
  const title = document.createElement("strong");
  title.textContent = "یادداشت برای بازبین انسانی، نه حکم استخدام";
  const ol = document.createElement("ol");
  Object.entries(scores).forEach(([key, value]) => {
    const li = document.createElement("li");
    li.textContent = (labels[key] || key) + " · " + value + " از ۵";
    ol.appendChild(li);
  });
  summary.append(title, ol);
  turnForm.hidden = true;
}

async function speakTurn(data) {
  interrupted = false;
  applyTurn(data, "ava");
  send.disabled = true;
  answer.disabled = true;
  if (data.audio_url) {
    status.textContent = "آوا سؤال را می‌پرسد.";
    await play(data.audio_url);
  }
  if (interrupted) return;
  setBusy(false, "");
  if (!data.done && auto.checked) startListen();
}

async function post(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = "ارتباط با آوا قطع شد.";
    try { detail = (await res.json()).detail || detail; } catch (_) { /* keep */ }
    throw new Error(typeof detail === "string" ? detail : "ارتباط با آوا قطع شد.");
  }
  return res.json();
}

document.addEventListener("pointerdown", () => { try { ensureAudio(); } catch (_) { /* autoplay unlock */ } });

startForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  ensureAudio();
  armMic();
  setBusy(true, "آوا دارد صدا را آماده می‌کند…");
  try {
    const data = await post("/api/interview/session", { name: document.getElementById("name").value });
    sessionId = data.session_id;
    startForm.hidden = true;
    turnForm.hidden = false;
    await speakTurn(data);
  } catch (err) {
    setBusy(false, err.message);
  }
});

turnForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  await submitAnswer(answer.value);
});

async function submitAnswer(text) {
  const cleaned = (text || "").trim();
  if (!cleaned || busy || !sessionId) return;
  ensureAudio();
  stopListen();
  answer.value = "";
  say("me", cleaned);
  setBusy(true, "آوا دارد به حرف‌تان فکر می‌کند…");
  try {
    const data = await post("/api/interview/session/" + sessionId + "/turn", { text: cleaned });
    await speakTurn(data);
  } catch (err) {
    setBusy(false, err.message);
  }
}

function startListen() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR || listening || busy) {
    if (!SR) status.textContent = "تشخیص گفتار در این مرورگر نیست؛ پاسخ را بنویسید.";
    return;
  }
  recognition = new SR();
  recognition.lang = "fa-IR";
  recognition.interimResults = true;
  recognition.continuous = false;
  let finalText = "";
  recognition.onresult = (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const piece = event.results[i][0].transcript;
      if (event.results[i].isFinal) finalText += piece;
      else interim += piece;
    }
    caption.textContent = finalText || interim || "دارم گوش می‌دهم…";
  };
  recognition.onerror = () => { listening = false; mic.setAttribute("aria-pressed", "false"); document.body.classList.remove("listening"); };
  recognition.onend = () => {
    listening = false;
    mic.setAttribute("aria-pressed", "false");
    document.body.classList.remove("listening");
    if (finalText.trim()) submitAnswer(finalText);
  };
  listening = true;
  mic.setAttribute("aria-pressed", "true");
  document.body.classList.add("listening");
  status.textContent = "گوش می‌دهم";
  try { recognition.start(); }
  catch (_) { listening = false; mic.setAttribute("aria-pressed", "false"); }
}

function stopListen() {
  listening = false;
  document.body.classList.remove("listening");
  mic.setAttribute("aria-pressed", "false");
  if (recognition) {
    recognition.onend = null;
    try { recognition.stop(); } catch (_) { /* already stopped */ }
  }
}

mic.addEventListener("click", () => {
  if (document.body.classList.contains("speaking")) return;
  if (listening) stopListen();
  else startListen();
});

let energy = 0.04;
let orb = null;

function voiceLevel() {
  if (!analyser) return 0;
  const raw = new Uint8Array(analyser.fftSize);
  analyser.getByteTimeDomainData(raw);
  let sum = 0;
  for (let i = 0; i < raw.length; i++) {
    const v = (raw[i] - 128) / 128;
    sum += v * v;
  }
  return Math.max(0, Math.min(1, (Math.sqrt(sum / raw.length) - 0.012) * 8));
}

function makeOrb() {
  if (!gl) return null;
  function shader(type, source) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(sh));
      return null;
    }
    return sh;
  }
  const program = gl.createProgram();
  const vs = shader(gl.VERTEX_SHADER, "attribute vec2 a;void main(){gl_Position=vec4(a,0.0,1.0);}");
  const fs = shader(gl.FRAGMENT_SHADER, `
    precision mediump float;
    uniform vec2 uRes;
    uniform float uTime;
    uniform float uLevel;
    void main() {
      vec2 uv = (gl_FragCoord.xy / uRes) * 2.0 - 1.0;
      uv.y = -uv.y;
      float t = uTime * 0.001;
      float breathe = 0.58 + 0.02 * sin(t * 1.1) + uLevel * 0.06;
      float r = length(uv);
      float drift = t * (0.35 + uLevel * 0.8);
      float cloud = 0.5 + 0.5 * sin(uv.x * 2.4 + drift) * sin(uv.y * 2.1 - drift * 0.8);
      float cloud2 = 0.5 + 0.5 * sin(dot(uv, vec2(1.7, -1.3)) * 3.0 + drift * 1.2);
      vec3 gold = vec3(0.96, 0.62, 0.22);
      vec3 mint = vec3(0.08, 0.62, 0.46);
      vec3 iris = vec3(0.33, 0.24, 0.78);
      vec3 deep = vec3(0.02, 0.08, 0.18);
      vec3 ink = mix(mint, iris, smoothstep(0.25, 0.75, cloud));
      ink = mix(ink, gold, cloud2 * 0.55);
      float body = smoothstep(breathe, breathe - 0.08, r);
      float core = pow(max(0.0, 1.0 - r / (breathe * 0.62)), 1.8);
      vec3 col = mix(deep, ink, smoothstep(breathe, breathe * 0.2, r));
      col = mix(col, gold, core * 0.38);
      float fres = pow(clamp(r / breathe, 0.0, 1.0), 2.2);
      col += mint * fres * body * 0.35;
      float spec = pow(max(0.0, 1.0 - length(uv - vec2(-0.16, 0.2)) / 0.34), 4.0);
      col += vec3(1.0, 0.95, 0.85) * spec * body * 0.28;
      float glow = exp(-pow(max(r - breathe, 0.0) * 5.5, 2.0)) * (0.55 + uLevel * 0.35);
      col += mix(mint, gold, 0.35) * glow;
      float alpha = max(body, glow * 0.85);
      gl_FragColor = vec4(col, alpha);
    }
  `);
  if (!vs || !fs) return null;
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(program, "a");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  gl.useProgram(program);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  return {
    program,
    uRes: gl.getUniformLocation(program, "uRes"),
    uTime: gl.getUniformLocation(program, "uTime"),
    uLevel: gl.getUniformLocation(program, "uLevel"),
  };
}

function frame(time) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const box = canvas.getBoundingClientRect();
  const size = Math.max(2, Math.round((box.width || 280) * dpr));
  if (canvas.width !== size) {
    canvas.width = size;
    canvas.height = size;
  }
  const speaking = !audio.paused && !audio.ended && !!audio.src;
  const listeningNow = document.body.classList.contains("listening");
  let target = 0.08 + 0.04 * Math.sin(time / 1400);
  if (speaking) target = 0.35 + voiceLevel() * 0.65;
  else if (listeningNow) target = 0.22 + 0.06 * Math.sin(time / 420);
  energy += (target - energy) * (speaking ? 0.18 : 0.05);
  if (!orb) orb = makeOrb();
  if (orb) {
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(orb.program);
    gl.uniform2f(orb.uRes, canvas.width, canvas.height);
    gl.uniform1f(orb.uTime, time);
    gl.uniform1f(orb.uLevel, energy);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

fetch("/api/interview/ready").then((res) => {
  if (res.ok) status.textContent = "صدای آوا آماده است.";
  else status.textContent = "مدل صدا هنوز آماده نیست.";
}).catch(() => { status.textContent = "سرور در دسترس نیست."; });
