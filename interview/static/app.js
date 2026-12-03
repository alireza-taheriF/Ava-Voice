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
const ctx2d = canvas.getContext("2d");

STEPS.forEach((label) => {
  const li = document.createElement("li");
  li.title = label;
  steps.appendChild(li);
});

let sessionId = null;
let busy = false;
let listening = false;
let recognition = null;
const audio = new Audio();
let audioCtx = null;
let analyser = null;
let source = null;
const bins = () => new Uint8Array(analyser ? analyser.frequencyBinCount : 0);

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
      audio.removeEventListener("ended", done);
      audio.removeEventListener("error", done);
      document.body.classList.remove("speaking");
      resolve();
    };
    audio.addEventListener("ended", done);
    audio.addEventListener("error", done);
    audio.src = url;
    document.body.classList.add("speaking");
    audio.play().catch(done);
  });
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
  title.textContent = "جمع‌بندی";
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
  applyTurn(data, "ava");
  send.disabled = true;
  answer.disabled = true;
  if (data.audio_url) {
    status.textContent = "آوا حرف می‌زند";
    await play(data.audio_url);
  }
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
  if (listening) stopListen();
  else startListen();
});

function frame(time) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const size = 640;
  if (canvas.width !== size * dpr) {
    canvas.width = size * dpr;
    canvas.height = size * dpr;
  }
  ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx2d.clearRect(0, 0, size, size);
  let energy = 0.04 + 0.02 * Math.sin(time / 700);
  const freq = new Uint8Array(64);
  const speaking = !audio.paused && !audio.ended && audio.src;
  if (speaking && analyser) {
    const raw = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteFrequencyData(raw);
    energy = 0;
    for (let i = 2; i < 40; i++) energy += raw[i];
    energy = Math.min(1, energy / (38 * 180));
    for (let i = 0; i < freq.length; i++) freq[i] = raw[i] || 0;
  } else if (document.body.classList.contains("listening")) {
    energy = 0.1 + 0.05 * Math.sin(time / 280);
  }
  const cx = size / 2;
  const cy = size / 2;
  const radius = 150 * (1 + energy * 0.28);
  const glow = ctx2d.createRadialGradient(cx, cy, radius * 0.2, cx, cy, radius);
  glow.addColorStop(0, "rgba(255, 236, 206, 0.95)");
  glow.addColorStop(0.45, "rgba(240, 180, 90, 0.85)");
  glow.addColorStop(1, "rgba(139, 124, 255, 0.05)");
  ctx2d.fillStyle = glow;
  ctx2d.beginPath();
  ctx2d.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx2d.fill();
  const n = 48;
  for (let i = 0; i < n; i++) {
    const ang = (i / n) * Math.PI * 2 + time / 1800;
    const amp = speaking ? (freq[i % freq.length] / 255) : 0.15 + 0.1 * Math.sin(time / 400 + i);
    const inner = radius + 16;
    const outer = inner + 10 + amp * 54;
    ctx2d.strokeStyle = i % 2 ? "rgba(125, 222, 200, 0.85)" : "rgba(240, 180, 90, 0.9)";
    ctx2d.lineWidth = 3;
    ctx2d.beginPath();
    ctx2d.moveTo(cx + Math.cos(ang) * inner, cy + Math.sin(ang) * inner);
    ctx2d.lineTo(cx + Math.cos(ang) * outer, cy + Math.sin(ang) * outer);
    ctx2d.stroke();
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

fetch("/api/interview/ready").then((res) => {
  if (res.ok) status.textContent = "صدای آوا آماده است.";
  else status.textContent = "مدل صدا هنوز آماده نیست.";
}).catch(() => { status.textContent = "سرور در دسترس نیست."; });
