/**
 * LiveKit WebRTC Phone Call Controller for Parayu.
 * Manages Contacts -> Hands-Free Call screen transitions, Mute, Hold, Speaker, and End Call.
 */
const MIC_SVG = `<rect x="9" y="2" width="6" height="12" rx="3"></rect><path d="M5 10a7 7 0 0 0 14 0"></path><line x1="12" y1="19" x2="12" y2="22"></line>`;
const MIC_OFF_SVG = `<line x1="1" y1="1" x2="23" y2="23"></line><path d="M9 9v3a3 3 0 0 0 5.12 2.12M15 9.34V4a3 3 0 0 0-5.94-.6"></path><path d="M17 16.95A7 7 0 0 1 5 12v-2m14 0v2a7 7 0 0 1-.11 1.23"></path><line x1="12" y1="19" x2="12" y2="23"></line>`;
const PAUSE_SVG = `<rect x="6" y="4" width="4" height="16" rx="1"></rect><rect x="14" y="4" width="4" height="16" rx="1"></rect>`;
const RESUME_SVG = `<polygon points="6 4 20 12 6 20 6 4"></polygon>`;
const SPEAKER_ON_SVG = `<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon><path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path><path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>`;
const SPEAKER_OFF_SVG = `<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon><line x1="23" y1="9" x2="17" y2="15"></line><line x1="17" y1="9" x2="23" y2="15"></line>`;

let room = null;
let isConnected = false;
let isPaused = false;
let isMuted = false;
let isSpeakerMuted = false;
let agentMode = "idle";
let userProfile = null;
let callTimerInterval = null;
let callSeconds = 0;

const decoder = new TextDecoder();
const encoder = new TextEncoder();

function setTextSize(mode, btn) {
  document.body.classList.remove("text-lg", "text-xl");
  if (mode === "lg") document.body.classList.add("text-lg");
  if (mode === "xl") document.body.classList.add("text-xl");
  document.querySelectorAll(".size-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
}

function formatCallTimer(sec) {
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function startCallTimer() {
  stopCallTimer();
  callSeconds = 0;
  const el = document.getElementById("callTimer");
  el.textContent = "00:00";
  el.className = "call-timer live";
  callTimerInterval = setInterval(() => {
    if (!isPaused) {
      callSeconds += 1;
      el.textContent = formatCallTimer(callSeconds);
    }
  }, 1000);
}

function stopCallTimer(label = "Ready") {
  if (callTimerInterval) {
    clearInterval(callTimerInterval);
    callTimerInterval = null;
  }
  const el = document.getElementById("callTimer");
  el.textContent = label;
  el.className = "call-timer";
}

function showContactsScreen() {
  document.getElementById("voiceStage").classList.remove("in-call-screen");
  document.getElementById("contactsScreen").classList.remove("hidden");
  document.getElementById("callScreen").classList.remove("visible");
}

async function openParayuCall() {
  if (isConnected) return;
  document.getElementById("voiceStage").classList.add("in-call-screen");
  document.getElementById("contactsScreen").classList.add("hidden");
  document.getElementById("callScreen").classList.add("visible");
  await connectRoom();
}

async function connectRoom() {
  const notice = document.getElementById("keyNotice");
  notice.style.display = "none";

  if (typeof LivekitClient === "undefined") {
    notice.textContent = "LiveKit client library failed to load. Please check your internet connection.";
    notice.style.display = "block";
    return;
  }

  window.ParayuAudio.playDialTone();
  const timerEl = document.getElementById("callTimer");
  timerEl.textContent = "calling…";
  timerEl.className = "call-timer ringing";
  agentMode = "thinking";

  try {
    const res = await fetch("/api/token", { method: "POST" });
    const data = await res.json();

    if (!data.configured) {
      notice.textContent = data.message || "LiveKit / Sarvam API keys not set.";
      notice.style.display = "block";
      stopCallTimer("Keys not set");
      return;
    }

    const { Room, RoomEvent, Track } = LivekitClient;
    room = new Room({
      adaptiveStream: true,
      dynacast: true,
      audioCaptureDefaults: {
        echoCancellation: true,
        noiseSuppression: true,
        // Auto-gain turns the mic up whenever the caller pauses, which lifts room chatter
        // to speech level; the agent cleans the audio with background voice cancellation.
        autoGainControl: false,
      },
    });

    room.on(RoomEvent.TrackSubscribed, (track) => {
      if (track.kind === Track.Kind.Audio) {
        const el = track.attach();
        el.autoplay = true;
        el.muted = isPaused || isSpeakerMuted;
        document.getElementById("audioContainer").appendChild(el);
        window.ParayuAudio.startRemoteMeter(track, () => isPaused || isSpeakerMuted);
      }
    });

    room.on(RoomEvent.TrackUnsubscribed, (track) => {
      track.detach().forEach((el) => el.remove());
      if (track.kind === Track.Kind.Audio) {
        window.ParayuAudio.stopRemoteMeter();
      }
    });

    room.on(RoomEvent.DataReceived, (payload, _participant, _kind, topic) => {
      try {
        const msg = JSON.parse(decoder.decode(payload));
        if (topic === "cart_update") {
          window.ParayuCart.renderCart(msg, userProfile);
        } else if (topic === "ui_event" && msg.type === "state" && !isPaused) {
          const s = (msg.state || "").toLowerCase();
          agentMode = s.includes("speak") ? "speaking" : s.includes("think") ? "thinking" : "listening";
        }
      } catch (_) {}
    });

    room.on(RoomEvent.Disconnected, () => resetCallUi());

    await room.connect(data.url, data.token);
    await room.localParticipant.setMicrophoneEnabled(true);

    isConnected = true;
    isPaused = false;
    isMuted = false;
    isSpeakerMuted = false;
    agentMode = "listening";

    window.ParayuAudio.startMicMeter(room, () => isPaused || isMuted);
    startCallTimer();
    updateHoldButton();
  } catch (err) {
    notice.textContent = "Could not connect to LiveKit: " + (err.message || err);
    notice.style.display = "block";
    await disconnectRoom();
  }
}

async function toggleMute() {
  if (!room || !isConnected || isPaused) return;
  isMuted = !isMuted;
  try {
    await room.localParticipant.setMicrophoneEnabled(!isMuted);
  } catch (_) {}
  const btn = document.getElementById("muteBtn");
  const icon = document.getElementById("muteIcon");
  const label = document.getElementById("muteLabel");
  if (isMuted) {
    btn.classList.add("paused");
    icon.innerHTML = MIC_OFF_SVG;
    label.textContent = "Muted";
  } else {
    btn.classList.remove("paused");
    icon.innerHTML = MIC_SVG;
    label.textContent = "Mute";
  }
}

async function togglePause() {
  if (!room || !isConnected) return;
  isPaused = !isPaused;
  try {
    await room.localParticipant.setMicrophoneEnabled(!isPaused && !isMuted);
  } catch (_) {}
  document.querySelectorAll("#audioContainer audio").forEach((el) => {
    el.muted = isPaused || isSpeakerMuted;
  });
  updateHoldButton();
  const timerEl = document.getElementById("callTimer");
  if (isPaused) {
    timerEl.textContent = "on hold";
    timerEl.className = "call-timer";
    agentMode = "paused";
  } else {
    timerEl.textContent = formatCallTimer(callSeconds);
    timerEl.className = "call-timer live";
    agentMode = "listening";
  }
}

function updateHoldButton() {
  const btn = document.getElementById("pauseBtn");
  const icon = document.getElementById("pauseIcon");
  const label = document.getElementById("pauseLabel");
  if (isPaused) {
    btn.classList.add("paused");
    icon.innerHTML = RESUME_SVG;
    label.textContent = "Resume";
  } else {
    btn.classList.remove("paused");
    icon.innerHTML = PAUSE_SVG;
    label.textContent = "Hold";
  }
}

function toggleSpeaker() {
  isSpeakerMuted = !isSpeakerMuted;
  document.querySelectorAll("#audioContainer audio").forEach((el) => {
    el.muted = isPaused || isSpeakerMuted;
  });
  const btn = document.getElementById("speakerBtn");
  const icon = document.getElementById("speakerIcon");
  const label = document.getElementById("speakerLabel");
  if (isSpeakerMuted) {
    btn.classList.add("paused");
    icon.innerHTML = SPEAKER_OFF_SVG;
    label.textContent = "Muted";
  } else {
    btn.classList.remove("paused");
    icon.innerHTML = SPEAKER_ON_SVG;
    label.textContent = "Speaker";
  }
}

async function disconnectRoom() {
  if (room) {
    try { await room.disconnect(); } catch (_) {}
    room = null;
  }
  resetCallUi();
}

function resetCallUi() {
  isConnected = false;
  isPaused = false;
  isMuted = false;
  isSpeakerMuted = false;
  agentMode = "idle";
  stopCallTimer("Ready");
  window.ParayuAudio.stopMicMeter();
  window.ParayuAudio.stopRemoteMeter();
  document.getElementById("audioContainer").innerHTML = "";

  const spBtn = document.getElementById("speakerBtn");
  spBtn.classList.remove("paused");
  document.getElementById("speakerIcon").innerHTML = SPEAKER_ON_SVG;
  document.getElementById("speakerLabel").textContent = "Speaker";

  const mBtn = document.getElementById("muteBtn");
  mBtn.classList.remove("paused");
  document.getElementById("muteIcon").innerHTML = MIC_SVG;
  document.getElementById("muteLabel").textContent = "Mute";

  updateHoldButton();
  showContactsScreen();
}

async function sendUiCommand(cmd) {
  if (!room || !isConnected) return;
  if (cmd && cmd.action === "confirm_order" && document.getElementById("confirmBtn").disabled) {
    return;
  }
  try {
    const data = encoder.encode(JSON.stringify(cmd));
    await room.localParticipant.publishData(data, { reliable: true, topic: "ui_command" });
  } catch (_) {}
}

(function startPhoneClock() {
  const el = document.getElementById("phoneClock");
  if (!el) return;
  const update = () => {
    const d = new Date();
    el.textContent = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit", hour12: false });
  };
  update();
  setInterval(update, 30000);
})();

window.ParayuAudio.startWaveAnimation("talkWaveCanvas", () => ({
  isConnected,
  isPaused,
  isMuted,
  agentMode,
}));

(async function init() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    userProfile = data.user_profile;
    const badge = document.getElementById("cartModeBadge");
    if (data.commerce_provider === "instamart") {
      badge.textContent = data.fallback_enabled ? "Instamart (Auto-Fallback)" : "Instamart (Draft)";
      badge.className = "mode-pill draft";
    }
    const dot = document.getElementById("statusDot");
    if (data.keys.live_voice_ready) dot.classList.add("live");
    document.getElementById("statusText").textContent = data.keys.message;
  } catch (_) {
    document.getElementById("statusText").textContent = "Server reachable.";
  }
})();
