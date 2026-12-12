/**
 * Audio helpers for Parayu: gentle dial tone, mic/agent level meters, and live waveform canvas.
 */
window.ParayuAudio = (() => {
  let dialAudioCtx = null;
  let micAudioCtx = null;
  let micRafId = null;
  let remoteAudioCtx = null;
  let remoteRafId = null;
  let micLevel = 0;
  let agentLevel = 0;

  function playDialTone() {
    try {
      if (!dialAudioCtx || dialAudioCtx.state === "closed") {
        dialAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
      }
      if (dialAudioCtx.state === "suspended") dialAudioCtx.resume();
      const now = dialAudioCtx.currentTime;
      const osc1 = dialAudioCtx.createOscillator();
      const osc2 = dialAudioCtx.createOscillator();
      const gain = dialAudioCtx.createGain();
      osc1.type = "sine";
      osc2.type = "sine";
      osc1.frequency.setValueAtTime(440, now);
      osc2.frequency.setValueAtTime(480, now);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(0.04, now + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.42);
      osc1.connect(gain);
      osc2.connect(gain);
      gain.connect(dialAudioCtx.destination);
      osc1.start(now);
      osc2.start(now);
      osc1.stop(now + 0.45);
      osc2.stop(now + 0.45);
    } catch (_) {}
  }

  function startRemoteMeter(track, isSilencedFn) {
    stopRemoteMeter();
    const mediaTrack = track && track.mediaStreamTrack;
    if (!mediaTrack) return;
    try {
      remoteAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = remoteAudioCtx.createMediaStreamSource(new MediaStream([mediaTrack]));
      const analyser = remoteAudioCtx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const buf = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        if (isSilencedFn()) {
          agentLevel = 0;
        } else {
          analyser.getByteTimeDomainData(buf);
          let peak = 0;
          for (let i = 0; i < buf.length; i++) {
            const amp = Math.abs(buf[i] - 128);
            if (amp > peak) peak = amp;
          }
          agentLevel = Math.min(1, peak / 36);
        }
        remoteRafId = requestAnimationFrame(tick);
      };
      tick();
    } catch (_) {
      agentLevel = 0;
    }
  }

  function stopRemoteMeter() {
    agentLevel = 0;
    if (remoteRafId !== null) {
      cancelAnimationFrame(remoteRafId);
      remoteRafId = null;
    }
    if (remoteAudioCtx) {
      try { remoteAudioCtx.close(); } catch (_) {}
      remoteAudioCtx = null;
    }
  }

  function startMicMeter(room, isMutedFn) {
    stopMicMeter();
    if (!room) return;
    const pubs = Array.from(room.localParticipant.audioTrackPublications.values());
    const track = pubs[0] && pubs[0].track && pubs[0].track.mediaStreamTrack;
    if (!track) return;
    try {
      micAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = micAudioCtx.createMediaStreamSource(new MediaStream([track]));
      const analyser = micAudioCtx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const buf = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        if (isMutedFn()) {
          micLevel = 0;
        } else {
          analyser.getByteTimeDomainData(buf);
          let peak = 0;
          for (let i = 0; i < buf.length; i++) {
            const amp = Math.abs(buf[i] - 128);
            if (amp > peak) peak = amp;
          }
          micLevel = Math.min(1, peak / 36);
        }
        micRafId = requestAnimationFrame(tick);
      };
      tick();
    } catch (_) {
      micLevel = 0;
    }
  }

  function stopMicMeter() {
    micLevel = 0;
    if (micRafId !== null) {
      cancelAnimationFrame(micRafId);
      micRafId = null;
    }
    if (micAudioCtx) {
      try { micAudioCtx.close(); } catch (_) {}
      micAudioCtx = null;
    }
  }

  function startWaveAnimation(canvasId, getStateFn) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const SIZE = 224;
    const CENTER = SIZE / 2;
    const BASE_RADIUS = 68;
    const POINTS = 80;
    const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let phaseA = 0;
    let phaseB = 0;
    let phaseC = 0;
    let smoothedMic = 0;
    let smoothedAgent = 0;
    let greenBlend = 1;
    let lastTime = performance.now();

    function syncScale() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const target = Math.round(SIZE * dpr);
      if (canvas.width !== target || canvas.height !== target) {
        canvas.width = target;
        canvas.height = target;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function drawRing(baseR, amp, pA, pB, pC, fillStyle, strokeStyle, lineWidth) {
      ctx.beginPath();
      for (let i = 0; i <= POINTS; i++) {
        const theta = (i / POINTS) * Math.PI * 2;
        const wave =
          Math.sin(3 * theta + pA) * 0.52 +
          Math.cos(5 * theta - pB) * 0.30 +
          Math.sin(2 * theta + pC) * 0.18;
        const r = baseR + amp * wave;
        const x = CENTER + Math.cos(theta) * r;
        const y = CENTER + Math.sin(theta) * r;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      if (fillStyle) {
        ctx.fillStyle = fillStyle;
        ctx.fill();
      }
      if (strokeStyle) {
        ctx.lineWidth = lineWidth;
        ctx.strokeStyle = strokeStyle;
        ctx.stroke();
      }
    }

    function frame(now) {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;
      syncScale();

      const { isConnected, isPaused, isMuted, agentMode } = getStateFn();
      const rawMic = isConnected && !isPaused && !isMuted ? micLevel : 0;
      const rawAgent = isConnected && !isPaused
        ? Math.max(agentLevel, agentMode === "speaking" ? 0.34 : 0)
        : 0;

      smoothedMic += (rawMic - smoothedMic) * (rawMic > smoothedMic ? 0.28 : 0.12);
      smoothedAgent += (rawAgent - smoothedAgent) * (rawAgent > smoothedAgent ? 0.28 : 0.12);

      const aiActive = isConnected && (smoothedAgent > 0.08 || agentMode === "speaking");
      const activeEnergy = Math.max(smoothedAgent, smoothedMic);
      const targetGreen = aiActive ? 0 : 1;
      greenBlend += (targetGreen - greenBlend) * 0.16;

      const rCol = Math.round(230 + (48 - 230) * greenBlend);
      const gCol = Math.round(108 + (184 - 108) * greenBlend);
      const bCol = Math.round(78 + (102 - 78) * greenBlend);

      const speedBoost = reducedMotion ? 0 : 1 + activeEnergy * 2.1;
      if (!reducedMotion) {
        phaseA += dt * 1.15 * speedBoost;
        phaseB += dt * 1.65 * speedBoost;
        phaseC += dt * 0.75 * speedBoost;
      }

      const primaryAmp = reducedMotion ? 1.5 : 2.2 + Math.min(1, activeEnergy) * 11.0;
      const outerAmp = reducedMotion ? 1.0 : 1.6 + Math.min(1, activeEnergy) * 14.0;
      const outerAlpha = 0.12 + Math.min(0.20, activeEnergy * 0.20);
      const innerAlpha = 0.20 + Math.min(0.26, activeEnergy * 0.26);
      const strokeAlpha = 0.34 + Math.min(0.45, activeEnergy * 0.45);

      ctx.clearRect(0, 0, SIZE, SIZE);
      drawRing(
        BASE_RADIUS + 8 + activeEnergy * 5,
        outerAmp,
        -phaseA * 0.85,
        phaseB * 0.75,
        -phaseC,
        `rgba(${rCol}, ${gCol}, ${bCol}, ${outerAlpha.toFixed(3)})`,
        null,
        0
      );
      drawRing(
        BASE_RADIUS + activeEnergy * 3,
        primaryAmp,
        phaseA,
        phaseB,
        phaseC,
        `rgba(${rCol}, ${gCol}, ${bCol}, ${innerAlpha.toFixed(3)})`,
        `rgba(${rCol}, ${gCol}, ${bCol}, ${strokeAlpha.toFixed(3)})`,
        1.5
      );
      requestAnimationFrame(frame);
    }

    requestAnimationFrame(frame);
  }

  return {
    playDialTone,
    startRemoteMeter,
    stopRemoteMeter,
    startMicMeter,
    stopMicMeter,
    startWaveAnimation,
  };
})();
