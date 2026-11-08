/**
 * Voice Recorder & Whisper.cpp ASR Engine Client (Web Audio API)
 *
 * Implements:
 * 1. Web Audio API microphone capture with pure in-browser resampler to 16 kHz Mono Float32/PCM WAV.
 * 2. Two Recording Modes: Push-to-Talk (Hold-to-speak) and Toggle (Click-to-Record).
 * 3. Real-time Canvas volume & audio frequency visualizer.
 * 4. Silence detection auto-cutoff (3.5s silence).
 * 5. Auto-submit pipeline trigger into NIR + DDM.
 * 6. Dynamic GGML model switching (tiny <-> base) and localStorage persistence.
 */

(function () {
  'use strict';

  // Config and state
  const TARGET_SAMPLE_RATE = 16000;
  const SILENCE_THRESHOLD = 0.015;
  const SILENCE_TIMEOUT_MS = 3500;
  const MAX_RECORDING_MS = 20000;

  let audioContext = null;
  let mediaStream = null;
  let sourceNode = null;
  let scriptProcessor = null;
  let analyserNode = null;

  let audioBuffers = [];
  let isRecording = false;
  let recordingMode = localStorage.getItem('nir_asr_mode') || 'ptt'; // 'ptt' or 'toggle'
  let autoSubmit = localStorage.getItem('nir_asr_autosubmit') !== 'false';
  let activeModel = localStorage.getItem('nir_asr_model') || 'ggml-tiny';
  const savedLang = localStorage.getItem('nir_asr_lang');
  let asrLanguage = (savedLang === 'en') ? 'en' : 'ru'; // 'ru' default, or 'en' (sanitized from any legacy 'auto')

  let silenceTimer = null;
  let maxDurationTimer = null;
  let speechDetected = false;
  let animationFrameId = null;

  // DOM Elements
  let btnRecord = null;
  let btnLabel = null;
  let canvas = null;
  let canvasCtx = null;
  let statusPill = null;
  let modeTogglePtt = null;
  let modeToggleToggle = null;
  let langToggleRu = null;
  let langToggleEn = null;
  let autoSubmitCheckbox = null;
  let modelSelect = null;
  let utteranceInput = null;
  let timingAsrContainer = null;
  let timingAsrSpan = null;

  function initElements() {
    btnRecord = document.getElementById('btn-voice-record');
    btnLabel = document.getElementById('voice-btn-label');
    canvas = document.getElementById('voice-canvas');
    if (canvas) {
      canvasCtx = canvas.getContext('2d');
    }
    statusPill = document.getElementById('voice-status');
    modeTogglePtt = document.getElementById('mode-ptt');
    modeToggleToggle = document.getElementById('mode-toggle');
    langToggleRu = document.getElementById('lang-ru');
    langToggleEn = document.getElementById('lang-en');
    autoSubmitCheckbox = document.getElementById('asr-auto-submit');
    modelSelect = document.getElementById('asr-model-select');
    utteranceInput = document.getElementById('utterance');
    timingAsrContainer = document.getElementById('timing-asr-container');
    timingAsrSpan = document.getElementById('timing-asr');

    // Initialize persisted settings in UI
    if (autoSubmitCheckbox) {
      autoSubmitCheckbox.checked = autoSubmit;
      autoSubmitCheckbox.addEventListener('change', (e) => {
        autoSubmit = e.target.checked;
        localStorage.setItem('nir_asr_autosubmit', autoSubmit ? 'true' : 'false');
      });
    }

    if (modelSelect) {
      modelSelect.value = activeModel;
      modelSelect.addEventListener('change', async (e) => {
        const chosen = e.target.value;
        await switchModel(chosen);
      });
    }

    updateModeUI();
    updateLangUI();

    if (modeTogglePtt && modeToggleToggle) {
      modeTogglePtt.addEventListener('click', () => setRecordingMode('ptt'));
      modeToggleToggle.addEventListener('click', () => setRecordingMode('toggle'));
    }

    if (langToggleRu && langToggleEn) {
      langToggleRu.addEventListener('click', () => setAsrLanguage('ru'));
      langToggleEn.addEventListener('click', () => setAsrLanguage('en'));
    }

    setupButtonHandlers();
    setupKeyHandlers();
    drawVisualizerIdle();
  }

  function setRecordingMode(mode) {
    if (isRecording) {
      stopRecording();
    }
    recordingMode = mode;
    localStorage.setItem('nir_asr_mode', mode);
    updateModeUI();
  }

  function setAsrLanguage(lang) {
    asrLanguage = (lang === 'en') ? 'en' : 'ru';
    localStorage.setItem('nir_asr_lang', asrLanguage);
    updateLangUI();
  }

  function updateLangUI() {
    if (langToggleRu && langToggleEn) {
      if (asrLanguage === 'en') {
        langToggleRu.classList.remove('active');
        langToggleEn.classList.add('active');
      } else {
        langToggleRu.classList.add('active');
        langToggleEn.classList.remove('active');
      }
    }
  }

  function updateModeUI() {
    if (modeTogglePtt && modeToggleToggle) {
      if (recordingMode === 'ptt') {
        modeTogglePtt.classList.add('active');
        modeToggleToggle.classList.remove('active');
        if (btnLabel) btnLabel.textContent = 'Удерживайте для записи (V / Space)';
      } else {
        modeTogglePtt.classList.remove('active');
        modeToggleToggle.classList.add('active');
        if (btnLabel) btnLabel.textContent = 'Нажмите для записи (V / Space)';
      }
    }
  }

  async function switchModel(modelName) {
    setStatus('Загрузка модели...', 'loading');
    try {
      const resp = await fetch('/api/asr/model/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: modelName }),
      });
      if (!resp.ok) throw new Error('Ошибка переключения модели');
      const data = await resp.json();
      activeModel = data.active_model;
      localStorage.setItem('nir_asr_model', activeModel);
      setStatus(`Модель: ${activeModel}`, 'ready');
    } catch (err) {
      console.error(err);
      setStatus('Ошибка модели', 'error');
    }
  }

  function setStatus(text, stateClass) {
    if (!statusPill) return;
    statusPill.textContent = text;
    statusPill.className = 'voice-status-pill ' + (stateClass || '');
  }

  function setupButtonHandlers() {
    if (!btnRecord) return;

    // Push-to-Talk Mouse Events
    btnRecord.addEventListener('mousedown', (e) => {
      e.preventDefault();
      if (recordingMode === 'ptt') {
        startRecording();
      }
    });

    window.addEventListener('mouseup', () => {
      if (recordingMode === 'ptt' && isRecording) {
        stopRecording();
      }
    });

    // Touch events for mobile
    btnRecord.addEventListener('touchstart', (e) => {
      e.preventDefault();
      if (recordingMode === 'ptt') {
        startRecording();
      } else {
        if (!isRecording) startRecording(); else stopRecording();
      }
    });

    window.addEventListener('touchend', () => {
      if (recordingMode === 'ptt' && isRecording) {
        stopRecording();
      }
    });

    // Toggle Click Event
    btnRecord.addEventListener('click', (e) => {
      e.preventDefault();
      if (recordingMode === 'toggle') {
        if (!isRecording) {
          startRecording();
        } else {
          stopRecording();
        }
      }
    });
  }

  function setupKeyHandlers() {
    let pttKeyDown = false;

    window.addEventListener('keydown', (e) => {
      // Ignore if user is currently typing in an input or textarea
      const tag = document.activeElement ? document.activeElement.tagName.toUpperCase() : '';
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;

      if (e.code === 'KeyV' || (e.code === 'Space' && !e.repeat)) {
        if (recordingMode === 'ptt') {
          if (!pttKeyDown && !isRecording) {
            pttKeyDown = true;
            e.preventDefault();
            startRecording();
          }
        } else if (recordingMode === 'toggle') {
          if (!e.repeat) {
            e.preventDefault();
            if (!isRecording) {
              startRecording();
            } else {
              stopRecording();
            }
          }
        }
      }
    });

    window.addEventListener('keyup', (e) => {
      const tag = document.activeElement ? document.activeElement.tagName.toUpperCase() : '';
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;

      if ((e.code === 'KeyV' || e.code === 'Space') && recordingMode === 'ptt') {
        if (pttKeyDown) {
          pttKeyDown = false;
          e.preventDefault();
          if (isRecording) {
            stopRecording();
          }
        }
      }
    });
  }

  async function startRecording() {
    if (isRecording) return;

    try {
      audioBuffers = [];
      speechDetected = false;

      // Request microphone access
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      audioContext = new AudioCtx();

      sourceNode = audioContext.createMediaStreamSource(mediaStream);

      // Setup analyser for visualization
      analyserNode = audioContext.createAnalyser();
      analyserNode.fftSize = 256;
      sourceNode.connect(analyserNode);

      // ScriptProcessor for raw PCM capture
      const bufferSize = 4096;
      scriptProcessor = audioContext.createScriptProcessor(bufferSize, 1, 1);

      const inputSampleRate = audioContext.sampleRate;

      scriptProcessor.onaudioprocess = (audioProcessingEvent) => {
        if (!isRecording) return;
        const inputBuffer = audioProcessingEvent.inputBuffer;
        const channelData = inputBuffer.getChannelData(0);

        // Check volume for silence detection
        let sum = 0;
        for (let i = 0; i < channelData.length; i++) {
          sum += channelData[i] * channelData[i];
        }
        const rms = Math.sqrt(sum / channelData.length);

        if (rms > SILENCE_THRESHOLD) {
          speechDetected = true;
          resetSilenceTimer();
        } else if (speechDetected) {
          // If speech already started and silence followed
          if (!silenceTimer) {
            silenceTimer = setTimeout(() => {
              if (isRecording) {
                console.log('[ASR] Auto-stopping due to 3.5s silence.');
                stopRecording();
              }
            }, SILENCE_TIMEOUT_MS);
          }
        }

        // Resample directly to 16 kHz Float32 PCM
        const resampled = resampleBuffer(channelData, inputSampleRate, TARGET_SAMPLE_RATE);
        audioBuffers.push(new Float32Array(resampled));
      };

      sourceNode.connect(scriptProcessor);
      scriptProcessor.connect(audioContext.destination);

      isRecording = true;
      if (btnRecord) {
        btnRecord.classList.add('recording');
        if (recordingMode === 'toggle' && btnLabel) {
          btnLabel.textContent = 'Остановить запись...';
        }
      }
      setStatus('Идет запись...', 'recording');

      // Max recording safeguard
      maxDurationTimer = setTimeout(() => {
        if (isRecording) stopRecording();
      }, MAX_RECORDING_MS);

      startVisualizer();
    } catch (err) {
      console.error('[ASR] Microphone access error:', err);
      setStatus('Ошибка микрофона', 'error');
      cleanupAudioNodes();
    }
  }

  function resetSilenceTimer() {
    if (silenceTimer) {
      clearTimeout(silenceTimer);
      silenceTimer = null;
    }
  }

  function stopRecording() {
    if (!isRecording) return;
    isRecording = false;

    resetSilenceTimer();
    if (maxDurationTimer) {
      clearTimeout(maxDurationTimer);
      maxDurationTimer = null;
    }

    if (btnRecord) {
      btnRecord.classList.remove('recording');
    }
    updateModeUI();

    setStatus('Распознавание...', 'processing');

    // Concat buffers and encode WAV
    const totalLength = audioBuffers.reduce((acc, b) => acc + b.length, 0);
    const merged = new Float32Array(totalLength);
    let offset = 0;
    for (const buf of audioBuffers) {
      merged.set(buf, offset);
      offset += buf.length;
    }

    cleanupAudioNodes();
    drawVisualizerIdle();

    if (totalLength < TARGET_SAMPLE_RATE * 0.1) {
      setStatus('Слишком короткая запись', 'idle');
      return;
    }

    const wavBlob = encodeWAV(merged, TARGET_SAMPLE_RATE);
    sendAudioForTranscription(wavBlob);
  }

  function cleanupAudioNodes() {
    if (scriptProcessor) {
      scriptProcessor.disconnect();
      scriptProcessor = null;
    }
    if (sourceNode) {
      sourceNode.disconnect();
      sourceNode = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    if (audioContext && audioContext.state !== 'closed') {
      audioContext.close();
      audioContext = null;
    }
    if (animationFrameId) {
      cancelAnimationFrame(animationFrameId);
      animationFrameId = null;
    }
  }

  // Fast linear resampler
  function resampleBuffer(buffer, fromRate, toRate) {
    if (fromRate === toRate) return buffer;
    const ratio = fromRate / toRate;
    const newLength = Math.round(buffer.length / ratio);
    const result = new Float32Array(newLength);
    for (let i = 0; i < newLength; i++) {
      const srcIdx = i * ratio;
      const lower = Math.floor(srcIdx);
      const upper = Math.min(lower + 1, buffer.length - 1);
      const weight = srcIdx - lower;
      result[i] = buffer[lower] * (1 - weight) + buffer[upper] * weight;
    }
    return result;
  }

  // Pure JavaScript 16-bit PCM WAV Encoder (no ffmpeg dependency!)
  function encodeWAV(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    function writeString(view, offset, string) {
      for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
      }
    }

    /* RIFF identifier */
    writeString(view, 0, 'RIFF');
    /* file length */
    view.setUint32(4, 36 + samples.length * 2, true);
    /* RIFF type */
    writeString(view, 8, 'WAVE');
    /* format chunk identifier */
    writeString(view, 12, 'fmt ');
    /* format chunk length */
    view.setUint32(16, 16, true);
    /* sample format (raw PCM) */
    view.setUint16(20, 1, true);
    /* channel count (mono) */
    view.setUint16(22, 1, true);
    /* sample rate */
    view.setUint32(24, sampleRate, true);
    /* byte rate (sample rate * block align) */
    view.setUint32(28, sampleRate * 2, true);
    /* block align (channel count * bytes per sample) */
    view.setUint16(32, 2, true);
    /* bits per sample */
    view.setUint16(34, 16, true);
    /* data chunk identifier */
    writeString(view, 36, 'data');
    /* data chunk length */
    view.setUint32(40, samples.length * 2, true);

    // Write 16-bit PCM samples
    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }

    return new Blob([buffer], { type: 'audio/wav' });
  }

  async function sendAudioForTranscription(wavBlob) {
    const formData = new FormData();
    formData.append('audio_file', wavBlob, 'recording.wav');
    formData.append('language', asrLanguage || 'ru');
    formData.append('auto_punctuate', 'true');

    const t0 = performance.now();
    try {
      const response = await fetch('/api/asr/transcribe', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`HTTP Error ${response.status}`);
      }

      const data = await response.json();
      const serverLatency = data.latency_ms || Math.round(performance.now() - t0);
      const recognizedText = (data.text || '').trim();

      if (recognizedText.length > 0) {
        // Store ASR latency and mark current input as voice-originated ONLY on valid non-empty speech
        if (window.NIRVoiceRecorder) {
          window.NIRVoiceRecorder.lastAsrLatencyMs = serverLatency;
          window.NIRVoiceRecorder.isVoiceInput = true;
        }

        if (timingAsrContainer && timingAsrSpan) {
          timingAsrSpan.textContent = `${serverLatency} мс`;
          timingAsrContainer.style.display = 'inline-flex';
        }

        if (utteranceInput) {
          utteranceInput._fromVoiceRecorder = true;
          utteranceInput.value = recognizedText;
          utteranceInput.dispatchEvent(new Event('input', { bubbles: true }));
          utteranceInput._fromVoiceRecorder = false;
        }
        setStatus(`Распознано (${serverLatency} мс)`, 'success');

        // Auto-submit into NIR + DDM pipeline
        if (autoSubmit) {
          const predictBtn = document.getElementById('btn-predict');
          if (predictBtn) {
            predictBtn.click();
          }
        }
      } else {
        // Speech was not detected / silent audio: reset voice input flags so timing math does not falsely include ASR
        if (window.NIRVoiceRecorder) {
          window.NIRVoiceRecorder.lastAsrLatencyMs = null;
          window.NIRVoiceRecorder.isVoiceInput = false;
        }
        if (timingAsrContainer) {
          timingAsrContainer.style.display = 'none';
        }
        setStatus('Речь не обнаружена', 'idle');
      }
    } catch (err) {
      console.error('[ASR Error]', err);
      if (window.NIRVoiceRecorder) {
        window.NIRVoiceRecorder.lastAsrLatencyMs = null;
        window.NIRVoiceRecorder.isVoiceInput = false;
      }
      if (timingAsrContainer) {
        timingAsrContainer.style.display = 'none';
      }
      setStatus('Ошибка распознавания', 'error');
    }
  }

  // Audio Visualizer
  function startVisualizer() {
    if (!canvas || !canvasCtx || !analyserNode) return;

    const bufferLength = analyserNode.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    function draw() {
      if (!isRecording) return;
      animationFrameId = requestAnimationFrame(draw);

      analyserNode.getByteTimeDomainData(dataArray);

      canvasCtx.fillStyle = 'rgba(17, 24, 39, 0.8)';
      canvasCtx.fillRect(0, 0, canvas.width, canvas.height);

      canvasCtx.lineWidth = 2;
      canvasCtx.strokeStyle = '#00ff88';
      canvasCtx.beginPath();

      const sliceWidth = (canvas.width * 1.0) / bufferLength;
      let x = 0;

      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * canvas.height) / 2;

        if (i === 0) {
          canvasCtx.moveTo(x, y);
        } else {
          canvasCtx.lineTo(x, y);
        }
        x += sliceWidth;
      }

      canvasCtx.lineTo(canvas.width, canvas.height / 2);
      canvasCtx.stroke();
    }

    draw();
  }

  function drawVisualizerIdle() {
    if (!canvas || !canvasCtx) return;
    canvasCtx.fillStyle = 'rgba(17, 24, 39, 0.5)';
    canvasCtx.fillRect(0, 0, canvas.width, canvas.height);

    canvasCtx.lineWidth = 1.5;
    canvasCtx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
    canvasCtx.beginPath();
    canvasCtx.moveTo(0, canvas.height / 2);
    canvasCtx.lineTo(canvas.width, canvas.height / 2);
    canvasCtx.stroke();
  }

  // Initialize on DOM ready
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initElements);
  } else {
    initElements();
  }

  // Export module globally
  window.NIRVoiceRecorder = {
    start: startRecording,
    stop: stopRecording,
    setMode: setRecordingMode,
    switchModel: switchModel,
    setLanguage: setAsrLanguage,
    getLanguage: () => asrLanguage,
    isVoiceInput: false,
    lastAsrLatencyMs: null,
  };
})();
