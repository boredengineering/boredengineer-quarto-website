// Progressive-enhancement interactions for Making It Rain (Quarto edition):
// - Interactive before/after comparison sliders (.story-compare)
// - Click-to-load Pollen Robotics Microduck browser simulator (.embed-sim-card)
// - Video mutual-exclusion pause & viewport loop autoplay

(() => {
  const ALLOWED_EMBED_ORIGINS = new Set([
    'https://pollen-robotics-microduck-simulator.hf.space',
  ]);

  function detectWebGLSupport() {
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
      if (!gl) return false;
      const ext = gl.getExtension('WEBGL_lose_context');
      if (ext) ext.loseContext();
      return true;
    } catch {
      return false;
    }
  }

  function initVideos() {
    const videos = Array.from(document.querySelectorAll('.story-figure video'));
    if (!videos.length) return;

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const saveData = Boolean(navigator.connection && navigator.connection.saveData);
    const loopEntries = [];

    for (const video of videos) {
      video.addEventListener('play', () => {
        for (const other of videos) {
          if (other !== video && !other.paused) other.pause();
        }
      });

      if (video.dataset.playback !== 'loop') continue;

      const state = { inView: false, userPaused: false };
      let programmaticPause = false;

      video.addEventListener('pause', () => {
        if (!programmaticPause && state.inView && !reducedMotion.matches && !document.hidden) {
          state.userPaused = true;
        }
        programmaticPause = false;
      });
      video.addEventListener('play', () => {
        state.userPaused = false;
      });

      const syncPlayback = () => {
        if (reducedMotion.matches || saveData || document.hidden) {
          if (!video.paused) {
            programmaticPause = true;
            video.pause();
          }
          return;
        }
        if (state.inView && !state.userPaused) {
          video.muted = true;
          video.play().catch(() => {});
        } else if (!state.inView && !video.paused) {
          programmaticPause = true;
          video.pause();
        }
      };

      loopEntries.push(syncPlayback);

      if ('IntersectionObserver' in window) {
        const io = new IntersectionObserver(
          (entries) => {
            for (const entry of entries) {
              state.inView = entry.isIntersecting && entry.intersectionRatio >= 0.45;
              syncPlayback();
            }
          },
          { threshold: [0, 0.45] },
        );
        io.observe(video);
      }

      reducedMotion.addEventListener('change', syncPlayback);
    }

    if (loopEntries.length) {
      document.addEventListener('visibilitychange', () => {
        for (const sync of loopEntries) sync();
      });
    }
  }

  function initCompares() {
    const figures = document.querySelectorAll('.story-compare[data-compare]');
    for (const figure of figures) {
      const wrap = figure.querySelector('.story-compare-wrap');
      const stage = figure.querySelector('.story-compare-stage');
      const slider = figure.querySelector('.story-compare-slider');
      if (!stage || !slider) continue;

      const applyPos = (rawVal) => {
        const clamped = Math.max(0, Math.min(100, Number.isFinite(rawVal) ? rawVal : 50));
        stage.style.setProperty('--compare-pos', `${clamped}%`);
        if (wrap) {
          wrap.dataset.hideLeft = clamped < 24 ? '1' : '';
          wrap.dataset.hideRight = clamped > 76 ? '1' : '';
        }
      };

      const sync = () => applyPos(Number(slider.value));
      slider.addEventListener('input', sync);
      slider.addEventListener('change', sync);

      let activePointerId = null;
      const setFromClientX = (clientX) => {
        const rect = stage.getBoundingClientRect();
        if (rect.width <= 0) return;
        const pct = Math.round(Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100)));
        slider.value = String(pct);
        applyPos(pct);
      };

      slider.addEventListener('pointerdown', (e) => {
        if (e.pointerType === 'mouse' && e.button !== 0) return;
        activePointerId = e.pointerId;
        setFromClientX(e.clientX);
      });
      slider.addEventListener('pointermove', (e) => {
        if (activePointerId !== e.pointerId) return;
        setFromClientX(e.clientX);
      });
      const endPointer = (e) => {
        if (activePointerId === e.pointerId) activePointerId = null;
      };
      slider.addEventListener('pointerup', endPointer);
      slider.addEventListener('pointercancel', endPointer);
    }
  }

  function initSimEmbeds() {
    const cards = document.querySelectorAll('.embed-sim-card[data-embed-sim]');
    if (!cards.length) return;

    const webglAvailable = detectWebGLSupport();

    for (const card of cards) {
      const rawSrc = card.dataset.embedSrc || '';
      const title = card.dataset.embedTitle || 'Interactive Simulator';
      const launchBtn = card.querySelector('[data-embed-launch]');
      const closeBtn = card.querySelector('[data-embed-close]');
      const stage = card.querySelector('[data-embed-stage]');
      const notice = card.querySelector('[data-embed-notice]');
      if (!launchBtn || !closeBtn || !stage) continue;

      let validatedUrl = '';
      try {
        const parsed = new URL(rawSrc);
        if (ALLOWED_EMBED_ORIGINS.has(parsed.origin)) {
          validatedUrl = parsed.href;
        }
      } catch {
        continue;
      }
      if (!validatedUrl) continue;

      if (!webglAvailable && notice) {
        notice.hidden = false;
      }

      launchBtn.addEventListener('click', () => {
        if (!stage.querySelector('iframe')) {
          const loading = document.createElement('div');
          loading.className = 'embed-sim-loading';
          loading.setAttribute('role', 'status');
          loading.textContent = 'Loading Pollen Robotics simulator from Hugging Face Spaces…';
          stage.appendChild(loading);

          const iframe = document.createElement('iframe');
          iframe.className = 'embed-sim-iframe';
          iframe.src = validatedUrl;
          iframe.title = title;
          iframe.loading = 'lazy';
          iframe.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-pointer-lock');
          iframe.setAttribute('allow', 'gamepad; fullscreen');
          iframe.setAttribute('referrerpolicy', 'no-referrer');
          iframe.addEventListener(
            'load',
            () => {
              loading.hidden = true;
            },
            { once: true },
          );
          stage.appendChild(iframe);
        }
        stage.hidden = false;
        launchBtn.hidden = true;
        closeBtn.hidden = false;
        closeBtn.focus();
      });

      closeBtn.addEventListener('click', () => {
        stage.replaceChildren();
        stage.hidden = true;
        closeBtn.hidden = true;
        launchBtn.hidden = false;
        launchBtn.focus();
      });
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
      initVideos();
      initCompares();
      initSimEmbeds();
    });
  } else {
    initVideos();
    initCompares();
    initSimEmbeds();
  }
})();
