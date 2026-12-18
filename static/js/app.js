/* Local browser behavior. No CDN, eval, external font or remote API is used. */
(() => {
  'use strict';
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  // Cinematic opening: always skippable, keyboard accessible and reduced-motion aware.
  const intro = $('#cinematicIntro');
  const hideIntro = () => { if (intro) intro.classList.add('is-hidden'); };
  if (intro) {
    $$('[data-skip-intro]').forEach(button => button.addEventListener('click', hideIntro));
    window.setTimeout(hideIntro, reducedMotion ? 0 : 3400);
    intro.addEventListener('transitionend', () => { intro.setAttribute('aria-hidden', 'true'); });
  }

  // Mobile navigation with Escape dismissal and focus restoration.
  const navToggle = $('[data-nav-toggle]');
  const nav = $('[data-nav]');
  if (navToggle && nav) {
    const closeNav = () => { nav.classList.remove('is-open'); navToggle.setAttribute('aria-expanded', 'false'); };
    navToggle.addEventListener('click', () => {
      const open = nav.classList.toggle('is-open');
      navToggle.setAttribute('aria-expanded', String(open));
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && nav.classList.contains('is-open')) { closeNav(); navToggle.focus(); }
    });
    $$('a', nav).forEach(link => link.addEventListener('click', closeNav));
  }

  // Gentle reveal transitions; content remains visible when IntersectionObserver is unavailable.
  const reveals = $$('.reveal');
  if (reducedMotion || !('IntersectionObserver' in window)) {
    reveals.forEach(element => element.classList.add('is-visible'));
  } else {
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => { if (entry.isIntersecting) { entry.target.classList.add('is-visible'); observer.unobserve(entry.target); } });
    }, { threshold: 0.08, rootMargin: '0px 0px -30px' });
    reveals.forEach(element => observer.observe(element));
  }

  // A small local ambient network canvas; it never collects or transmits data.
  const canvas = $('#ambientCanvas');
  if (canvas && !reducedMotion) {
    const context = canvas.getContext('2d');
    let width = 0, height = 0, particles = [], frame = 0;
    const styles = getComputedStyle(document.body);
    const accent = styles.getPropertyValue('--accent').trim() || '#55e6d4';
    const accent2 = styles.getPropertyValue('--accent2').trim() || '#4aa8ff';
    const resize = () => {
      const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
      width = window.innerWidth; height = window.innerHeight;
      canvas.width = width * ratio; canvas.height = height * ratio;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      const count = Math.min(42, Math.max(16, Math.floor(width / 38)));
      particles = Array.from({ length: count }, (_, i) => ({
        x: (i * 97.3) % width, y: (i * 57.7) % height,
        vx: ((i % 5) - 2) * 0.055, vy: ((i % 7) - 3) * 0.04,
        r: i % 4 === 0 ? 2 : 1.1
      }));
    };
    const draw = () => {
      context.clearRect(0, 0, width, height);
      particles.forEach((p, i) => {
        p.x += p.vx; p.y += p.vy;
        if (p.x < -10) p.x = width + 10; if (p.x > width + 10) p.x = -10;
        if (p.y < -10) p.y = height + 10; if (p.y > height + 10) p.y = -10;
        context.beginPath(); context.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        context.fillStyle = i % 3 ? accent : accent2; context.globalAlpha = 0.32; context.fill();
        for (let j = i + 1; j < particles.length; j++) {
          const q = particles[j]; const dx = p.x - q.x, dy = p.y - q.y; const distance = Math.hypot(dx, dy);
          if (distance < 125) {
            context.beginPath(); context.moveTo(p.x, p.y); context.lineTo(q.x, q.y);
            context.strokeStyle = accent; context.globalAlpha = (1 - distance / 125) * 0.09; context.lineWidth = 0.6; context.stroke();
          }
        }
      });
      context.globalAlpha = 1; frame = requestAnimationFrame(draw);
    };
    resize(); draw(); window.addEventListener('resize', resize);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) cancelAnimationFrame(frame); else frame = requestAnimationFrame(draw);
    });
  }

  // Upload drag/drop and filename feedback.
  const dropZone = $('[data-drop-zone]');
  if (dropZone) {
    const input = $('input[type=file]', dropZone); const fileName = $('[data-file-name]', dropZone);
    const showFile = () => { if (fileName) fileName.textContent = input.files.length ? input.files[0].name : 'No file selected · .csv / .zip'; };
    input.addEventListener('change', showFile);
    ['dragenter', 'dragover'].forEach(type => dropZone.addEventListener(type, event => { event.preventDefault(); dropZone.classList.add('is-dragging'); }));
    ['dragleave', 'drop'].forEach(type => dropZone.addEventListener(type, event => { event.preventDefault(); dropZone.classList.remove('is-dragging'); }));
    dropZone.addEventListener('drop', event => { if (event.dataTransfer.files.length) { input.files = event.dataTransfer.files; showFile(); } });
  }

  // Dynamic schema controls: ten feature selectors and ten corresponding value editors.
  const configure = $('[data-configure-form]');
  if (configure) {
    const readJSON = id => { try { return JSON.parse($(id).textContent); } catch (_) { return {}; } };
    const metadata = readJSON('#column-metadata');
    const initialValues = readJSON('#initial-values');
    const catalog = readJSON('#feature-catalog');
    const featureSelects = $$('.feature-select', configure);
    const catalogByName = Object.fromEntries((Array.isArray(catalog) ? catalog : []).map(item => [item.name, item]));
    const makeElement = (index, name, info) => {
      const old = $(`[data-value-input][name="value_${index}"]`);
      const previous = old ? old.value : (initialValues[name] ?? '');
      let element;
      if (info.numeric) {
        element = document.createElement('input'); element.type = 'number'; element.step = 'any';
        element.value = previous || info.median || info.min || 0;
      } else {
        element = document.createElement('select');
        const values = info.values && info.values.length ? info.values : [info.top || ''];
        values.forEach(value => { const option = document.createElement('option'); option.value = value; option.textContent = value; element.appendChild(option); });
        element.value = previous || values[0];
      }
      element.id = `value_${index}`; element.name = `value_${index}`; element.required = true; element.setAttribute('data-value-input', '');
      return element;
    };
    const updateHelp = select => {
      const index = select.dataset.featureIndex; const name = select.value; const info = metadata[name] || {};
      const card = select.closest('.feature-select-card'); const help = $('[data-column-help]', card);
      if (help) help.textContent = `${info.dtype || 'column'} · ${info.unique ?? '—'} unique · ${info.missing ?? 0} missing`;
      const label = $('[data-feature-label]', card); const known = catalogByName[name];
      if (label) label.textContent = known ? known.label : name;
    };
    const renderValue = select => {
      const index = Number(select.dataset.featureIndex); const name = select.value; const info = metadata[name] || { numeric: true };
      const field = $(`[data-value-field="${index}"]`, configure); if (!field) return;
      const oldInput = $('[data-value-input]', field); if (oldInput) oldInput.remove();
      const label = $('[data-value-label]', field); const known = catalogByName[name];
      if (label) { label.textContent = known ? known.label : name; const small = document.createElement('small'); small.textContent = name; label.appendChild(small); }
      field.appendChild(makeElement(index, name, info));
      const help = $('[data-value-help]', field); if (help) help.textContent = known ? `${name} · ${known.unit}` : `${name} · ${info.numeric ? 'numeric' : 'categorical'}`;
      updateHelp(select);
    };
    featureSelects.forEach(select => { updateHelp(select); select.addEventListener('change', () => renderValue(select)); });
    configure.addEventListener('submit', event => {
      const values = featureSelects.map(select => select.value);
      const duplicate = values.length !== new Set(values).size;
      const target = $('[name=target]', configure);
      let message = '';
      if (duplicate) message = 'Choose ten different feature columns; duplicate selections are not allowed.';
      else if (target && values.includes(target.value)) message = 'The target must be different from all ten input features.';
      let error = $('.form-error', configure);
      if (message) {
        event.preventDefault();
        if (!error) { error = document.createElement('div'); error.className = 'flash flash-error form-error'; configure.prepend(error); }
        error.textContent = message; error.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'center' });
      } else if (error) error.remove();
    });
  }

  // Live processing console. Progress is derived from server job stage, never a fake timer.
  const processing = $('[data-processing-page]');
  if (processing) {
    const statusUrl = processing.dataset.statusUrl;
    const stageElements = $$('.processing-stage', processing);
    const bar = $('[data-progress-bar]', processing); const percent = $('[data-progress-percent]', processing);
    const label = $('[data-progress-label]', processing); const jobStatus = $('[data-job-status]', processing);
    const complete = $('[data-processing-complete]', processing); const errorBox = $('[data-processing-error]', processing);
    const log = $('[data-live-log]', processing); const started = Date.now(); let lastSignature = '', timer = null, finished = false;
    const elapsed = $('[data-elapsed]', processing);
    const clock = window.setInterval(() => { if (elapsed) { const seconds = Math.floor((Date.now() - started) / 1000); elapsed.textContent = `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`; } }, 1000);
    const addLog = (stage, detail) => {
      if (!log) return; const empty = $('p:only-child', log); if (empty && empty.textContent.includes('Waiting')) log.innerHTML = '';
      const line = document.createElement('p'); const number = document.createElement('span');
      number.textContent = String(stage + 1).padStart(2, '0'); line.appendChild(number); line.appendChild(document.createTextNode(detail || 'Worker heartbeat'));
      log.appendChild(line); log.scrollTop = log.scrollHeight;
    };
    const render = state => {
      const current = Number(state.stage ?? -1); const status = state.status || 'queued';
      const signature = `${status}/${current}/${state.detail || ''}`;
      if (signature !== lastSignature) { addLog(Math.max(0, current), state.detail); lastSignature = signature; }
      stageElements.forEach((element, index) => {
        element.classList.remove('is-pending', 'is-running', 'is-complete', 'is-error');
        let stageStatus = 'pending';
        if (status === 'complete' || index < current) stageStatus = 'complete';
        else if (index === current && status === 'error') stageStatus = 'error';
        else if (index === current && ['running', 'queued'].includes(status)) stageStatus = 'running';
        element.classList.add(`is-${stageStatus}`);
        const statusLabel = $('[data-stage-status]', element); if (statusLabel) statusLabel.textContent = stageStatus === 'complete' ? 'Complete' : stageStatus === 'running' ? 'Running' : stageStatus === 'error' ? 'Error' : 'Pending';
        if (index === current && state.detail) { const detail = $('[data-stage-detail]', element); if (detail) detail.textContent = state.detail; }
      });
      const fraction = status === 'complete' ? 1 : Math.max(0, Math.min(0.99, (current + (status === 'running' ? 0.35 : 0)) / 10));
      const value = Math.round(fraction * 100); if (bar) bar.style.width = `${value}%`; if (percent) percent.textContent = `${value}%`;
      if (label) label.textContent = state.detail || 'Waiting for local worker'; if (jobStatus) jobStatus.textContent = status.toUpperCase();
      if (status === 'complete') {
        finished = true; clearInterval(timer); clearInterval(clock); if (complete) complete.hidden = false;
        const summary = $('[data-complete-summary]', processing); if (summary && state.prediction) summary.textContent = `${state.prediction.label || 'Prediction'} · metrics and SQLite record are ready.`;
        const resultLink = $('[data-result-link]', processing); if (resultLink && state.result_url) resultLink.href = state.result_url;
      } else if (status === 'error') {
        finished = true; clearInterval(timer); clearInterval(clock); if (errorBox) { errorBox.hidden = false; const message = $('[data-error-message]', errorBox); if (message) message.textContent = state.error || state.detail || 'The worker stopped unexpectedly.'; }
      }
    };
    const poll = async () => {
      if (finished) return;
      try {
        const response = await fetch(statusUrl, { headers: { 'Accept': 'application/json' }, credentials: 'same-origin', cache: 'no-store' });
        if (!response.ok) throw new Error(`Status request returned HTTP ${response.status}`);
        render(await response.json());
      } catch (error) {
        if (label) label.textContent = 'Connection interrupted; retrying local status request…';
        if (jobStatus) jobStatus.textContent = 'RETRYING';
      }
    };
    poll(); timer = window.setInterval(poll, 650);
  }
})();
