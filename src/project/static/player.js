/**
 * Video-style timeline & playback controller:
 * play/pause, draggable scrub bar, 0.1x..8x log speed slider, fast-forward,
 * arbitrary formation markers, and keyboard shortcuts.
 */

export class Player {
  constructor({ duration = 1.0, onSeek } = {}) {
    this.duration = duration;
    this.t = 0.0;
    this.speed = 1.0;
    this._vel = 0.0;
    this.playing = false;
    this.loop = false;
    this.onSeek = onSeek;

    this.track = document.getElementById('scrub-track');
    this.fill = document.getElementById('scrub-fill');
    this.thumb = document.getElementById('scrub-thumb');
    this.btnPlay = document.getElementById('btn-play');
    this.btnBack = document.getElementById('btn-step-back');
    this.btnFwd = document.getElementById('btn-step-fwd');
    this.btnFF = document.getElementById('btn-ff');
    this.btnLoop = document.getElementById('btn-loop');
    this.timeEl = document.getElementById('player-time');
    this.badgeEl = document.getElementById('time-badge');
    this.speedSlider = document.getElementById('speed-slider');
    this.speedReadout = document.getElementById('speed-readout');
    this.speedChips = [...document.querySelectorAll('.btn-chip[data-speed]')];

    this._bind();
    this._syncUI();
  }

  setTimeline(data) {
    this.duration=data.report.duration;
    this.track.querySelectorAll('.scrub-marker').forEach(el=>el.remove());
    const allMarkers=[0,...data.report.formation_times];
    const indices = allMarkers.length <= 20
      ? allMarkers.map((_, i) => i)
      : [...new Set([0, 1, 2, 3, 4, ...Array.from({length: 12}, (_, k) => Math.round(k * (allMarkers.length - 1) / 11)), allMarkers.length - 1])].sort((a, b) => a - b);
    indices.forEach((i)=>{
      const time = allMarkers[i];
      const b=document.createElement('button');
      b.className='scrub-marker marker-img';
      b.style.left=`${time/this.duration*100}%`;
      b.title=i ? `Image ${i} formed · ${time.toFixed(2)} s` : '0: All systems synced';
      b.setAttribute('aria-label',b.title);
      b.textContent=allMarkers.length<=12 ? (i ? `${i}` : '0') : (i <= 3 ? `${i}` : '·');
      b.addEventListener('pointerdown',e=>e.stopPropagation());
      b.addEventListener('click',e=>{e.stopPropagation();this.setPlaying(false);this.setTime(time);});
      this.track.appendChild(b);
    });
    this.setTime(0);
  }

  setPlaying(p) {
    if (p && !this.playing) {
      if (this.t >= this.duration - 1e-4) this.t = 0.0;
      this._vel = 0.0;
    }
    this.playing = p;
    if (!p) this._vel = 0.0;
    this._syncUI();
  }

  togglePlay() {
    this.setPlaying(!this.playing);
  }

  setSpeed(s) {
    this.speed = Math.max(0.1, Math.min(8.0, s));
    this.speedSlider.value = Math.log10(this.speed).toFixed(4);
    this._syncUI();
  }

  setTime(t) {
    this.t = Math.max(0, Math.min(this.duration, t));
    this._syncUI();
    this.onSeek?.(this.t);
  }

  tick(dtWall) {
    if (!this.playing) return;
    // Smooth speed ease-in on start and ease-out near the end of playback
    const rem = Math.max(0, this.duration - this.t);
    const tailScale = rem < 0.45 ? Math.max(0.18, Math.sin((rem / 0.45) * (Math.PI / 2))) : 1.0;
    const targetVel = this.speed * tailScale;
    const alpha = 1.0 - Math.exp(-dtWall / 0.18);
    this._vel += (targetVel - this._vel) * alpha;
    this.t += dtWall * this._vel;
    if (this.t >= this.duration) {
      if (this.loop) {
        this.t = 0.0;
        this._vel = 0.0;
      } else {
        this.t = this.duration;
        this.playing = false;
        this._vel = 0.0;
      }
    }
    this._syncUI();
  }

  _syncUI() {
    const pct = (this.t / this.duration) * 100;
    this.fill.style.width = `${pct}%`;
    this.thumb.style.left = `${pct}%`;
    this.btnPlay.textContent = this.playing ? '⏸' : '▶';
    this.btnLoop.classList.toggle('active', this.loop);
    this.timeEl.textContent = `${this.t.toFixed(2)} / ${this.duration.toFixed(0)} s`;
    this.badgeEl.textContent = `t = ${this.t.toFixed(2)} s · ${this.speed.toFixed(2)}×`;
    this.speedReadout.textContent = `${this.speed.toFixed(2)}×`;
    this.btnFF.classList.toggle('active', this.speed > 1.5);
    for (const chip of this.speedChips) {
      const val = parseFloat(chip.dataset.speed);
      chip.classList.toggle('active', Math.abs(val - this.speed) < 0.03);
    }
  }

  _bind() {
    this.btnPlay.addEventListener('click', () => this.togglePlay());
    this.btnBack.addEventListener('click', () => {
      this.setPlaying(false);
      this.setTime(this.t - 1 / 60);
    });
    this.btnFwd.addEventListener('click', () => {
      this.setPlaying(false);
      this.setTime(this.t + 1 / 60);
    });
    this.btnFF.addEventListener('click', () => {
      const cycle = [2, 4, 8, 1];
      const next = cycle.find((v) => v > this.speed + 0.05) ?? 1;
      this.setSpeed(next);
    });
    this.btnLoop.addEventListener('click', () => {
      this.loop = !this.loop;
      this._syncUI();
    });

    this.speedSlider.addEventListener('input', () => {
      const v = Math.pow(10, parseFloat(this.speedSlider.value));
      this.speed = Math.max(0.1, Math.min(8.0, v));
      this._syncUI();
    });

    for (const chip of this.speedChips) {
      chip.addEventListener('click', () => this.setSpeed(parseFloat(chip.dataset.speed)));
    }

    for (const m of this.track.querySelectorAll('.scrub-marker')) {
      m.addEventListener('pointerdown', (e) => e.stopPropagation());
      m.addEventListener('click', (e) => {
        e.stopPropagation();
        this.setTime(parseFloat(m.dataset.time));
      });
    }

    // Draggable scrub bar: pauses while dragging, restores on release
    let dragging = false;
    let wasPlaying = false;
    const seekFromEvent = (e) => {
      const rect = this.track.getBoundingClientRect();
      const f = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      this.setTime(f * this.duration);
    };

    this.track.addEventListener('pointerdown', (e) => {
      dragging = true;
      wasPlaying = this.playing;
      this.setPlaying(false);
      this.track.setPointerCapture(e.pointerId);
      seekFromEvent(e);
    });
    this.track.addEventListener('pointermove', (e) => {
      if (dragging) seekFromEvent(e);
    });
    this.track.addEventListener('pointerup', () => {
      if (!dragging) return;
      dragging = false;
      if (wasPlaying) this.setPlaying(true);
    });

    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        this.togglePlay();
      } else if (e.key === ',') {
        this.setPlaying(false);
        this.setTime(this.t - 1 / 60);
      } else if (e.key === '.') {
        this.setPlaying(false);
        this.setTime(this.t + 1 / 60);
      } else if (e.key === 'ArrowLeft') {
        this.setTime(this.t - 1.0);
      } else if (e.key === 'ArrowRight') {
        this.setTime(this.t + 1.0);
      } else if (e.key === '[') {
        this.setSpeed(this.speed / 1.5);
      } else if (e.key === ']') {
        this.setSpeed(this.speed * 1.5);
      }
    });
  }
}
