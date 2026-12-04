'use strict';

const grid = document.getElementById('grid');
const pixels = Array(64).fill(0);
const cells = [];
const status = document.getElementById('status');
const digit = document.getElementById('digit');
const scores = document.getElementById('scores');
const predictButton = document.getElementById('predict');
let revision = 0;
let activePointer = null;
let brush = 16;

function resetResult() {
  revision++;
  digit.textContent = '—';
  scores.replaceChildren();
  status.textContent = 'Ready to predict.';
}

function paint(index, value) {
  if (pixels[index] === value) return;
  pixels[index] = value;
  cells[index].classList.toggle('on', value > 0);
  cells[index].setAttribute('aria-pressed', String(value > 0));
  resetResult();
}

for (let i = 0; i < 64; i++) {
  const cell = document.createElement('button');
  cell.type = 'button';
  cell.dataset.index = String(i);
  cell.setAttribute('aria-label', 'Row ' + (Math.floor(i / 8) + 1) + ', column ' + (i % 8 + 1));
  cell.setAttribute('aria-pressed', 'false');
  cell.addEventListener('click', event => {
    if (event.detail === 0) paint(i, pixels[i] ? 0 : 16);
  });
  grid.append(cell);
  cells.push(cell);
}

grid.addEventListener('pointerdown', event => {
  if (activePointer !== null || event.button !== 0 || !event.target.matches('button')) return;
  event.preventDefault();
  activePointer = event.pointerId;
  const index = Number(event.target.dataset.index);
  brush = pixels[index] ? 0 : 16;
  grid.setPointerCapture(event.pointerId);
  paint(index, brush);
});
grid.addEventListener('pointermove', event => {
  if (event.pointerId !== activePointer) return;
  const cell = document.elementFromPoint(event.clientX, event.clientY);
  if (cell && cell.parentElement === grid && cell.matches('button')) {
    paint(Number(cell.dataset.index), brush);
  }
});
for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  grid.addEventListener(type, event => {
    if (event.pointerId === activePointer) activePointer = null;
  });
}

document.getElementById('clear').addEventListener('click', () => {
  for (let i = 0; i < 64; i++) paint(i, 0);
  resetResult();
});

predictButton.addEventListener('click', async () => {
  if (!pixels.some(Boolean)) {
    status.textContent = 'Draw at least one pixel first.';
    return;
  }
  const current = revision;
  predictButton.disabled = true;
  status.textContent = 'Running inference…';
  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({pixels, top_k: 3}),
      signal: AbortSignal.timeout(10000)
    });
    if (!response.ok) throw new Error('Inference failed');
    const result = await response.json();
    if (revision !== current) return;
    digit.textContent = String(result.predicted_digit);
    scores.replaceChildren(...result.top_predictions.map(item => {
      const row = document.createElement('li');
      row.textContent = item.digit + ': ' + (item.probability * 100).toFixed(1) + '%';
      return row;
    }));
    status.textContent = 'Top three model probabilities';
  } catch {
    if (revision === current) status.textContent = 'Prediction unavailable. Try again.';
  } finally {
    predictButton.disabled = false;
  }
});
