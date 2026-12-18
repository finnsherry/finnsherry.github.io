import { InputButtons, InputForm } from "/utils/input.js";
import { imageFileToArray } from "/utils/imageio.js";

const NUM_PARAMS = 11;
const NUM_COEFFICIENTS = [1, 3, 6]; // per order
const CUTOFF = 3.5; // in Mahalanobis distance
const LR_SCALE = [1, 1, 5, 5, 5, 5, 5, 5, 5, 5, 5];

class Splatter {
  constructor(target, width, height, N, order) {
    this.target = target;
    this.W = width;
    this.H = height;
    this.S = Math.max(width, height);
    this.N = N;
    this.order = order;
    this.numParams = 5 + NUM_COEFFICIENTS[order];

    this.params = new Float64Array(N * NUM_PARAMS);
    this.grads = new Float64Array(N * NUM_PARAMS);
    this.m = new Float64Array(N * NUM_PARAMS);
    this.v = new Float64Array(N * NUM_PARAMS);
    this.t = 0;

    this.image = new Float64Array(width * height);
    this.residual = new Float64Array(width * height);

    this.minLogScale = Math.log(0.5 / this.S);
    this.maxLogScale = Math.log(1);

    this.initialise();
  }

  initialise() {
    const { target, W, H, S, N, params } = this;
    const cdf = new Float64Array(W * H);
    let total = 0;
    for (let k = 0; k < W * H; k++) {
      total += Math.max(target[k], 0) + 1e-3;
      cdf[k] = total;
    }
    const logScale = Math.log(0.5 / Math.sqrt(N) * Math.min(W, H) / S);
    for (let n = 0; n < N; n++) {
      const r = Math.random() * total;
      let lo = 0, hi = W * H - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (cdf[mid] < r) lo = mid + 1; else hi = mid;
      }
      const i = lo % W, j = Math.floor(lo / W);
      const o = n * NUM_PARAMS;
      params[o] = (i + Math.random()) / S;
      params[o + 1] = (j + Math.random()) / S;
      params[o + 2] = logScale;
      params[o + 3] = logScale;
      params[o + 4] = Math.random() * Math.PI;
      params[o + 5] = 0.3;
    }
  }

  copyFrom(other) {
    const { params, N, numParams } = this;
    params.fill(0);
    for (let n = 0; n < N; n++) {
      const o = n * NUM_PARAMS;
      for (let k = 0; k < Math.min(numParams, other.numParams); k++) {
        params[o + k] = other.params[o + k];
      }
    }
  }

  splat(n) {
    const { params, W, H, S } = this;
    const o = n * NUM_PARAMS;
    const mx = params[o], my = params[o + 1];
    const sx = Math.exp(params[o + 2]), sy = Math.exp(params[o + 3]);
    const theta = params[o + 4];
    const c = Math.cos(theta), s = Math.sin(theta);
    const ex = CUTOFF * Math.sqrt(sx * sx * c * c + sy * sy * s * s);
    const ey = CUTOFF * Math.sqrt(sx * sx * s * s + sy * sy * c * c);
    return {
      mx, my, c, s,
      isx: 1 / sx,
      isy: 1 / sy,
      p0: params[o + 5],
      b1: params[o + 6], b2: params[o + 7],
      h11: params[o + 8], h12: params[o + 9], h22: params[o + 10],
      i0: Math.max(0, Math.floor((mx - ex) * S)),
      i1: Math.min(W - 1, Math.ceil((mx + ex) * S)),
      j0: Math.max(0, Math.floor((my - ey) * S)),
      j1: Math.min(H - 1, Math.ceil((my + ey) * S)),
    };
  }

  render() {
    const { image, W, N, S } = this;
    const cutoff2 = CUTOFF * CUTOFF;
    image.fill(0);
    for (let n = 0; n < N; n++) {
      const { mx, my, c, s, isx, isy, p0, b1, b2, h11, h12, h22, i0, i1, j0, j1 } = this.splat(n);
      const c0 = p0 - h11 - h22;
      for (let j = j0; j <= j1; j++) {
        const dy = (j + 0.5) / S - my;
        const row = j * W;
        for (let i = i0; i <= i1; i++) {
          const dx = (i + 0.5) / S - mx;
          const z1 = (c * dx + s * dy) * isx;
          const z2 = (-s * dx + c * dy) * isy;
          const q = z1 * z1 + z2 * z2;
          if (q > cutoff2) continue;
          const p = c0 + b1 * z1 + b2 * z2 + h11 * z1 * z1 + 2 * h12 * z1 * z2 + h22 * z2 * z2;
          image[row + i] += p * Math.exp(-0.5 * q);
        }
      }
    }
    return image;
  }

  loss() {
    const { image, target, residual } = this;
    let sum = 0;
    for (let k = 0; k < image.length; k++) {
      const r = image[k] - target[k];
      residual[k] = r;
      sum += r * r;
    }
    return sum / image.length;
  }

  backward() {
    const { residual, grads, W, N, S } = this;
    const scale = 2 / residual.length;
    const cutoff2 = CUTOFF * CUTOFF;
    for (let n = 0; n < N; n++) {
      const { mx, my, c, s, isx, isy, p0, b1, b2, h11, h12, h22, i0, i1, j0, j1 } = this.splat(n);
      const c0 = p0 - h11 - h22;
      let gmx = 0, gmy = 0, glsx = 0, glsy = 0, gth = 0;
      let gp0 = 0, gb1 = 0, gb2 = 0, gh11 = 0, gh12 = 0, gh22 = 0;
      for (let j = j0; j <= j1; j++) {
        const dy = (j + 0.5) / S - my;
        const row = j * W;
        for (let i = i0; i <= i1; i++) {
          const dx = (i + 0.5) / S - mx;
          const a = c * dx + s * dy;
          const b = -s * dx + c * dy;
          const z1 = a * isx, z2 = b * isy;
          const q = z1 * z1 + z2 * z2;
          if (q > cutoff2) continue;
          const rg = residual[row + i] * Math.exp(-0.5 * q);
          const p = c0 + b1 * z1 + b2 * z2 + h11 * z1 * z1 + 2 * h12 * z1 * z2 + h22 * z2 * z2;
          gp0 += rg;
          gb1 += rg * z1;
          gb2 += rg * z2;
          gh11 += rg * (z1 * z1 - 1);
          gh12 += rg * 2 * z1 * z2;
          gh22 += rg * (z2 * z2 - 1);
          const gz1 = rg * (b1 + 2 * h11 * z1 + 2 * h12 * z2 - p * z1);
          const gz2 = rg * (b2 + 2 * h12 * z1 + 2 * h22 * z2 - p * z2);
          const ga = gz1 * isx, gb = gz2 * isy;
          gmx -= ga * c - gb * s;
          gmy -= ga * s + gb * c;
          glsx -= gz1 * z1;
          glsy -= gz2 * z2;
          gth += ga * b - gb * a;
        }
      }
      const o = n * NUM_PARAMS;
      grads[o] = scale * gmx;
      grads[o + 1] = scale * gmy;
      grads[o + 2] = scale * glsx;
      grads[o + 3] = scale * glsy;
      grads[o + 4] = scale * gth;
      grads[o + 5] = scale * gp0;
      grads[o + 6] = scale * gb1;
      grads[o + 7] = scale * gb2;
      grads[o + 8] = scale * gh11;
      grads[o + 9] = scale * gh12;
      grads[o + 10] = scale * gh22;
    }
    return grads;
  }

  step(lr, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
    this.render();
    const loss = this.loss();
    this.backward();

    const { params, grads, m, v, N, W, H, S, numParams } = this;
    this.t++;
    const bc1 = 1 - Math.pow(beta1, this.t);
    const bc2 = 1 - Math.pow(beta2, this.t);
    for (let n = 0; n < N; n++) {
      for (let k = n * NUM_PARAMS; k < n * NUM_PARAMS + numParams; k++) {
        const g = grads[k];
        m[k] = beta1 * m[k] + (1 - beta1) * g;
        v[k] = beta2 * v[k] + (1 - beta2) * g * g;
        params[k] -= lr * LR_SCALE[k % NUM_PARAMS] * (m[k] / bc1) / (Math.sqrt(v[k] / bc2) + eps);
      }
      const o = n * NUM_PARAMS;
      params[o] = Math.min(Math.max(params[o], 0), W / S);
      params[o + 1] = Math.min(Math.max(params[o + 1], 0), H / S);
      params[o + 2] = Math.min(Math.max(params[o + 2], this.minLogScale), this.maxLogScale);
      params[o + 3] = Math.min(Math.max(params[o + 3], this.minLogScale), this.maxLogScale);
    }
    return loss;
  }
}

const container = document.getElementsByClassName("content-container")[0];
const inputForm = new InputForm(container);
const parameters = [
  { label: "N", shownLabel: "Number of splats", defaultValue: 2 },
  { label: "maxSteps", shownLabel: "Maximum number of steps", defaultValue: 2000 },
];
parameters.forEach(parameter => inputForm.addNumber(parameter));
const inputButtons = new InputButtons(container);
const submit = inputButtons.addButton({ label: "submit", shownLabel: "Fit" });
const pause = inputButtons.addButton({ label: "pause", shownLabel: "Pause" });

const status = document.createElement("p");
container.appendChild(status);

const { array: target, width: gridWidth, height: gridHeight } = await imageFileToArray("MNIST0.png");

// One figure per panel, side by side on wide screens and stacked on narrow ones (see .canvas-row).
const row = document.createElement("div");
row.classList.add("canvas-row");
container.appendChild(row);

function addPanel(title) {
  const figure = document.createElement("figure");
  const canvas = document.createElement("canvas");
  canvas.width = gridWidth;
  canvas.height = gridHeight;
  const caption = document.createElement("figcaption");
  caption.textContent = title;
  figure.append(caption, canvas);
  row.appendChild(figure);
  const ctx = canvas.getContext("2d");
  return { title, caption, ctx, imageData: ctx.createImageData(gridWidth, gridHeight) };
}

const targetPanel = addPanel("Target");
const gaussianPanel = addPanel("Gaussian Splatting");
const hermitePanel = addPanel("🐷 HOGS 🐷 (order 2)");

function drawArray(array, panel) {
  const data = panel.imageData.data;
  for (let k = 0; k < gridWidth * gridHeight; k++) {
    const v = 255 * Math.min(Math.max(array[k], 0), 1);
    data[4 * k] = data[4 * k + 1] = data[4 * k + 2] = v;
    data[4 * k + 3] = 255;
  }
  panel.ctx.putImageData(panel.imageData, 0, 0);
}

let rafId = null;
let paused = false;

function runSplatting() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  paused = false;
  pause.textContent = "Pause";

  const N = parseInt(inputForm.readNumber("N"));
  const maxSteps = parseInt(inputForm.readNumber("maxSteps"));
  const lr = 0.005;

  // Both fits start from the same splats.
  const gaussian = new Splatter(target, gridWidth, gridHeight, N, 0);
  const hermite = new Splatter(target, gridWidth, gridHeight, N, 2);
  hermite.copyFrom(gaussian);
  drawArray(target, targetPanel);

  let step = 0;
  let lossGaussian = NaN, lossHermite = NaN;
  function optimiseStep() {
    lossGaussian = gaussian.step(lr);
    lossHermite = hermite.step(lr);
    step++;
    drawArray(gaussian.render(), gaussianPanel);
    drawArray(hermite.render(), hermitePanel);
    gaussianPanel.caption.textContent = `${gaussianPanel.title}: MSE ${lossGaussian.toExponential(3)}`;
    hermitePanel.caption.textContent = `${hermitePanel.title}: MSE ${lossHermite.toExponential(3)}`;
    status.textContent = `Step ${step}`;

    if (step < maxSteps && !paused) {
      rafId = requestAnimationFrame(optimiseStep);
    } else {
      rafId = null;
    }
  }
  rafId = requestAnimationFrame(optimiseStep);
  pause.onclick = () => {
    paused = !paused;
    pause.textContent = paused ? "Resume" : "Pause";
    if (!paused && rafId === null && step < maxSteps) {
      rafId = requestAnimationFrame(optimiseStep);
    }
  };
}

runSplatting();
submit.addEventListener("click", runSplatting);
