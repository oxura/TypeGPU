const observers = new Map<HTMLElement, () => void>();
let restoreHooks: (() => void) | undefined;

// Hook only while previews are running. A canvas can be mounted later by React, and
// asking for its context up front would lock it to the wrong backend.
function observeMethod<Key extends string, Args extends unknown[], Result>(
  prototype: Record<Key, (...args: Args) => Result>,
  key: Key,
) {
  const original = prototype[key];
  function observed(this: GPUCanvasContext | ImageBitmapRenderingContext, ...args: Args) {
    const result = original.apply(this, args);
    const { canvas } = this;
    if (canvas instanceof HTMLCanvasElement) {
      for (const [preview, frame] of observers) {
        if (preview.contains(canvas)) frame();
      }
    }
    return result;
  }

  prototype[key] = observed;
  return () => {
    if (prototype[key] === observed) prototype[key] = original;
  };
}

function installHooks() {
  const restoreGPU =
    typeof GPUCanvasContext !== 'undefined'
      ? observeMethod(GPUCanvasContext.prototype, 'getCurrentTexture')
      : undefined;
  // The WebGL backend renders offscreen and transfers its result to the visible canvas.
  const restoreBitmap =
    typeof ImageBitmapRenderingContext !== 'undefined'
      ? observeMethod(ImageBitmapRenderingContext.prototype, 'transferFromImageBitmap')
      : undefined;

  return () => {
    restoreGPU?.();
    restoreBitmap?.();
  };
}

/** Measures the example's frame cadence, not GPU execution time. */
export function observeExampleFrames(preview: HTMLElement, update: (ms: number | null) => void) {
  let lastFrame: number | undefined;
  let start = 0;
  let intervals = 0;
  let idleTimer: number | undefined;

  function reset() {
    window.clearTimeout(idleTimer);
    lastFrame = undefined;
    intervals = 0;
    update(null);
  }

  function frame() {
    // The document timeline gives all passes (and all canvases) in one frame the same
    // timestamp, even when the example renders outside requestAnimationFrame.
    const time = document.timeline.currentTime;
    if (document.hidden || typeof time !== 'number' || time === lastFrame) return;

    if (lastFrame === undefined) {
      start = lastFrame = time;
      return;
    }
    lastFrame = time;
    intervals++;
    const elapsed = time - start;
    if (elapsed < 100) return;

    const average = elapsed / intervals;
    start = time;
    intervals = 0;
    update(average);

    // Expire stale readings without imposing a minimum FPS on slow examples.
    window.clearTimeout(idleTimer);
    idleTimer = window.setTimeout(reset, Math.max(1000, average * 3));
  }

  restoreHooks ??= installHooks();
  observers.set(preview, frame);
  document.addEventListener('visibilitychange', reset);
  return () => {
    document.removeEventListener('visibilitychange', reset);
    window.clearTimeout(idleTimer);
    observers.delete(preview);
    if (observers.size === 0) {
      restoreHooks?.();
      restoreHooks = undefined;
    }
  };
}
