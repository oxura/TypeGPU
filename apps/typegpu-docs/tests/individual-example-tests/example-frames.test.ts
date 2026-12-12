/**
 * @vitest-environment jsdom
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { observeExampleFrames } from '../../src/utils/examples/observeExampleFrames.ts';

class CanvasContext {
  readonly texture = {};
  constructor(readonly canvas: HTMLCanvasElement) {}

  getCurrentTexture() {
    return this.texture;
  }
}

class BitmapContext {
  image: ImageBitmap | null = null;
  constructor(readonly canvas: HTMLCanvasElement) {}

  transferFromImageBitmap(image: ImageBitmap | null) {
    this.image = image;
  }
}

function preview() {
  const root = document.createElement('div');
  const update = vi.fn<(ms: number | null) => void>();
  const stop = observeExampleFrames(root, update);
  const canvas = root.appendChild(document.createElement('canvas'));
  return { root, update, stop, context: new CanvasContext(canvas) };
}

describe('example frame cadence', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal('GPUCanvasContext', CanvasContext);
    vi.stubGlobal('ImageBitmapRenderingContext', BitmapContext);
    Object.defineProperty(document, 'timeline', {
      configurable: true,
      value: {
        get currentTime() {
          return performance.now();
        },
      },
    });
  });

  afterEach(() => {
    Reflect.deleteProperty(document, 'timeline');
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('measures the wait between renders, not unrelated RAFs or individual passes', async () => {
    const { context, update, stop } = preview();
    try {
      const unrelated = new CanvasContext(document.createElement('canvas'));
      const work = Promise.withResolvers<void>();
      const frame = async () => {
        expect(context.getCurrentTexture()).toBe(context.texture);
        context.getCurrentTexture();
        await work.promise;
        context.getCurrentTexture();
      };
      const pending = frame();
      for (let i = 0; i < 15; i++) {
        requestAnimationFrame(() => unrelated.getCurrentTexture());
        await vi.advanceTimersByTimeAsync(16);
      }
      expect(update).not.toHaveBeenCalled();
      vi.advanceTimersByTime(10);
      work.resolve();
      await pending;
      expect(update.mock.calls).toEqual([[250]]);
    } finally {
      stop();
    }
  });

  it('clears a paused reading and starts a fresh average on resume', () => {
    const { context, update, stop } = preview();
    try {
      context.getCurrentTexture();
      for (let i = 0; i < 5; i++) {
        vi.advanceTimersByTime(20);
        context.getCurrentTexture();
      }
      expect(update).toHaveBeenLastCalledWith(20);
      vi.advanceTimersByTime(5000);
      expect(update).toHaveBeenLastCalledWith(null);
      context.getCurrentTexture();
      expect(update).toHaveBeenLastCalledWith(null);
      vi.advanceTimersByTime(1500);
      context.getCurrentTexture();
      expect(update).toHaveBeenLastCalledWith(1500);
      vi.advanceTimersByTime(1500);
      expect(update).toHaveBeenLastCalledWith(1500);
    } finally {
      stop();
    }
  });

  it('isolates active previews, including late-mounted canvases, and releases hooks and timers', () => {
    const original = CanvasContext.prototype.getCurrentTexture;
    const transfer = BitmapContext.prototype.transferFromImageBitmap;
    const first = preview();
    const second = preview();
    const bitmap = new BitmapContext(second.root.appendChild(document.createElement('canvas')));
    const image = {} as ImageBitmap;
    try {
      first.context.getCurrentTexture();
      bitmap.transferFromImageBitmap(image);
      expect(bitmap.image).toBe(image);
      vi.advanceTimersByTime(100);
      first.context.getCurrentTexture();
      expect(second.update).not.toHaveBeenCalled();
      first.stop();
      vi.advanceTimersByTime(100);
      bitmap.transferFromImageBitmap(image);
      expect(second.update.mock.calls).toEqual([[200]]);
      vi.advanceTimersByTime(1200);
      first.context.getCurrentTexture();
      expect(first.update.mock.calls).toEqual([[100]]);
    } finally {
      first.stop();
      second.stop();
    }
    expect(CanvasContext.prototype.getCurrentTexture).toBe(original);
    expect(BitmapContext.prototype.transferFromImageBitmap).toBe(transfer);
  });

  it('does not carry samples over a visibility change or a new run in the same preview', () => {
    const { root, context, update, stop } = preview();
    context.getCurrentTexture();
    vi.advanceTimersByTime(150);
    context.getCurrentTexture();
    stop();
    const next = vi.fn();
    const dispose = observeExampleFrames(root, next);
    try {
      vi.advanceTimersByTime(100);
      context.getCurrentTexture();
      expect(next).not.toHaveBeenCalled();
      document.dispatchEvent(new Event('visibilitychange'));
      vi.advanceTimersByTime(5000);
      context.getCurrentTexture();
      vi.advanceTimersByTime(300);
      context.getCurrentTexture();
      expect(next.mock.calls).toEqual([[null], [300]]);
      expect(update.mock.calls).toEqual([[150]]);
    } finally {
      dispose();
    }
  });
});
