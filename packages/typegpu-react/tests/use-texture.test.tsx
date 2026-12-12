import { renderHook } from '@testing-library/react';
import type { PropsWithChildren } from 'react';
import { afterEach, beforeEach, describe, expect, expectTypeOf, vi } from 'vitest';
import { Root, useTexture } from '@typegpu/react';
import {
  tgpu,
  type RenderFlag,
  type SampledFlag,
  type StorageFlag,
  type TgpuRoot,
  type TgpuTexture,
} from 'typegpu';
import { it } from './utils/extended-test.tsx';

describe('useTexture', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('applies usages before onInit and preserves the texture and view types', ({
    RootWrapper,
    root,
  }) => {
    type Expected = TgpuTexture<{
      size: [16, 8, 4];
      format: 'rgba8unorm';
      dimension: '3d';
      mipLevelCount: 2;
      viewFormats: 'rgba8unorm-srgb'[];
    }> &
      SampledFlag &
      StorageFlag;

    const { result } = renderHook(
      () =>
        useTexture(
          {
            size: [16, 8, 4],
            format: 'rgba8unorm',
            dimension: '3d',
            mipLevelCount: 2,
            viewFormats: ['rgba8unorm-srgb'],
          },
          {
            usage: ['sampled', 'storage'],
            onInit: (texture) => {
              expectTypeOf(texture).toEqualTypeOf<Expected>();
              texture.clear();
            },
          },
        ),
      { wrapper: RootWrapper },
    );

    expectTypeOf(result.current).toEqualTypeOf<Expected>();
    expect(result.current.createView().schema.dimension).toBe('3d');
    expect(root.device.queue.writeTexture).toHaveBeenCalledTimes(2);
    expect(root.unwrap(result.current).usage).toBe(
      GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.STORAGE_BINDING,
    );
  });

  it('reuses equal descriptors and calls the latest initializer only on replacement', ({
    RootWrapper,
    root,
  }) => {
    const first = vi.fn();
    const second = vi.fn();
    const { result, rerender } = renderHook(
      ({ width, init }) =>
        useTexture(
          { size: [width, 8], format: 'rgba8unorm', viewFormats: ['rgba8unorm-srgb'] },
          { usage: ['sampled'], onInit: init },
        ),
      { wrapper: RootWrapper, initialProps: { width: 16, init: first } },
    );
    const original = result.current;
    const raw = root.unwrap(original);
    expect(first).toHaveBeenCalledWith(original);

    rerender({ width: 16, init: second });
    expect(result.current).toBe(original);
    expect(second).not.toHaveBeenCalled();
    expect(raw.destroy).not.toHaveBeenCalled();

    rerender({ width: 32, init: second });
    expect(result.current.props.size).toEqual([32, 8]);
    expect(raw.destroy).toHaveBeenCalledTimes(1);
    expect(first).toHaveBeenCalledTimes(1);
    expect(second).toHaveBeenCalledExactlyOnceWith(result.current);
  });

  it('treats omitted properties as their WebGPU defaults', ({ RootWrapper }) => {
    const { result, rerender } = renderHook(
      (defaults: boolean) =>
        useTexture({
          size: [8, 8],
          format: 'rgba8unorm',
          ...(defaults && { dimension: '2d', mipLevelCount: 1, sampleCount: 1, viewFormats: [] }),
        }),
      { wrapper: RootWrapper, initialProps: false },
    );
    const original = result.current;
    rerender(true);
    expect(result.current).toBe(original);
    expectTypeOf(result.current).toEqualTypeOf<
      TgpuTexture<{ size: [8, 8]; format: 'rgba8unorm' }>
    >();
  });

  it('rejects invalid dimensions, view formats and storage usages', ({ RootWrapper }) => {
    renderHook(
      () => {
        // @ts-expect-error - texture size must be a one-, two-, or three-element tuple
        useTexture({ size: [8, 8] as number[], format: 'rgba8unorm' });
        // @ts-expect-error - the view format must be compatible with the texture format
        useTexture({ size: [8, 8], format: 'rgba8unorm', viewFormats: ['r32float'] });
        // @ts-expect-error - a depth texture cannot be bound as storage
        useTexture({ size: [8, 8], format: 'depth24plus' }, { usage: ['storage'] });
      },
      { wrapper: RootWrapper },
    );
  });

  it('replaces a texture when optional properties or usages change', ({ RootWrapper, root }) => {
    const { result, rerender } = renderHook(
      ({ multisampled, sampled }) =>
        useTexture(
          { size: [8, 8], format: 'rgba8unorm', sampleCount: multisampled ? 4 : 1 },
          { usage: sampled ? ['render', 'sampled'] : ['render'] },
        ),
      { wrapper: RootWrapper, initialProps: { multisampled: false, sampled: false } },
    );
    const original = result.current;
    rerender({ multisampled: true, sampled: false });
    expect(original.destroyed).toBe(true);
    const multisampled = result.current;
    expect(root.unwrap(multisampled).sampleCount).toBe(4);
    expectTypeOf(multisampled.usableAsRender).toEqualTypeOf<true>();
    expectTypeOf(multisampled.usableAsSampled).toEqualTypeOf<boolean>();
    expect(multisampled.usableAsSampled).toBe(false);

    rerender({ multisampled: true, sampled: true });
    expect(multisampled.destroyed).toBe(true);
    expect(result.current.usableAsSampled).toBe(true);
  });

  it('creates a fresh texture on a replacement root', ({ root, device }) => {
    const nextRoot = tgpu.initFromDevice({ device });
    using createTexture = vi.spyOn(nextRoot, 'createTexture');
    let currentRoot: TgpuRoot = root;
    const wrapper = ({ children }: PropsWithChildren) => <Root root={currentRoot}>{children}</Root>;
    const { result, rerender } = renderHook(
      () => useTexture({ size: [32], format: 'r32float', dimension: '1d' }).$usage('sampled'),
      { wrapper },
    );
    const original = result.current;
    currentRoot = nextRoot;
    rerender();

    expect(original.destroyed).toBe(true);
    expect(createTexture).toHaveBeenCalledTimes(1);
    expect(result.current.createView().schema.dimension).toBe('1d');
  });

  it('defers teardown of the latest texture and cancels StrictMode cleanup', ({
    root,
    RootWrapper,
  }) => {
    const { result, rerender, unmount } = renderHook(
      (width: number) =>
        useTexture({ size: [width, 8], format: 'rgba8unorm', sampleCount: 4 }).$usage('render'),
      { wrapper: RootWrapper, reactStrictMode: true, initialProps: 8 },
    );
    expectTypeOf(result.current).toEqualTypeOf<
      TgpuTexture<{ size: [number, 8]; format: 'rgba8unorm'; sampleCount: 4 }> & RenderFlag
    >();
    vi.runAllTimers();
    expect(result.current.destroyed).toBe(false);

    rerender(16);
    const raw = root.unwrap(result.current);
    unmount();
    expect(raw.destroy).not.toHaveBeenCalled();
    vi.runAllTimers();
    expect(raw.destroy).toHaveBeenCalledTimes(1);
  });
});
