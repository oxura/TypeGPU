import { useRef } from 'react';
import type { TextureProps, TgpuRoot, TgpuTexture } from 'typegpu';
import type {
  AllowedTextureUsages,
  CreateTextureOptions,
  CreateTextureResult,
  TextureUsageFlags,
} from 'typegpu/~internal';

import { useChangeDetection, useDeferredCleanup } from './helper-hooks.ts';
import { useRoot } from './root-context.tsx';

type TextureSize = Parameters<TgpuRoot['createTexture']>[0]['size'];

// Distribute over alternative usage tuples: a conditional `['render']` or
// `['render', 'sampled']` only guarantees render access.
type TextureWithUsage<
  TProps extends TextureProps,
  TUsage extends readonly AllowedTextureUsages<TProps>[],
> = TgpuTexture<TProps> &
  (TUsage extends readonly [string, ...string[]] ? TextureUsageFlags<TUsage[number]> : unknown);

export interface UseTextureOptions<
  TProps extends TextureProps,
  TUsage extends readonly AllowedTextureUsages<TProps>[] = [],
> {
  usage?: TUsage;
  onInit?: (texture: TextureWithUsage<TProps, NoInfer<TUsage>>) => void;
}

const empty = [] as const;

function arraysEqual<T>(a: readonly T[], b: readonly T[]) {
  return a === b || (a.length === b.length && a.every((value, i) => value === b[i]));
}

function texturePropsEqual(a: TextureProps, b: TextureProps) {
  return (
    a === b ||
    (a.format === b.format &&
      (a.dimension ?? '2d') === (b.dimension ?? '2d') &&
      (a.mipLevelCount ?? 1) === (b.mipLevelCount ?? 1) &&
      (a.sampleCount ?? 1) === (b.sampleCount ?? 1) &&
      arraysEqual(a.size, b.size) &&
      arraysEqual(a.viewFormats ?? empty, b.viewFormats ?? empty))
  );
}

/**
 * Creates a texture on the current root. Changing its properties or usages replaces
 * the texture. `onInit` runs after the usages are applied, only on creation.
 */
export function useTexture<
  const TSize extends TextureSize,
  TFormat extends GPUTextureFormat,
  TMipLevelCount extends number,
  TSampleCount extends number,
  TViewFormats extends GPUTextureFormat[],
  TDimension extends GPUTextureDimension,
  const TUsage extends readonly AllowedTextureUsages<{ size: TSize; format: TFormat }>[] = [],
>(
  props: CreateTextureOptions<
    TSize,
    TFormat,
    TMipLevelCount,
    TSampleCount,
    TViewFormats,
    TDimension
  >,
  options?: UseTextureOptions<
    CreateTextureResult<TSize, TFormat, TMipLevelCount, TSampleCount, TViewFormats, TDimension>,
    TUsage
  >,
): TextureWithUsage<
  CreateTextureResult<TSize, TFormat, TMipLevelCount, TSampleCount, TViewFormats, TDimension>,
  TUsage
> {
  type Texture = TextureWithUsage<
    CreateTextureResult<TSize, TFormat, TMipLevelCount, TSampleCount, TViewFormats, TDimension>,
    TUsage
  >;
  const root = useRoot();
  const rootChanged = useChangeDetection(root);
  const usage = options?.usage ?? empty;

  const state = useRef<{ texture: Texture; usage: readonly string[] } | null>(null);

  if (
    !state.current ||
    rootChanged ||
    !texturePropsEqual(state.current.texture.props, props) ||
    !arraysEqual(state.current.usage, usage)
  ) {
    state.current?.texture.destroy();
    const texture = root.createTexture(props) as Texture;
    if (usage.length > 0) {
      texture.$usage(...usage);
    }
    options?.onInit?.(texture);
    state.current = { texture, usage };
  }

  const { texture } = state.current;
  useDeferredCleanup(() => texture.destroy());
  return texture;
}
