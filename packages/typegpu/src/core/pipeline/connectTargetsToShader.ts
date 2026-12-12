import { isBuiltin } from '../../data/attributes.ts';
import { $internal } from '../../shared/symbols.ts';
import { type BaseData, isVec4, isVoid, isWgslStruct } from '../../data/wgslTypes.ts';
import type { AnyFragmentTargets, TgpuColorTargetState } from './renderPipeline.ts';
import { invariant } from '../../errors.ts';
import { getCustomLocation } from '../../data/dataTypes.ts';

export interface ConnectedTarget {
  // Needed for the attachment.
  key: string | undefined;
  // Needed for the descriptor.
  target: GPUColorTargetState;
}

function validateBlendSources({ color, alpha }: GPUBlendState, dualSource: BaseData | undefined) {
  if (
    !dualSource &&
    (color.srcFactor?.includes('src1') ||
      color.dstFactor?.includes('src1') ||
      alpha.srcFactor?.includes('src1') ||
      alpha.dstFactor?.includes('src1'))
  ) {
    throw new Error('Blend factors using src1 require a d.dualSourceBlend fragment output.');
  }

  // Only color factors can require an alpha channel on an otherwise shorter output.
  if (dualSource && !isVec4(dualSource)) {
    const sourceAlpha = /src1?-alpha/;
    if (sourceAlpha.test(color.srcFactor ?? '') || sourceAlpha.test(color.dstFactor ?? '')) {
      throw new Error('Color blending with source alpha requires vec4 outputs.');
    }
  }
}

export function connectTargetsToShader(
  fragmentOut: BaseData,
  targets: AnyFragmentTargets,
): (ConnectedTarget | null)[] {
  if (isVoid(fragmentOut) || isBuiltin(fragmentOut)) {
    return [];
  }

  const struct = isWgslStruct(fragmentOut) ? fragmentOut : undefined;
  const dualSource = struct?.[$internal].dualSourceBlend;
  const result: (ConnectedTarget | null)[] = [];
  function putInResult(index: number, key: string | undefined, target: GPUColorTargetState) {
    if (target.blend) {
      validateBlendSources(target.blend, dualSource);
    }
    while (index > result.length) {
      result.push(null);
    }
    result[index] = { key, target };
  }

  // Both blend sources feed one attachment, just like a single color return.
  if (struct && !dualSource) {
    const varyings = Object.entries(struct.propTypes).filter(([, value]) => !isBuiltin(value));

    for (const [key, outputValue] of varyings) {
      const matchingTarget = (targets as Record<string, TgpuColorTargetState> | undefined)?.[key];
      const location = getCustomLocation(outputValue);
      invariant(location !== undefined, `'withLocations' failed or was not called.`);

      putInResult(location, key, {
        ...matchingTarget,
        format: matchingTarget?.format ?? navigator.gpu.getPreferredCanvasFormat(),
      });
    }
  } else {
    if (dualSource && targets) {
      for (const key of Object.keys(targets)) {
        if (key !== 'format' && key !== 'blend' && key !== 'writeMask') {
          throw new Error('Dual-source blending requires a single color target, not a record.');
        }
      }
    }
    // WebGPU accepts src1 factors even in browsers whose DOM typings omit them.
    const singleTarget = targets as TgpuColorTargetState;
    putInResult(getCustomLocation(fragmentOut) ?? 0, undefined, {
      ...singleTarget,
      format: singleTarget?.format ?? navigator.gpu.getPreferredCanvasFormat(),
    });
  }

  return result;
}
