import type { AnyData, NonHandle } from './dataTypes.ts';
import type { BaseData } from './wgslTypes.ts';
import { getLayoutInfo } from './schemaMemoryLayout.ts';

export function getLongestContiguousPrefix(schema: BaseData): number {
  return getLayoutInfo(schema, 'longestContiguousPrefix');
}

/**
 * Returns the size (in bytes) of the longest contiguous memory prefix of data represented by the `schema`.
 */
export function PUBLIC_getLongestContiguousPrefix<T extends AnyData, TKind extends string>(
  schema: T & NonHandle<TKind>,
): number {
  return getLongestContiguousPrefix(schema);
}
