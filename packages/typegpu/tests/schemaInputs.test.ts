import { describe, expect, expectTypeOf } from 'vitest';
import { it } from 'typegpu-testing-utility';
import {
  d,
  patchArrayBuffer,
  readFromArrayBuffer,
  std,
  tgpu,
  type TgpuUniform,
  type ValidateUniformSchema,
  writeToArrayBuffer,
} from 'typegpu';

const texture = d.texture2d();
const storage = d.textureStorage2d('rgba8unorm');
const external = d.textureExternal();
const sampler = d.sampler();
const comparison = d.comparisonSampler();

describe('handle schemas', () => {
  it('accepts handles as bindings, accessors and function arguments', () => {
    const layout = tgpu.bindGroupLayout({
      image: { texture },
      filter: { sampler: 'filtering' },
      output: { storageTexture: storage },
      video: { externalTexture: external },
      shadow: { sampler: 'comparison' },
    });
    const source = tgpu.accessor(texture);
    expectTypeOf<typeof source.$>().toEqualTypeOf<d.Infer<typeof texture>>();
    expectTypeOf<typeof layout.$.shadow>().toEqualTypeOf<d.Infer<typeof comparison>>();

    const sample = tgpu.fn(
      [texture, sampler],
      d.vec4f,
    )((tex, smp) => {
      'use gpu';
      return std.textureSample(tex, smp, d.vec2f(0.5));
    });
    const main = tgpu.fn(
      [],
      d.vec4f,
    )(() => {
      'use gpu';
      return sample(layout.$.image, layout.$.filter);
    });
    expect(tgpu.resolve([main])).toContain('textureSample(');

    if (false) {
      // @ts-expect-error Handles cannot be stored in module constants.
      tgpu.const(texture, layout.$.image);
      // @ts-expect-error A sampler value cannot initialize a private variable either.
      tgpu.privateVar(sampler, layout.$.filter);
      // @ts-expect-error Storage textures are bindings, not workgroup data.
      tgpu.workgroupVar(storage);
    }
  });

  it('rejects handles in buffers even when given a broad schema parameter', ({ root }) => {
    function uniform<T extends d.AnyWgslData>(schema: ValidateUniformSchema<T>): TgpuUniform<T> {
      return root.createUniform(schema);
    }
    const params = uniform(d.struct({ scale: d.vec2f }));
    expectTypeOf<typeof params.$>().toEqualTypeOf<{ scale: d.v2f }>();

    if (false) {
      // @ts-expect-error A handle is not a uniform.
      root.createUniform(texture);
      // @ts-expect-error Explicit type arguments must not re-admit handles.
      root.createUniform<d.AnyWgslData>(sampler, root.unwrap(params.buffer));
      // @ts-expect-error Storage textures need a storageTexture binding.
      root.createMutable<d.AnyWgslData>(storage);
      // @ts-expect-error An external texture cannot be a storage buffer.
      root.createReadonly<d.AnyWgslData>(external);
      // @ts-expect-error Comparison samplers cannot back buffers of any usage.
      root.createBuffer<d.AnyData>(comparison);
      // @ts-expect-error Other valid bindings do not make a texture a uniform.
      tgpu.bindGroupLayout({ image: { texture }, bad: { uniform: texture } });
      // @ts-expect-error The schema returned by a storage constructor must also be data.
      tgpu.bindGroupLayout({ bad: { storage: () => sampler } });
    }
  });

  it('checks each field and both array constructor forms without losing generic inference', () => {
    function resources<T extends d.AnyWgslData>(schema: T) {
      return {
        local: tgpu.privateVar(schema),
        shared: tgpu.workgroupVar(d.arrayOf(schema, 2)),
        record: d.struct({ value: schema, index: d.u32 }),
        bindings: tgpu.bindGroupLayout({
          item: { uniform: schema },
          items: { storage: d.arrayOf(schema) },
        }),
      };
    }
    function array<T extends d.StorableData>(schema: T) {
      return d.arrayOf<T>(schema, 2);
    }
    expectTypeOf(array(d.f32)).toEqualTypeOf<d.WgslArray<d.F32>>();
    expectTypeOf<d.WgslSampler>().not.toExtend<Parameters<typeof tgpu.privateVar>[0]>();
    expectTypeOf<d.WgslTexture>().not.toExtend<Parameters<typeof d.struct>[0][string]>();
    const { local, shared, record, bindings } = resources(d.vec3f);
    expectTypeOf<typeof local.$>().toEqualTypeOf<d.v3f>();
    expectTypeOf<typeof shared.$>().toEqualTypeOf<d.v3f[]>();
    expectTypeOf<typeof bindings.$.item>().toEqualTypeOf<d.v3f>();
    expectTypeOf<d.Infer<typeof record>>().toEqualTypeOf<{ value: d.v3f; index: number }>();
    expect(d.sizeOf(record)).toBe(16);

    if (false) {
      // @ts-expect-error A valid sibling must not mask an invalid struct member.
      d.struct({ count: d.u32, image: texture });
      // @ts-expect-error Loose layouts do not give samplers a representation in memory.
      d.unstruct({ color: d.unorm8x4, filter: comparison });
      // @ts-expect-error Handles cannot be array elements.
      d.arrayOf(storage, 4);
      // @ts-expect-error The partially applied form has the same restriction.
      d.arrayOf(sampler);
      // @ts-expect-error Loose arrays still require data elements.
      d.disarrayOf(external, 4);
      // @ts-expect-error The partially applied loose form also rejects handles.
      d.disarrayOf(comparison);
    }
  });

  it('only measures and transfers values with a memory representation', () => {
    function palette<T extends d.AnyData>(color: T) {
      return d.unstruct({ color, variants: d.disarrayOf(color, 2) });
    }
    const layout = palette(d.unorm8x4);
    expectTypeOf(layout.propTypes.variants.elementType).toEqualTypeOf<typeof d.unorm8x4>();
    const bytes = new ArrayBuffer(d.sizeOf(layout));
    expect(bytes.byteLength).toBe(12);
    if (false) {
      // @ts-expect-error Decorating a handle cannot make it a struct member.
      d.align(16, sampler);
      // @ts-expect-error Handles cannot be padded.
      d.size(16, texture);
      // @ts-expect-error Handles cannot be vertex attributes.
      d.location(1, storage);
      // @ts-expect-error A handle has no byte size.
      d.sizeOf(external);
      // @ts-expect-error A handle has no byte alignment.
      d.alignmentOf(comparison);
      // @ts-expect-error A handle has no memory layout.
      d.memoryLayoutOf(texture);
      // @ts-expect-error A handle has no contiguous representation.
      d.isContiguous(sampler);
      // @ts-expect-error A handle has no contiguous prefix.
      d.getLongestContiguousPrefix(storage);
      // @ts-expect-error Raw bytes cannot represent a handle.
      writeToArrayBuffer(bytes, texture, bytes);
      // @ts-expect-error Even an empty patch needs a data schema.
      patchArrayBuffer(bytes, sampler, undefined);
      // @ts-expect-error A handle cannot be reconstructed from raw bytes.
      readFromArrayBuffer(bytes, comparison);
    }
  });
});
