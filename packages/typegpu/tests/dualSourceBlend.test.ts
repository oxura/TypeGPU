import { describe, expect, expectTypeOf, vi } from 'vitest';
import { common, d, tgpu } from 'typegpu';
import { it } from 'typegpu-testing-utility';

describe('d.dualSourceBlend', () => {
  it('returns two ordered sources at one location, even when returned out of order', () => {
    const out = d.dualSourceBlend(d.vec4f);
    expectTypeOf(out).toEqualTypeOf<d.TgpuDualSourceBlend<d.Vec4f>>();
    const fragment = tgpu.fragmentFn({ out })(() => {
      return { src1: d.vec4f(0.5), src0: d.vec4f(1) };
    });
    expectTypeOf(fragment.outputType.propTypes.src0).toEqualTypeOf<
      d.Decorated<d.Vec4f, [d.Location<0>, d.BlendSrc<0>]>
    >();

    expect(tgpu.resolve([fragment], { enableExtensions: ['dual_source_blending'] }))
      .toMatchInlineSnapshot(`
        "enable dual_source_blending;

        struct fragment_Output {
          @location(0) @blend_src(0) src0: vec4f,
          @location(0) @blend_src(1) src1: vec4f,
        }

        @fragment fn fragment() -> fragment_Output {
          return fragment_Output(vec4f(1), vec4f(0.5));
        }"
      `);
  });

  it('supports custom names, scalar sources and additional fragment builtins', () => {
    const out = d.dualSourceBlend(d.f32, 'color', 'weight');
    expectTypeOf(out.weight).toEqualTypeOf<d.Decorated<d.F32, [d.Location<0>, d.BlendSrc<1>]>>();
    const fragment = tgpu.fragmentFn({
      out: { depth: d.builtin.fragDepth, weight: out.weight, color: out.color },
    })(() => ({ color: 1, weight: 0.5, depth: 0.25 }));

    const code = tgpu.resolve([fragment], { enableExtensions: ['dual_source_blending'] });
    expect(code).toContain('@builtin(frag_depth) depth: f32,');
    expect(code).toContain('@location(0) @blend_src(0) color: f32,');
    expect(code).toContain('@location(0) @blend_src(1) weight: f32,');
  });

  it('accepts concrete integer scalars and vectors in WGSL', () => {
    for (const schema of [d.u32, d.vec3i]) {
      const fragment = tgpu.fragmentFn({ out: d.dualSourceBlend(schema) })`{ return Out(); }`;
      const code = tgpu.resolve([fragment], { enableExtensions: ['dual_source_blending'] });
      expect(code).toContain(`@location(0) @blend_src(0) src0: ${schema.type},`);
      expect(code).toContain(`@location(0) @blend_src(1) src1: ${schema.type},`);
    }
  });

  it('requires the appropriate extensions for WGSL implementations', () => {
    const fragment = tgpu.fragmentFn({ out: d.dualSourceBlend(d.vec2h) })`{
      return Out(vec2h(1), vec2h(0));
    }`;
    expect(() => tgpu.resolve([fragment])).toThrow(/dual_source_blending/);
    expect(() => tgpu.resolve([fragment], { enableExtensions: ['dual_source_blending'] })).toThrow(
      /f16/,
    );
    const code = tgpu.resolve([fragment], { enableExtensions: ['dual_source_blending', 'f16'] });
    expect(code).toContain('@location(0) @blend_src(1) src1: vec2h,');
    expect(code).toContain('return fragment_Output(vec2h(1), vec2h(0));');
  });

  it('rejects duplicate names and non-numeric or decorated schemas', () => {
    // @ts-expect-error: both members must have distinct names
    expect(() => d.dualSourceBlend(d.vec4f, 'color', 'color')).toThrow(/distinct/);
    for (const invalid of [d.bool, d.vec3b, d.mat2x2f, d.abstractInt, d.location(1, d.vec4f)]) {
      // @ts-expect-error: only undecorated, concrete numeric scalars or vectors
      expect(() => d.dualSourceBlend(invalid)).toThrow(/numeric scalar or vector/);
    }
  });

  it('validates the complete output after composing fields', () => {
    const { src0, src1 } = d.dualSourceBlend(d.vec4f);
    expect(() => tgpu.fragmentFn({ out: { src0 } })).toThrow(/exactly two/);
    expect(() => tgpu.fragmentFn({ out: { src0, src1: src0 } })).toThrow(/exactly two/);
    expect(() => tgpu.fragmentFn({ out: { src0, src1, extra: src1 } })).toThrow(/exactly two/);
    expect(() => tgpu.fragmentFn({ out: { src0, src1: d.dualSourceBlend(d.vec4u).src1 } })).toThrow(
      /same data type/,
    );
    expect(() =>
      // @ts-expect-error: both sources must stay at location 0
      tgpu.fragmentFn({ out: { src0, src1: d.location(1, src1) } }),
    ).toThrow(/@location\(0\)/);
  });

  it('only accepts sources as fragment output members', () => {
    const out = d.dualSourceBlend(d.vec4f);
    // @ts-expect-error: individual sources cannot be standalone fragment outputs
    expect(() => tgpu.fragmentFn({ out: out.src0 })).toThrow(/output struct/);
    expect(() => tgpu.resolve([d.struct(out)])).toThrow(/only valid on fragment output/);
    expect(() => tgpu.resolve([d.unstruct(out)])).toThrow(/only valid on fragment output/);
    // @ts-expect-error: vertex outputs cannot have @blend_src
    const vertex = tgpu.vertexFn({ out: { pos: d.builtin.position, ...out } })`{ return Out(); }`;
    expect(() => tgpu.resolve([vertex])).toThrow(/only valid on fragment output/);
    // @ts-expect-error: fragment inputs cannot have @blend_src
    const fragment = tgpu.fragmentFn({ in: out, out: d.vec4f })`{ return vec4f(); }`;
    expect(() => tgpu.resolve([fragment])).toThrow(/only valid on fragment output/);
  });

  it('requires both correctly typed values with the selected names', () => {
    const shell = tgpu.fragmentFn({ out: d.dualSourceBlend(d.vec2f, 'color', 'weight') });
    // @ts-expect-error: missing the second source
    shell(() => ({ color: d.vec2f() }));
    // @ts-expect-error: wrong type for the second source
    shell(() => ({ color: d.vec2f(), weight: d.vec4f() }));
  });

  it('requires device support before shader creation', ({ root, device }) => {
    const pipeline = root.createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: tgpu.fragmentFn({ out: d.dualSourceBlend(d.vec4f) })`{ return Out(); }`,
    });
    expect(() => pipeline.initSync()).toThrow(/dual-source-blending/);
    expect(device.createShaderModule).not.toHaveBeenCalled();
  });

  it('requires the matching source and channels for blend factors', ({ root, device }) => {
    device.mock.features.add('dual-source-blending');
    const vertex = common.fullScreenTriangle;
    const ordinary = root.createRenderPipeline({
      vertex,
      fragment: tgpu.fragmentFn({ out: d.vec4f })`{ return vec4f(1); }`,
      targets: { blend: { color: {}, alpha: { dstFactor: 'one-minus-src1' as GPUBlendFactor } } },
    });
    expect(() => ordinary.initSync()).toThrow(/src1/);

    const noAlpha = root.createRenderPipeline({
      vertex,
      fragment: tgpu.fragmentFn({ out: d.dualSourceBlend(d.vec2f) })`{ return Out(); }`,
      targets: {
        format: 'rg8unorm',
        blend: { color: { srcFactor: 'src1-alpha' }, alpha: {} },
      },
    });
    expect(() => noAlpha.initSync()).toThrow(/vec4/);
  });

  it('uses one target and one attachment for both sources', ({ root, device, commandEncoder }) => {
    device.mock.features.add('dual-source-blending');
    const fragment = tgpu.fragmentFn({ out: d.dualSourceBlend(d.vec4f, 'color', 'weight') })(
      () => ({ color: d.vec4f(1), weight: d.vec4f(0.25) }),
    );
    const target = {
      format: 'rgba8unorm',
      blend: {
        color: { srcFactor: 'src1', dstFactor: 'one-minus-src1' },
        alpha: { srcFactor: 'src1-alpha', dstFactor: 'one-minus-src1-alpha' },
      },
    } as const;
    const vertex = common.fullScreenTriangle;
    const pipeline = root.createRenderPipeline({ vertex, fragment, targets: target });
    const view = {} as GPUTextureView;
    pipeline.withColorAttachment({ view }).draw(3);

    expect(vi.mocked(device.createShaderModule).mock.calls[0]?.[0].code).toContain(
      'enable dual_source_blending;',
    );
    expect(vi.mocked(device.createRenderPipeline).mock.calls[0]?.[0].fragment?.targets).toEqual([
      target,
    ]);
    expect(vi.mocked(commandEncoder.beginRenderPass).mock.calls[0]?.[0].colorAttachments).toEqual([
      expect.objectContaining({ view }),
    ]);

    // @ts-expect-error: the two sources are not separate color attachments
    pipeline.withColorAttachment({ color: { view }, weight: { view } });
    const invalid = root.createRenderPipeline({
      vertex,
      fragment,
      // @ts-expect-error: the two sources are not separate color targets
      targets: { color: { format: 'rgba8unorm' }, weight: { format: 'rgba8unorm' } },
    });
    expect(() => invalid.initSync()).toThrow(/single color target/);
  });
});
