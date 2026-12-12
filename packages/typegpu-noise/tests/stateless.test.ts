import {
  BPETER,
  LCG32,
  perlin2d,
  perlin3d,
  randf as shared,
  randomGeneratorSlot,
  XOROSHIRO64STARSTAR,
} from '@typegpu/noise';
import { randf } from '@typegpu/noise/stateless';
import { d, std, tgpu } from 'typegpu';
import { describe, expect, expectTypeOf, it } from 'vitest';

it('preserves the seeded sequences of the integer generators', () => {
  XOROSHIRO64STARSTAR.seed(42);
  LCG32.seed(42);
  expect(XOROSHIRO64STARSTAR.sample()).toBe(0.38971245288848877);
  expect(LCG32.sample()).toBe(0.1992955207824707);
  expect(XOROSHIRO64STARSTAR.sample()).toBe(0.9486405849456787);
});

describe('randf with explicit state', () => {
  it('advances two streams independently of one another and of the private generator', () => {
    const a = d.ref(randf.createState());
    const b = d.ref(randf.createState());
    randf.seed(a, 42);
    randf.seed(b, 7);
    const first = randf.sample(a);
    const other = randf.sample(b);
    const second = randf.sample(a);
    expect(first).not.toBe(second);
    expect(first).not.toBe(other);

    shared.seed(42);
    expect(shared.sample()).toBe(first);
    randf.seed(a, 7);
    expect(randf.sample(a)).toBe(other);
    expect(shared.sample()).toBe(second);
    shared.seed(7);
    expect(shared.sample()).toBe(other);
    expect(randf.sample(b)).toBe(shared.sample());
  });

  it('preserves the sequence across Perlin calls that reseed the private generator', () => {
    const state = d.ref(randf.createState());
    const uv = d.vec2f(0.125, 0.75);
    randf.seed2(state, uv);
    const first = randf.sample(state);
    const direction = randf.randOnUnitSphere(state);
    randf.seed2(state, uv);
    expect(Number.isFinite(perlin2d.sample(uv))).toBe(true);
    expect(randf.sample(state)).toBe(first);
    expect(Number.isFinite(perlin3d.sample(d.vec3f(uv, 0.5)))).toBe(true);
    expect(randf.randOnUnitSphere(state)).toEqual(direction);
    expect(std.length(direction)).toBeCloseTo(1);
  });

  it('matches the private sequence for vector seeds and nested distributions', () => {
    const state = d.ref(randf.createState());
    const seed = d.vec3f(1, -2, 3);
    const normal = d.vec3f(0, 1, 0);
    shared.seed3(seed);
    randf.seed3(state, seed);
    expect(randf.sampleExclusive(state)).toBe(shared.sampleExclusive());
    expect(randf.normal(state, 1, 2)).toBe(shared.normal(1, 2));
    expect(randf.exponential(state, 3)).toBe(shared.exponential(3));
    expect(randf.cauchy(state, 1, 2)).toBe(shared.cauchy(1, 2));
    expect(randf.bernoulli(state, 0.25)).toBe(shared.bernoulli(0.25));
    expect(randf.inHemisphere(state, normal)).toEqual(shared.inHemisphere(normal));
    expect(randf.onHemisphere(state, normal)).toEqual(shared.onHemisphere(normal));
    expect(randf.sample(state)).toBe(shared.sample());

    const seed4 = d.vec4f(seed, -4);
    randf.seed4(state, seed4);
    shared.seed4(seed4);
    expect(randf.inUnitCube(state)).toEqual(shared.inUnitCube());
    expect(randf.onUnitCube(state)).toEqual(shared.onUnitCube());
    expect(randf.inUnitCircle(state)).toEqual(shared.inUnitCircle());
    expect(randf.onUnitCircle(state)).toEqual(shared.onUnitCircle());
    expect(randf.sample(state)).toBe(shared.sample());
  });

  it('requires a reference and the correct seed dimension', () => {
    const state = randf.createState();
    const ref = d.ref(state);
    expectTypeOf(randf.sample).toBeCallableWith(ref);
    expectTypeOf(state).not.toExtend<Parameters<typeof randf.sample>[0]>();
    expectTypeOf(d.vec2f()).not.toExtend<Parameters<typeof randf.seed3>[1]>();
    expectTypeOf(randf.randOnUnitSphere).returns.toEqualTypeOf<d.v3f>();
  });
});

describe('explicit state in WGSL', () => {
  it.each([XOROSHIRO64STARSTAR, LCG32, BPETER])('uses only function-local state', (generator) => {
    const main = tgpu.fn(
      [d.vec4f],
      d.vec3f,
    )((seed) => {
      const a = d.ref(randf.createState());
      const b = d.ref(randf.createState());
      randf.seed(a, seed.x);
      randf.seed2(b, seed.xy);
      const value = randf.normal(a, 0, 1);
      const direction = randf.randOnUnitSphere(b);
      randf.seed3(a, seed.xyz);
      randf.seed4(b, seed);
      const point = randf.inHemisphere(a, direction);
      return d.vec3f(value, point.x, randf.sample(b));
    });
    const code = tgpu.resolve([main.with(randomGeneratorSlot, generator)]);
    expect(code).toContain('ptr<function, vec2u>');
    expect(code).toContain('&a');
    expect(code).toContain('&b');
    expect(code).not.toContain('var<private>');
  });

  it('uses the same generator override for explicit state, private state and Perlin', () => {
    const main = tgpu.fn(
      [d.vec2f],
      d.vec3f,
    )((uv) => {
      const state = d.ref(randf.createState());
      randf.seed2(state, uv);
      shared.seed(42);
      const a = shared.sample();
      const noise = perlin2d.sample(uv);
      return d.vec3f(a, noise, randf.sample(state));
    });
    const code = tgpu.resolve([main.with(randomGeneratorSlot, LCG32)]);
    expect(code).toContain('var<private>');
    expect(code).toContain('ptr<function, vec2u>');
    expect(code.match(/1664525/g)).toHaveLength(2);
  });

  it('does not silently use private state for a stateful-only custom generator', () => {
    const custom = { sample: tgpu.fn([], d.f32)(() => 0.25) };
    expect(tgpu.resolve([shared.sample.with(randomGeneratorSlot, custom)])).toContain('0.25');
    expect(() => tgpu.resolve([randf.sample.with(randomGeneratorSlot, custom)])).toThrow(
      'does not support explicit state',
    );
  });
});
