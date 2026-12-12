import { tgpu, d, std } from 'typegpu';
import { cos, dot, log, normalize, select, sign, sin, sqrt, tan } from 'typegpu/std';
import {
  DefaultGenerator,
  getGenerator,
  getStatelessGenerator,
  randomGeneratorSlot,
} from './generator.ts';

const TWO_PI = Math.PI * 2;
const EPS = 1e-7; // don't ever get any lower than this

const warnMissingSeed = tgpu.comptime((name: string) => {
  console.warn(`Called \`randf.${name}\`, but it wasn't provided`);
});

export const randSeed = tgpu.fn([d.f32])((seed) => {
  if (!std.isBeingTranspiled()) {
    DefaultGenerator.seed(seed);
  } else if (randomGeneratorSlot.$.seed !== undefined) {
    randomGeneratorSlot.$.seed(seed);
  } else {
    warnMissingSeed('seed');
  }
});

export const randSeed2 = tgpu.fn([d.vec2f])((seed) => {
  if (!std.isBeingTranspiled()) {
    DefaultGenerator.seed2(seed);
  } else if (randomGeneratorSlot.$.seed2 !== undefined) {
    randomGeneratorSlot.$.seed2(seed);
  } else {
    warnMissingSeed('seed2');
  }
});

export const randSeed3 = tgpu.fn([d.vec3f])((seed) => {
  if (!std.isBeingTranspiled()) {
    DefaultGenerator.seed3(seed);
  } else if (randomGeneratorSlot.$.seed3 !== undefined) {
    randomGeneratorSlot.$.seed3(seed);
  } else {
    warnMissingSeed('seed3');
  }
});

export const randSeed4 = tgpu.fn([d.vec4f])((seed) => {
  if (!std.isBeingTranspiled()) {
    DefaultGenerator.seed4(seed);
  } else if (randomGeneratorSlot.$.seed4 !== undefined) {
    randomGeneratorSlot.$.seed4(seed);
  } else {
    warnMissingSeed('seed4');
  }
});

// An omitted state is specialized away in WGSL. Both APIs use the same distributions,
// but only the stateful variants ever access the generator's private variable.
type State = d.ref<d.v2u> | undefined;

export function sample(state: State): number {
  'use gpu';
  if (state === undefined) {
    return getGenerator().sample();
  }
  return getStatelessGenerator().sample(state);
}

export function inUnitCube(state: State): d.v3f {
  'use gpu';
  return d.vec3f(sample(state), sample(state), sample(state));
}

export function onUnitCube(state: State): d.v3f {
  'use gpu';
  const face = d.u32(sample(state) * 6);
  const axis = face % 3;
  const result = d.vec3f();
  result[axis] = d.f32(select(0, 1, face > 2));
  result[(axis + 1) % 3] = sample(state);
  result[(axis + 2) % 3] = sample(state);

  return result;
}

export function inUnitCircle(state: State): d.v2f {
  'use gpu';
  const radius = sqrt(sample(state));
  const angle = sample(state) * TWO_PI;
  return d.vec2f(cos(angle) * radius, sin(angle) * radius);
}

export function onUnitCircle(state: State): d.v2f {
  'use gpu';
  const angle = sample(state) * TWO_PI;
  return d.vec2f(cos(angle), sin(angle));
}

export function inUnitSphere(state: State): d.v3f {
  'use gpu';
  const u = sample(state);
  const v = d.vec3f(
    normal(state, d.f32(0), d.f32(1)),
    normal(state, d.f32(0), d.f32(1)),
    normal(state, d.f32(0), d.f32(1)),
  );

  return normalize(v) * u ** 0.33;
}

export function onUnitSphere(state: State): d.v3f {
  'use gpu';
  const z = 2 * sample(state) - 1;
  const oneMinusZSq = sqrt(1 - z * z);
  const theta = TWO_PI * sample(state);
  const x = cos(theta) * oneMinusZSq;
  const y = sin(theta) * oneMinusZSq;

  return d.vec3f(x, y, z);
}

export function inHemisphere(state: State, normal: d.v3f): d.v3f {
  'use gpu';
  const value = inUnitSphere(state);
  return sign(dot(normal, value)) * value;
}

export function onHemisphere(state: State, normal: d.v3f): d.v3f {
  'use gpu';
  const value = onUnitSphere(state);
  return sign(dot(normal, value)) * value;
}

export function sampleExclusive(state: State): number {
  'use gpu';
  // Keep both endpoints exclusive even if a generator's domain includes 1.
  return sample(state) * (1 - 2 * EPS) + EPS;
}

export function normal(state: State, mu: number, sigma: number): number {
  'use gpu';
  const theta = TWO_PI * sampleExclusive(state);
  const R = sqrt(-2 * log(sampleExclusive(state)));
  return R * sin(theta) * sigma + mu;
}

export function exponential(state: State, rate: number): number {
  'use gpu';
  const u = sampleExclusive(state);
  // In theory we should take log(1 - u), but u ~ (1 - u) speaking of distributions
  return (-1 / rate) * log(u);
}

export function cauchy(state: State, x0: number, gamma: number): number {
  'use gpu';
  const u = sampleExclusive(state);
  return x0 + gamma * tan(Math.PI * (u - 0.5));
}

export function bernoulli(state: State, p: number): number {
  'use gpu';
  return select(d.f32(0), d.f32(1), sample(state) < p);
}

export const randFloat01 = tgpu.fn([], d.f32)(() => sample(undefined));
export const randUniformExclusive = tgpu.fn([], d.f32)(() => sampleExclusive(undefined));
export const randNormal = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((mu, sigma) => normal(undefined, mu, sigma));
export const randExponential = tgpu.fn([d.f32], d.f32)((rate) => exponential(undefined, rate));
export const randCauchy = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((x0, gamma) => cauchy(undefined, x0, gamma));
export const randBernoulli = tgpu.fn([d.f32], d.f32)((p) => bernoulli(undefined, p));
export const randInUnitCircle = tgpu.fn([], d.vec2f)(() => inUnitCircle(undefined));
export const randOnUnitCircle = tgpu.fn([], d.vec2f)(() => onUnitCircle(undefined));
export const randInUnitCube = tgpu.fn([], d.vec3f)(() => inUnitCube(undefined));
export const randOnUnitCube = tgpu.fn([], d.vec3f)(() => onUnitCube(undefined));
export const randInUnitSphere = tgpu.fn([], d.vec3f)(() => inUnitSphere(undefined));
export const randOnUnitSphere = tgpu.fn([], d.vec3f)(() => onUnitSphere(undefined));
export const randInUnitHemisphere = tgpu.fn([d.vec3f], d.vec3f)((n) => inHemisphere(undefined, n));
export const randOnUnitHemisphere = tgpu.fn([d.vec3f], d.vec3f)((n) => onHemisphere(undefined, n));
