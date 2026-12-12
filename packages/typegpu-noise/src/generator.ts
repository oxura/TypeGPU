import { tgpu, d, type TgpuFnShell, type TgpuSlot, std } from 'typegpu';
import {
  hash,
  rotl,
  scrambleSeed,
  scrambleSeed2,
  scrambleSeed3,
  scrambleSeed4,
  u32To01F32,
} from './utils.ts';

export interface StatelessGenerator {
  /** Initialize the caller's state from two scrambled seed words. */
  seed: (state: d.ref<d.v2u>, bits: d.v2u) => void;
  /** Advance only the supplied state and return a value in [0, 1). */
  sample: (state: d.ref<d.v2u>) => number;
}

export interface StatefulGenerator {
  seed?: (seed: number) => void;
  seed2?: (seed: d.v2f) => void;
  seed3?: (seed: d.v3f) => void;
  seed4?: (seed: d.v4f) => void;
  sample: () => number;
  /** Required only when using @typegpu/noise/stateless. */
  stateless?: StatelessGenerator;
}

export const randomGeneratorShell: TgpuFnShell<[], d.F32> = tgpu.fn([], d.f32);

export const seedBits = tgpu.fn(
  [d.f32],
  d.vec2u,
)((value) => {
  const scrambled = scrambleSeed(value);
  return d.vec2u(hash(scrambled), hash(rotl(scrambled, 16)));
});

export const seedBits2 = tgpu.fn(
  [d.vec2f],
  d.vec2u,
)((value) => {
  const scrambled = scrambleSeed2(value);
  return d.vec2u(hash(scrambled.x ^ scrambled.y), hash(rotl(scrambled.x, 16) ^ scrambled.y));
});

export const seedBits3 = tgpu.fn(
  [d.vec3f],
  d.vec2u,
)((value) => {
  const scrambled = scrambleSeed3(value);
  return d.vec2u(
    hash(scrambled.x ^ rotl(scrambled.z, 16)),
    hash(rotl(scrambled.y, 16) ^ scrambled.z),
  );
});

export const seedBits4 = tgpu.fn(
  [d.vec4f],
  d.vec2u,
)((value) => {
  const scrambled = scrambleSeed4(value);
  return d.vec2u(
    hash(scrambled.x ^ rotl(scrambled.z, 16) ^ rotl(scrambled.w, 8)),
    hash(rotl(scrambled.y, 16) ^ scrambled.z ^ scrambled.w),
  );
});

// The same algorithm operates on a private variable or a caller's function-local state.
function withPrivateState(stateless: StatelessGenerator): Required<StatefulGenerator> {
  const gpuState = tgpu.privateVar(d.vec2u);
  const cpuState = d.ref(d.vec2u());

  const seed = tgpu.fn([d.vec2u])((bits) => {
    if (std.isBeingTranspiled()) {
      stateless.seed(d.ref(gpuState.$), bits);
    } else {
      stateless.seed(cpuState, bits);
    }
  });

  return {
    stateless,
    seed: tgpu.fn([d.f32])((value) => {
      seed(seedBits(value));
    }),
    seed2: tgpu.fn([d.vec2f])((value) => {
      seed(seedBits2(value));
    }),
    seed3: tgpu.fn([d.vec3f])((value) => {
      seed(seedBits3(value));
    }),
    seed4: tgpu.fn([d.vec4f])((value) => {
      seed(seedBits4(value));
    }),
    sample: randomGeneratorShell(() => {
      'use gpu';
      if (std.isBeingTranspiled()) {
        return stateless.sample(d.ref(gpuState.$));
      }
      return stateless.sample(cpuState);
    }).$name('sample'),
  };
}

/**
 * Incorporated from https://www.cg.tuwien.ac.at/research/publications/2023/PETER-2023-PSW/PETER-2023-PSW-.pdf
 * "Particle System in WebGPU" by Benedikt Peter
 */
export const BPETER = withPrivateState({
  seed: (state, bits) => {
    'use gpu';
    const seed = d.vec2f(u32To01F32(bits.x), u32To01F32(bits.y)) * 2 - 1;
    state.$ = std.bitcast(d.vec2f, d.vec2u)(seed);
  },
  sample: (state) => {
    'use gpu';
    const seed = std.bitcast(d.vec2u, d.vec2f)(state.$);
    const a = std.dot(seed, d.vec2f(23.14077926, 232.61690225));
    const b = std.dot(seed, d.vec2f(54.47856553, 345.84153136));
    const next = d.vec2f(std.fract(std.cos(a) * 136.8168), std.fract(std.cos(b) * 534.7645));
    state.$ = std.bitcast(d.vec2f, d.vec2u)(next);
    return next.y;
  },
});

/**
 * Incorporated from https://github.com/chaos-matters/chaos-master
 * by deluksic and Komediruzecki
 */
export const XOROSHIRO64STARSTAR = withPrivateState({
  seed: (state, bits) => {
    'use gpu';
    state.$.x = bits.x;
    state.$.y = bits.y;
  },
  sample: (state) => {
    'use gpu';
    const s0 = state.$.x;
    const s1 = state.$.y ^ s0;
    state.$.x = rotl(s0, 26) ^ s1 ^ (s1 << 9);
    state.$.y = rotl(s1, 13);

    if (std.isBeingTranspiled()) {
      return u32To01F32(rotl(state.$.x * 0x9e3779bb, 5) * 5);
    }
    // oxlint-disable-next-line typegpu/no-math
    return u32To01F32(Math.imul(rotl(Math.imul(state.$.x, 0x9e3779bb), 5), 5));
  },
});

const multiplier = 0x19660d;
const increment = 0x3c6ef35f;

/** Naive Linear Congruential Generator (LCG) with 32 bits of state. */
export const LCG32 = withPrivateState({
  seed: (state, bits) => {
    'use gpu';
    state.$.x = bits.x ^ bits.y;
    state.$.y = 0;
  },
  sample: (state) => {
    'use gpu';
    if (std.isBeingTranspiled()) {
      state.$.x = multiplier * state.$.x + increment;
    } else {
      // oxlint-disable-next-line typegpu/no-math
      state.$.x = Math.imul(multiplier, state.$.x) + increment;
    }
    return u32To01F32(state.$.x);
  },
});

// The default (Can change between releases to improve uniformity).
export const DefaultGenerator = XOROSHIRO64STARSTAR;

export const randomGeneratorSlot: TgpuSlot<StatefulGenerator> = tgpu.slot(DefaultGenerator);

// Slots are only bound during shader resolution. JS calls use the default generator.
export const getGenerator = tgpu.comptime(() =>
  std.getTargetShaderLanguage() ? randomGeneratorSlot.$ : DefaultGenerator,
);

export const getStatelessGenerator = tgpu.comptime(() => {
  const generator = getGenerator().stateless;
  if (!generator) {
    throw new Error('The selected random generator does not support explicit state.');
  }
  return generator;
});
