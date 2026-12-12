import { d, tgpu } from 'typegpu';
import { getStatelessGenerator, seedBits, seedBits2, seedBits3, seedBits4 } from './generator.ts';
import * as random from './random.ts';

export { randomGeneratorSlot, type StatelessGenerator } from './generator.ts';

const statePtr = d.ptrFn(d.vec2u);
const onUnitSphere = tgpu.fn([statePtr], d.vec3f)(random.onUnitSphere);

/**
 * Like `@typegpu/noise`'s `randf`, but each operation takes a reference to the
 * sequence it should advance. Other sequences and Perlin noise cannot reset it.
 *
 * @example
 * const state = d.ref(randf.createState());
 * randf.seed(state, 42);
 * const direction = randf.randOnUnitSphere(state);
 */
export const randf = {
  /** Create a fresh state. Wrap it in `d.ref` and seed it before sampling. */
  createState: tgpu.fn([], d.vec2u)(() => d.vec2u(1, 0)),
  seed: tgpu.fn([statePtr, d.f32])((state, seed) => {
    getStatelessGenerator().seed(state, seedBits(seed));
  }),
  seed2: tgpu.fn([statePtr, d.vec2f])((state, seed) => {
    getStatelessGenerator().seed(state, seedBits2(seed));
  }),
  seed3: tgpu.fn([statePtr, d.vec3f])((state, seed) => {
    getStatelessGenerator().seed(state, seedBits3(seed));
  }),
  seed4: tgpu.fn([statePtr, d.vec4f])((state, seed) => {
    getStatelessGenerator().seed(state, seedBits4(seed));
  }),
  sample: tgpu.fn([statePtr], d.f32)(random.sample),
  sampleExclusive: tgpu.fn([statePtr], d.f32)(random.sampleExclusive),
  normal: tgpu.fn([statePtr, d.f32, d.f32], d.f32)(random.normal),
  exponential: tgpu.fn([statePtr, d.f32], d.f32)(random.exponential),
  cauchy: tgpu.fn([statePtr, d.f32, d.f32], d.f32)(random.cauchy),
  bernoulli: tgpu.fn([statePtr, d.f32], d.f32)(random.bernoulli),
  inUnitCircle: tgpu.fn([statePtr], d.vec2f)(random.inUnitCircle),
  onUnitCircle: tgpu.fn([statePtr], d.vec2f)(random.onUnitCircle),
  inUnitCube: tgpu.fn([statePtr], d.vec3f)(random.inUnitCube),
  onUnitCube: tgpu.fn([statePtr], d.vec3f)(random.onUnitCube),
  inHemisphere: tgpu.fn([statePtr, d.vec3f], d.vec3f)(random.inHemisphere),
  onHemisphere: tgpu.fn([statePtr, d.vec3f], d.vec3f)(random.onHemisphere),
  inUnitSphere: tgpu.fn([statePtr], d.vec3f)(random.inUnitSphere),
  onUnitSphere,
  randOnUnitSphere: onUnitSphere,
};
