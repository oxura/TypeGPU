<div align="center">

# @typegpu/noise

</div>

A set of noise/pseudo-random functions for use in WebGPU/TypeGPU apps.

```ts
import { randf } from '@typegpu/noise';

const time = root.createUniform(f32);

const mainFrag = tgpu
  .fragmentFn({
    in: { pos: builtin.position },
    out: vec4f,
  })((input) => {
    randf.seed2(add(input.pos.xy, vec2f(time.$)));

    const val = randf.sample(); // => number
    const normal = randf.onUnitSphere(); // => v3f
    const dir = randf.inUnitCircle(); // => v2f
  });
```

## Independent random sequences

`@typegpu/noise/stateless` takes the state to update as its first argument.
Create a separate `d.ref` for each sequence. Other calls to `randf` or Perlin
noise won't disturb it, even in the same shader invocation.

```ts
import { d } from 'typegpu';
import { perlin2d } from '@typegpu/noise';
import { randf } from '@typegpu/noise/stateless';

function sample(uv: d.v2f) {
  'use gpu';
  const state = d.ref(randf.createState());
  randf.seed2(state, uv);
  const value = randf.sample(state);
  const noise = perlin2d.sample(uv);
  const direction = randf.randOnUnitSphere(state);
  return d.vec4f(direction, value + noise);
}
```

The explicit API supports the same seeds, distributions and geometric samplers
as `@typegpu/noise`. Both APIs use `randomGeneratorSlot` during shader resolution.
Direct JavaScript calls use the default generator. Custom generators can supply
`stateless.seed` and `stateless.sample` to support explicit state.

## TypeGPU is created by Software Mansion

[![swm](https://logo.swmansion.com/logo?color=white&variant=desktop&width=150&tag=typegpu-github 'Software Mansion')](https://swmansion.com)

Since 2012 [Software Mansion](https://swmansion.com) is a software agency with
experience in building web and mobile apps. We are Core React Native
Contributors and experts in dealing with all kinds of React Native issues. We
can help you build your next dream product –
[Hire us](https://swmansion.com/contact/projects?utm_source=typegpu&utm_medium=readme).
