import { type BuildConfig, defineBuildConfig } from 'unbuild';
import typegpu from 'unplugin-typegpu/rollup';

const Config: BuildConfig[] = defineBuildConfig({
  entries: ['src/index', 'src/stateless'],
  declaration: true,
  rollup: { emitCJS: true },
  hooks: {
    'rollup:options': (_options, config) => {
      config.plugins.push(typegpu({ include: [/\.ts$/] }));
    },
  },
});

export default Config;
