import { $ } from 'bun';
import { consola } from 'consola';
import { cp, rm } from 'node:fs/promises';
import { dirname, join, relative, sep } from 'node:path';

const magenta = '\u001b[35m';
const reset = '\u001b[0m';

console.log(`
${magenta}  /|
${magenta}  \\|____
${magenta}  , \`\\  \\    ${reset}┏━━━━━━━━━━━━━━━━━━━━━┓
${magenta} / \`\\ \\  \\  ${reset} ┃ Building TypeGPU... ┃
${magenta} \\   \`\\| /   ${reset}┗━━━━━━━━━━━━━━━━━━━━━┛
${magenta}  \\_____/
`);

process.chdir(import.meta.dir);

consola.start('Cleaning dist...');
await rm('dist', { recursive: true, force: true, maxRetries: 3 });

consola.start('Building with tsc...');
await $`tsc --p tsconfig.build.json`;

consola.start('Inlining package version and preparing common source maps...');
const { version } = await Bun.file('package.json').json();
// Targets imports of the form: import { version } from 'typegpu/package.json';
const versionImport = /import\s*\{\s*version\s*\}\s*from\s*['"]typegpu\/package\.json['"];?\n?/g;
// Targets any JSON imports, used to verify if all JSON imports have been replaced.
const jsonImport = /from\s*['"]\S*\.json['"]/g;

const commonDir = join('dist', 'common') + sep;
for await (const path of new Bun.Glob('dist/**/*.{js,d.ts}').scan('.')) {
  const content = await Bun.file(path).text();
  let replaced = content;
  if (path.endsWith('.js')) {
    replaced = content.replace(versionImport, `const version = ${JSON.stringify(version)};\n`);
    if (jsonImport.test(replaced)) {
      throw new Error(`Not all JSON imports have been resolved: ${path}`);
    }
    if (replaced !== content) {
      consola.log(` - ${path}`);
    }
  }

  const mapPath = `${path}.map`;
  if (path.startsWith(commonDir)) {
    // dist is the published package root. Keep sources separate from the JS and
    // declarations so module resolution never picks a .ts implementation instead.
    const map = await Bun.file(mapPath).json();
    const source = join(dirname(path), map.sources[0]);
    const target = join('dist', source);
    if (path.endsWith('.js')) {
      await Bun.write(target, Bun.file(source));
    }
    map.sources = [relative(dirname(path), target).replaceAll(sep, '/')];
    await Bun.write(mapPath, JSON.stringify(map));
  } else {
    // tsc enables maps project-wide, but only common ships its sources.
    await rm(mapPath);
    replaced = replaced.replace(/\/\/# sourceMappingURL=.*$/, '');
  }

  if (replaced !== content) {
    await Bun.write(path, replaced);
  }
}

consola.start('Copying bin.mjs...');
await Bun.write('dist/bin.mjs', Bun.file('bin.mjs'));

consola.start('Copying agent skills...');
await cp('skills', 'dist/skills', { recursive: true });

const skillPath = 'dist/skills/typegpu/SKILL.md';
const skill = await Bun.file(skillPath).text();
const stampedSkill = skill
  .replace('\n  library: typegpu\n', `\n  library: typegpu\n  library_version: '${version}'\n`)
  .replace(
    /^This skill targets TypeGPU `[^`]+`\./m,
    `This copy of the skill ships with TypeGPU \`${version}\` and matches its API.`,
  );
if (!stampedSkill.includes('library_version') || !stampedSkill.includes('ships with TypeGPU')) {
  throw new Error(`Could not stamp the version into ${skillPath}`);
}
await Bun.write(skillPath, stampedSkill);

const agentsMd = `# typegpu ${version}

This is the installed copy of TypeGPU. Prefer it over anything you remember about TypeGPU.

- Start with ./skills/typegpu/SKILL.md. It routes to ./skills/typegpu/references/.
- The exact API is in ./index.d.ts and the .d.ts files next to it. Most public functions
  have TSDoc with @example blocks.
- Docs: https://docs.swmansion.com/TypeGPU/
`;
await Bun.write('dist/AGENTS.md', agentsMd);
await Bun.write('dist/CLAUDE.md', agentsMd);

consola.start('Swapping index declaration file...');
// Overriding the generated declaration file with a custom one, that
// better complies with older TypeScript versions
await rm('dist/index.d.ts');
await Bun.write('dist/index.d.ts', Bun.file('src/index.d.ts'));

consola.success('Success!');
