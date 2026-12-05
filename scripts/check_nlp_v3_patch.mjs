// Chấm tập khóa của bản vá qua UI Chrome trên demo offline đang chạy.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { installedChrome, openSession, submit, view } from './check_chrome.mjs';

const [base, freezePath, dest, source = 'data/nlp_v3_patch_locked.json'] = process.argv.slice(2);
assert.ok(base && freezePath && dest, 'node scripts/check_nlp_v3_patch.mjs BASE FREEZE OUTPUT [SUITE]');
const address = new URL(base);
assert.equal(address.hostname, '127.0.0.1');
assert.equal(address.origin, base);
const file = resolve(dest);
const frozenBytes = await readFile(freezePath);
const freeze = JSON.parse(frozenBytes.toString());
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
for (const name of [source, 'app.py', 'nlp.py']) {
  assert.equal(sha256(await readFile(name)), freeze.files[name], name);
}
const suite = JSON.parse(await readFile(source, 'utf8'));
const status = await (await fetch(base + '/api/status')).json();
assert.equal(status.nlp_version, suite.version);
assert.equal(status.disease_model.model, 'bernoulli_nb');
const configuration = (await (await fetch(base + '/api/providers/status')).json()).chat;
assert.equal(configuration.provider, 'disabled');
assert.equal(configuration.cloud_chat, false);
const { chromium } = createRequire(import.meta.url)(process.env.YAI_PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({ executablePath: installedChrome(), headless: false });
const records = [];
const facts = state => Object.fromEntries(Object.entries(state.facts ?? {}).map(([code, fact]) => [code, fact.state]));
const scenarios = [...suite.cases.map(row => ({ id: row.id, turns: [row] })), ...suite.scenarios];
try {
  await mkdir(dirname(file), { recursive: true });
  const cdp = await browser.newBrowserCDPSession();
  const { product } = await cdp.send('Browser.getVersion');
  assert.match(product, /^Chrome\//);
  for (const scenario of scenarios) {
    const context = await browser.newContext({ locale: 'vi-VN', reducedMotion: 'reduce' });
    await context.route('**/*', route => route.request().url().startsWith(base + '/')
      ? route.continue() : route.abort());
    try {
      const page = await context.newPage();
      page.setDefaultTimeout(9000);
      assert.equal((await openSession(page, base)).turn, 0);
      for (const [index, row] of scenario.turns.entries()) {
        const answer = await submit(page, base, row.text, index);
        const saved = await (await page.request.get(base + '/api/case')).json();
        const actual = facts(answer.meta);
        assert.deepEqual(facts(saved), actual, 'Trạng thái SQLite');
        assert.deepEqual((await view(page)).messages, scenario.turns.slice(0, index + 1).map(t => t.text));
        const matches = Object.keys(actual).length === Object.keys(row.facts).length
          && Object.entries(row.facts).every(([code, value]) => actual[code] === value);
        const urgent = Boolean(answer.meta.urgent);
        if (urgent) assert.deepEqual(answer.results, []);
        records.push({ id: scenario.id, turn: index + 1, facts: actual, urgent, flags: answer.meta.safety?.flags,
          passed: matches && urgent === row.urgent });
        if (scenario === scenarios[0] || scenario.id === 'patch-held05' || scenario.id === 'held32-05') {
          await page.screenshot({ path: join(dirname(file), scenario.id + '.png') });
        }
      }
    } finally {
      await context.close();
    }
  }
  const passed = records.filter(row => row.passed).length;
  await writeFile(file, JSON.stringify({ product, headless: false, model: status.disease_model.model,
    freeze_sha256: sha256(frozenBytes), dataset_sha256: freeze.files[source], passed, records }, null, 2) + '\n',
  { encoding: 'utf8', flag: 'wx' });
  console.log(product + ' | ' + passed + '/' + records.length + ' lượt của bản vá');
  if (passed !== records.length) process.exitCode = 1;
} finally {
  await browser.close();
}
