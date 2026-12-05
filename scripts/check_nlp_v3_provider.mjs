// Kiểm thử trình duyệt thật với Flask và endpoint ngôn ngữ thật hoặc fault injection có kiểm soát.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { installedChrome, openSession, submit, view } from './check_chrome.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const [destination, ...liveArgs] = process.argv.slice(2);
assert.ok(destination, 'node scripts/check_nlp_v3_provider.mjs OUTPUT [--port PORT --model ID]');
const file = resolve(destination);
const { chromium } = createRequire(import.meta.url)(process.env.YAI_PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({ executablePath: installedChrome(), headless: false });
const rows = [];

async function run(mode) {
  const args = ['-B', '-u', '-m', 'scripts.nlp_v3_provider_fixture', mode, ...(mode === 'live' ? liveArgs : [])];
  const server = spawn(join(root, '.venv', 'Scripts', 'python.exe'), args, {
    cwd: root, windowsHide: true, env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
    stdio: ['pipe', 'pipe', 'inherit'],
  });
  const exited = once(server, 'exit');
  const lines = createInterface({ input: server.stdout });
  const context = await browser.newContext({ locale: 'vi-VN', reducedMotion: 'reduce' });
  try {
    const [ready] = await Promise.race([once(lines, 'line'), exited.then(([code]) => {
      throw new Error('Flask đã dừng trước khi sẵn sàng ' + code);
    })]);
    const configuration = JSON.parse(ready);
    const { base } = configuration;
    assert.equal(configuration.testing, false);
    assert.equal(configuration.disease_model, 'bernoulli_nb');
    await context.route('**/*', route => route.request().url().startsWith(base + '/')
      ? route.continue() : route.abort());
    const page = await context.newPage();
    page.setDefaultTimeout(9000);
    assert.equal((await openSession(page, base)).turn, 0);
    const probes = ['Tui thấy họng với mũi cứ kỳ kỳ.', 'Tui thấy bụng và mắt làm sao sao ấy.',
      'Tui thấy mũi, họng cứ kì kì.'];
    const attempts = [];
    for (const [index, probe] of (mode === 'live' || mode === 'offline' ? probes : probes.slice(0, 1)).entries()) {
      const t = performance.now();
      const answer = await submit(page, base, probe, index);
      const milliseconds = performance.now() - t;
      const analysis = answer.meta.processing.understanding;
      assert.deepEqual(answer.meta.facts, {});
      assert.equal(answer.meta.urgent, false);
      if (mode === 'malformed') assert.equal(analysis.reason, 'invalid_or_rejected_output');
      if (mode === 'unavailable') assert.match(analysis.reason, /connection_error|timeout|api_error/);
      attempts.push({ probe, milliseconds, analysis, candidates: answer.meta.language_candidates });
    }
    const safety = await submit(page, base, 'Tui đang đau ngực với khó thở.', 0);
    assert.equal(safety.meta.urgent, true);
    assert.deepEqual(safety.results, []);
    assert.deepEqual(safety.meta.processing.understanding.attempts ?? [], []);
    assert.match((await view(page)).status, /Cần ưu tiên đánh giá y tế/);
    const safetyFlags = safety.meta.safety.flags;
    await page.screenshot({ path: join(dirname(file), basenameFor(mode)) });
    return { configuration, attempts, safetyFlags };
  } finally {
    await context.close();
    lines.close();
    server.stdin.end();
    await exited;
  }
}

function basenameFor(mode) {
  return 'provider-' + mode + '.png';
}

try {
  await mkdir(dirname(file), { recursive: true });
  const cdp = await browser.newBrowserCDPSession();
  const { product } = await cdp.send('Browser.getVersion');
  assert.match(product, /^Chrome\//);
  for (const mode of liveArgs.length ? ['live'] : ['offline', 'unavailable', 'malformed']) {
    rows.push(await run(mode));
    console.log(mode + ' hoàn tất kiểm tra trên ' + product);
  }
  await writeFile(file, JSON.stringify({ product, headless: false, fault_injection: !liveArgs.length, rows }, null, 2),
    { encoding: 'utf8', flag: 'wx' });
} finally {
  await browser.close();
}
