// Gửi luồng hội thoại kỹ thuật qua Chrome đã cài trên máy và xác minh SQLite qua /api/case.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { checkSessionControls, installedChrome, openSession, submit, view } from './check_chrome.mjs';

const [base, destination, suite] = process.argv.slice(2);
assert.ok(base && destination, 'node scripts/check_phase2_chrome.mjs BASE OUTPUT [SUITE]');
const address = new URL(base);
assert.equal(address.hostname, '127.0.0.1');
assert.equal(address.origin, base);
const out = resolve(destination);
const dir = dirname(out);
const bytes = await readFile(suite ? resolve(suite) : new URL('../data/phase2_dialogues.jsonl', import.meta.url));
const scenarios = bytes.toString('utf8').trim().split(/\r?\n/).map(line => JSON.parse(line));
const status = await (await fetch(base + '/api/status')).json();
assert.equal(status.diagnostic_reasoning_version, 'phase2');
assert.equal(status.disease_model?.model, 'bernoulli_nb');
const configuration = (await (await fetch(base + '/api/providers/status')).json()).chat;
assert.equal(configuration.provider, 'disabled');
assert.equal(configuration.cloud_chat, false);
const { chromium } = createRequire(import.meta.url)(process.env.YAI_PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({ executablePath: installedChrome(), headless: false });
const records = [];
let blocked = 0;
let sessionControls;
const evidence = new Set(['P202', 'P212', 'P225', 'P233']);
await mkdir(dir, { recursive: true });
const cdp = await browser.newBrowserCDPSession();
const { product } = await cdp.send('Browser.getVersion');
assert.match(product, /^Chrome\//);
try {
  for (const scenario of scenarios) {
    const context = await browser.newContext({ locale: 'vi-VN', reducedMotion: 'reduce',
      viewport: { width: 1440, height: 900 } });
    await context.route('**/*', route => {
      if (route.request().url().startsWith(base + '/')) return route.continue();
      blocked++;
      return route.abort();
    });
    try {
      const page = await context.newPage();
      page.setDefaultTimeout(10000);
      assert.equal((await openSession(page, base)).turn, 0);
      for (const [index, row] of scenario.turns.entries()) {
        const start = performance.now();
        const entry = await submit(page, base, row.text, index);
        const ms = performance.now() - start;
        const saved = await page.evaluate(() => requestJSON('/api/case'));
        const { facts, profile, followup, urgent } = saved;
        assert.deepEqual(entry.meta.facts, facts, 'Trạng thái SSE/JSON và SQLite');
        assert.deepEqual(entry.results, saved.results, 'Nhận định SSE/JSON và SQLite');
        assert.deepEqual(entry.meta.pending_question ?? null, followup, 'Pending SSE/JSON và SQLite');
        const screen = await view(page);
        assert.deepEqual(screen.messages, scenario.turns.slice(0, index + 1).map(turn => turn.text));
        assert.deepEqual(screen.results, saved.results.map(result => result.name_vi));
        const tags = (id) => page.locator('#' + id + '-tags .sym-tag').allTextContents();
        assert.deepEqual(screen.symptoms, saved.symptoms.map(name => 'Có: ' + name));
        assert.deepEqual(screen.denied, saved.denied.map(name => 'Không: ' + name));
        assert.deepEqual(await tags('resolved'), saved.resolved.map(name => 'Đã hết: ' + name));
        assert.deepEqual(await tags('unknown'), saved.unknown.map(name => 'Chưa rõ: ' + name));
        records.push({ id: scenario.id, turn: index + 1, text: row.text,
          answer: { ...entry.meta, reply: entry.reply, results: entry.results }, saved: { facts, profile, followup, urgent }, ms });
        if (evidence.has(scenario.id) && index === scenario.turns.length - 1) {
          await page.screenshot({ path: join(dir, scenario.id + '.png') });
        }
      }
      if (scenario.id === 'P233') {
        const secondPage = await context.newPage();
        assert.equal((await openSession(secondPage, base)).turn, 0);
        const second = await submit(secondPage, base, 'Tui ho ra máu.', 0);
        assert.equal(second.meta.urgent, true);
        assert.equal((await page.evaluate(() => requestJSON('/api/case'))).urgent, false);
        sessionControls = await checkSessionControls(page, base, await view(page), dir);
        const secondState = await secondPage.evaluate(() => requestJSON('/api/case'));
        assert.equal(secondState.turn, 1);
        assert.equal(secondState.urgent, true);
        sessionControls.tabs_isolated = true;
        await secondPage.close();
      }
    } finally {
      await context.close();
    }
  }
  const browserProcesses = (await cdp.send('SystemInfo.getProcessInfo')).processInfo;
  await writeFile(out, JSON.stringify({ product, headless: false, blocked_external_requests: blocked,
    dataset_sha256: createHash('sha256').update(bytes).digest('hex'), records, session_controls: sessionControls,
    browser_processes: browserProcesses }, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' });
  console.log(product + ' | ' + scenarios.length + ' phiên | ' + records.length + ' lượt đã gửi qua UI');
} finally {
  await browser.close();
}
