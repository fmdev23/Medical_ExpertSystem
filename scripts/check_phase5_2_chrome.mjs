// Chạy ba phiên cô lập để kiểm opt-in, SSE, Safety và khôi phục phiên của Phase 5.2.
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { installedChrome, openSession, submit, view } from './check_chrome.mjs';

const [base, destination, suite] = process.argv.slice(2);
assert.equal(new URL(base).hostname, '127.0.0.1');
const cases = (await readFile(suite, 'utf8')).trim().split(/\r?\n/).map(line => JSON.parse(line));
const status = await (await fetch(base + '/api/providers/status')).json();
assert.equal(status.chat.groq_experiment, true);
const { chromium } = createRequire(import.meta.url)(process.env.YAI_PLAYWRIGHT_PATH || 'playwright');
const headless = process.env.YAI_BROWSER_HEADLESS === '1';
const browser = await chromium.launch({ executablePath: installedChrome(), headless });
let blocked = 0;
const errors = [], records = [];
try {
  const cdp = await browser.newBrowserCDPSession();
  const { product } = await cdp.send('Browser.getVersion');
  assert.match(product, /^Chrome\//);
  for (const scenario of cases) {
    const context = await browser.newContext({ locale: 'vi-VN', reducedMotion: 'reduce', viewport: { width: 1440, height: 900 } });
    try {
      const row = scenario.turns[0];
      await context.route('**/*', route => {
        if (route.request().url().startsWith(base + '/')) return route.continue();
        blocked++;
        return route.abort();
      });
      const page = await context.newPage();
      page.on('pageerror', error => errors.push(error.message));
      page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
      assert.equal((await openSession(page, base)).turn, 0);
      const consent = page.locator('#cloudConsent');
      assert.equal(await consent.isChecked(), false);
      assert.ok(await consent.isVisible());
      if (row.cloud_opt_in) await consent.check();
      const ui = {};
      await page.route(base + '/api/chat', async route => {
        assert.equal(route.request().postDataJSON().cloud_consent ?? false, !!row.cloud_opt_in);
        if (row.check_loading) {
          await page.waitForFunction(() => document.getElementById('sendBtn').disabled &&
            document.getElementById('aiLoadingCard').classList.contains('visible'));
          ui.loading_checked = true;
        }
        await route.continue();
      }, { times: 1 });
      const begin = performance.now();
      const entry = await submit(page, base, row.text, 0);
      const ms = performance.now() - begin;
      assert.equal(await consent.isChecked(), false);
      const saved = await page.evaluate(() => requestJSON('/api/case'));
      assert.deepEqual(entry.meta.facts, saved.facts);
      assert.deepEqual(entry.meta.safety, saved.safety);
      assert.deepEqual(entry.meta.pending_question ?? null, saved.followup);
      assert.deepEqual(entry.results, saved.results);
      const screen = await view(page);
      assert.deepEqual(screen.messages, [row.text]);
      assert.deepEqual(screen.symptoms, saved.symptoms.map(name => 'Có: ' + name));
      assert.deepEqual(screen.results, saved.results.map(result => result.name_vi));
      if (saved.urgent) assert.equal(screen.status, 'Cần ưu tiên đánh giá y tế');
      if (row.browser_reload) {
        assert.deepEqual(await openSession(page, base, true), saved);
        await page.waitForFunction(() => document.querySelectorAll('#messages .user-bubble').length === 1);
        assert.deepEqual(await view(page), screen);
        ui.reloaded = true;
      }
      await page.screenshot({ path: join(dirname(destination), scenario.id + '.png') });
      records.push({ id: scenario.id, text: row.text, answer: { ...entry.meta, reply: entry.reply, results: entry.results },
        saved, ui, transport: entry.transport, ms });
    } finally {
      await context.close();
    }
  }
  assert.deepEqual(errors, []);
  await writeFile(destination, JSON.stringify({ product, headless, records, blocked_external_requests: blocked,
    console_errors: errors }, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' });
} finally {
  await browser.close();
}
