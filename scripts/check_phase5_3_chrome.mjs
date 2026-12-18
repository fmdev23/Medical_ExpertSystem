import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { checkSessionControls, installedChrome, openSession, submit, view } from './check_chrome.mjs';

const [base, path, suite] = process.argv.slice(2);
assert.equal(new URL(base).hostname, '127.0.0.1');
const { cloud, cases, pace_ms = 0 } = JSON.parse(await readFile(suite, 'utf8'));
const { chromium } = createRequire(import.meta.url)(process.env.YAI_PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({ executablePath: installedChrome(), headless: process.env.YAI_BROWSER_HEADLESS === '1' });
const records = [], errors = [], captures = [];
let lastRequest = -Infinity;

async function screenshot(page, name) {
  await page.screenshot({ path: join(dirname(path), name + '.png') });
  captures.push(name + '.png');
}
try {
  const cdp = await browser.newBrowserCDPSession();
  const { product } = await cdp.send('Browser.getVersion');
  assert.match(product, /^Chrome\//);
  let controls;
  for (const scenario of cases) {
    const context = await browser.newContext({ locale: 'vi-VN', reducedMotion: 'reduce' });
    try {
      await context.route('**/*', route => route.request().url().startsWith(base + '/') ? route.continue() : route.abort());
      const page = await context.newPage();
      page.on('pageerror', error => errors.push(error.message));
      page.on('response', response => {
        if (response.status() >= 400) errors.push([new URL(response.url()).pathname, response.status()]);
      });
      let received, loading;
      page.on('requestfinished', request => {
        if (request.url() === base + '/api/chat') received = performance.now();
      });
      page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
      assert.equal((await openSession(page, base)).turn, 0);
      if (scenario.initialScreenshot) await screenshot(page, scenario.initialScreenshot);
      assert.equal(await page.locator('#cloudConsent').count(), 0);
      assert.equal(await page.locator('.demo-provider').isVisible(), cloud);
      await page.route(base + '/api/chat', route => {
        assert.equal(Object.hasOwn(route.request().postDataJSON(), 'cloud_consent'), false);
        return route.continue();
      });
      for (const [index, row] of scenario.turns.entries()) {
        const wait = pace_ms - (performance.now() - lastRequest);
        if (wait > 0) await new Promise(resolve => setTimeout(resolve, wait));
        await page.evaluate(() => {
          window.sawLoading = false;
          const node = document.querySelector('#aiLoadingCard');
          const watch = new MutationObserver(() => {
            if (node.classList.contains('visible')) {
              window.sawLoading = document.querySelector('#sendBtn').disabled;
              watch.disconnect();
            }
          });
          watch.observe(node, {attributes:true, attributeFilter:['class']});
        });
        const before = performance.now();
        lastRequest = before;
        received = undefined;
        const entry = await submit(page, base, row.text, index);
        const ms = performance.now() - before;
        const displayMs = received === undefined ? null : Math.max(0, before + ms - received);
        const saved = await page.evaluate(() => requestJSON('/api/case'));
        loading = await page.evaluate(() => window.sawLoading);
        const network = await page.evaluate(() => {
          const req = performance.getEntriesByName(location.origin + '/api/chat').at(-1);
          return req ? {httpMs: req.duration, deliveryMs: req.responseEnd - req.responseStart} : {};
        });
        const screen = await view(page);
        const semantic = entry.meta.processing.semantic;
        const trace = entry.meta.processing.trace;
        records.push({ scenario: scenario.id, text: row.text, reply: entry.reply, transport: entry.transport,
          turn: saved.turn, facts: saved.facts, pending: saved.followup, safety: saved.safety, semantic, trace, screen, ms,
          profile: saved.profile, dialogue: saved.dialogue, displayMs, urgent: saved.urgent,
          loading, ...network, primary: entry.meta.primary_intent, candidates: saved.results,
          wording: entry.meta.processing.wording_plan, affect_context: saved.affect_context,
          reconciliation: entry.meta.processing.semantic_reconciliation,
          turn_semantics: entry.meta.processing.turn_semantics,
          fact_transitions: saved.fact_transitions });
        assert.deepEqual(entry.meta.facts, saved.facts);
        assert.equal(loading, true);
        assert.deepEqual(entry.results, saved.results);
        assert.deepEqual(await page.locator('#unknown-tags .sym-tag').allTextContents(),
          saved.unknown.map(name => 'Chưa rõ: ' + name));
        assert.equal(saved.turn, index + 1);
        assert.equal(screen.messages.length, index + 1);
        assert.deepEqual(entry.meta.symptom_details, saved.symptom_details);
        assert.deepEqual(screen.symptoms, saved.symptoms.map(name => 'Có: ' + name));
        assert.deepEqual(screen.denied, saved.denied.map(name => 'Không: ' + name));
        assert.deepEqual(await page.locator('#resolved-tags .sym-tag').allTextContents(),
          saved.resolved.map(name => 'Đã hết: ' + name));
        assert.deepEqual(screen.details.map(item => item.code), saved.symptom_details.map(item => item.code));
        assert.deepEqual(screen.results, saved.results.map(item => item.name_vi));
        if (row.results !== undefined) assert.equal(screen.results.length, row.results);
        if (row.profile) {
          for (const [field, expected] of Object.entries(row.profile)) {
            assert.equal(saved.profile[field] ?? null, expected);
          }
        }
        if (row.action) assert.equal(saved.dialogue.action, row.action);
        if (row.reload) assert.deepEqual(await openSession(page, base, true), saved);
        assert.deepEqual(screen.hidden, []);
        if (row.exactFacts) {
          assert.deepEqual(Object.fromEntries(Object.entries(saved.facts).map(([code, fact]) => [code, fact.state])), row.facts);
        }
        for (const [key, state] of Object.entries(row.facts)) assert.equal(saved.facts[key]?.state, state, row.text);
        for (const [code, slots] of Object.entries(row.details ?? {})) {
          for (const [field, value] of Object.entries(slots)) {
            assert.equal(saved.facts[code]?.[field], value);
            assert.ok(screen.details.find(item => item.code === code)?.details.some(text => text.includes(value)));
          }
        }
        if (row.trend) assert.equal(saved.facts.dizziness.trend, 'improving');
        if (row.urgent) assert.equal(saved.urgent, true);
        if (row.answeredField) {
          assert.equal(trace.steps.CONTEXT_RESOLUTION.answer, true);
          assert.equal(trace.steps.CONTEXT_RESOLUTION.field, row.answeredField);
        }
        if (row.pendingField) assert.equal(saved.followup?.field, row.pendingField);
        if (row.affect) {
          const observed = entry.meta.processing.turn_semantics.affect.map(item => item.kind).sort();
          assert.deepEqual(observed, [...row.affect].sort());
        }
        if (row.replyIncludes) {
          for (const phrase of row.replyIncludes) assert.ok(entry.reply.toLowerCase().includes(phrase));
        }
        if (row.assistedOnset) {
          const decision = trace.steps.CONTEXT_RESOLUTION;
          if (decision.source === 'semantic') {
            assert.equal(decision.semantic_use, 'validated_pending_answer');
            assert.equal(saved.facts.headache?.duration, row.assistedOnset);
          } else {
            assert.equal(saved.facts.headache?.duration, undefined);
            assert.equal(saved.followup?.field, 'duration');
          }
        }
        if (cloud && row.urgent) assert.equal(semantic?.status, 'safety_first');
        if (row.screenshot) await screenshot(page, row.screenshot);
      }
      await screenshot(page, scenario.id);
      if (scenario.summaryScreenshot) {
        const before = await page.evaluate(() => requestJSON('/api/case'));
        const waiting = page.waitForEvent('download');
        await page.locator('#summaryBtn').click();
        const download = await waiting;
        assert.equal(download.suggestedFilename(), 'Tom_tat_phien_Y_AI.txt');
        const summary = join(dirname(path), 'tom-tat-phien.txt');
        await download.saveAs(summary);
        const downloaded = await readFile(summary, 'utf8');
        assert.equal(downloaded, before.summary_text);
        for (const marker of scenario.summaryIncludes ?? []) assert.ok(downloaded.includes(marker));
        await screenshot(page, scenario.summaryScreenshot);
      }
      if (scenario.reset) {
        controls = await checkSessionControls(page, base, await view(page), dirname(path));
      } else if (!scenario.turns.at(-1).urgent) {
        const before = await page.evaluate(() => requestJSON('/api/case'));
        assert.deepEqual(await openSession(page, base, true), before);
      }
    } finally {
      await context.close();
    }
  }
  assert.deepEqual(errors, []);
  await writeFile(path, JSON.stringify({ product, records, controls, errors, captures }, null, 2), { flag: 'wx' });
} catch (error) {
  await writeFile(join(dirname(path), 'browser-failure.json'),
    JSON.stringify({ records, errors, captures, failure: error.message }, null, 2), { flag: 'wx' });
  throw error;
} finally {
  await browser.close();
}
