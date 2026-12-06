// Exercise real form input, an opener-cloned tab, reload and independent reset.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { installedChrome, openSession, submit } from './check_chrome.mjs';

const [base, destination] = process.argv.slice(2);
assert.equal(new URL(base).hostname, '127.0.0.1');
const provider = (await (await fetch(base + '/api/providers/status')).json()).chat;
assert.equal(provider.provider, 'disabled');
assert.equal(provider.cloud_chat, false);
const status = await (await fetch(base + '/api/status')).json();
const { chromium } = createRequire(import.meta.url)(process.env.YAI_PLAYWRIGHT_PATH || 'playwright');
const browser = await chromium.launch({ executablePath: installedChrome(), headless: false });
const log = [];
await mkdir(destination, { recursive: true });
try {
  const context = await browser.newContext({ locale: 'vi-VN', reducedMotion: 'reduce' });
  await context.route('**/*', route => route.request().url().startsWith(base + '/') ? route.continue() : route.abort());
  const page = await context.newPage();
  const state = p => p.evaluate(() => requestJSON('/api/case'));
  async function say(p, tab, text) {
    const start = performance.now();
    const { meta, reply, results } = await submit(p, base, text, log.length);
    const saved = await state(p);
    assert.equal(saved.messages.at(-1).content, reply);
    log.push({ tab, text, reply, primary: meta.primary_intent, flags: meta.safety.flags,
      pending: saved.followup, facts: saved.facts, profile: saved.profile, diseases: results.map(r => r.disease),
      browser_ms: Math.round(performance.now() - start) });
    return saved;
  }
  assert.equal((await openSession(page, base)).turn, 0);
  await say(page, 'A', 'Chào bạn.');
  const head = await say(page, 'A', 'Tui nhức đầu.');
  assert.equal(head.followup.field, 'duration');
  const aside = await say(page, 'A', 'Ở nhà có mình tui, thấy cô đơn quá trời.');
  assert.deepEqual(aside.followup, head.followup);
  assert.deepEqual(aside.facts, head.facts);
  const duration = await say(page, 'A', 'Từ sáng.');
  assert.equal(duration.profile.duration.toLowerCase(), 'từ sáng');
  const dialect = await say(page, 'A', 'Bữa nay tui rầu quá, đi làm về không có ai để kể chuyện.');
  assert.equal(log.at(-1).primary, 'emotional_support');
  assert.deepEqual(dialect.profile, duration.profile);
  assert.deepEqual(dialect.followup, duration.followup);
  const unrelated = await say(page, 'A', 'Bữa nay tui về nhà sớm với ghé chợ.');
  assert.deepEqual(unrelated.profile, duration.profile);
  assert.deepEqual(unrelated.followup, duration.followup);
  await say(page, 'A', 'Tui hỏi ngoài lề chút, bạn biết Python hông?');
  const family = await say(page, 'A', 'Má tui bị ho, riêng tui còn nhức đầu.');
  assert.equal(family.facts.cough, undefined);
  const question = await say(page, 'A', 'Vậy tui có thể bị gì?');
  assert.equal(question.followup.field, 'age');
  const adult = await say(page, 'A', '32');
  assert.equal(adult.profile.age, 32);
  await say(page, 'A', 'Tui còn sốt với ho và đau họng.');
  await page.screenshot({ path: join(destination, 'tab-a.png') });

  const popupEvent = page.waitForEvent('popup');
  await page.evaluate(() => window.open(location.href, '_blank') && true);
  const second = await popupEvent;
  await second.waitForLoadState();
  assert.deepEqual((await state(second)).facts, {});
  const danger = await say(second, 'B', 'Tôi không sốt rồi đột ngột méo miệng.');
  assert.equal(danger.urgent, true);
  const sticky = await say(second, 'B', 'Chào, cho hỏi chuyện khác nha.');
  assert.equal(sticky.urgent, true);
  assert.equal((await state(page)).urgent, false);
  const restored = await openSession(second, base, true);
  assert.equal(restored.urgent, true);
  await second.screenshot({ path: join(destination, 'tab-b-safety.png') });
  await second.getByRole('button', { name: 'Bắt đầu cuộc trò chuyện mới' }).click();
  await second.waitForFunction(() => !document.getElementById('sendBtn').disabled);
  assert.equal((await state(second)).urgent, false);
  const urinary = await say(second, 'B', 'Tui 36 tuổi, tiểu buốt và đi tiểu hoài.');
  assert.equal(urinary.followup.symptom, 'fever');
  await say(second, 'B', 'Tui tuyệt vọng quá.');
  const unclear = await say(second, 'B', 'Ừ.');
  assert.match(unclear.messages.at(-1).content, /làm đau bản thân/);
  assert.deepEqual(unclear.followup, urinary.followup);
  const denied = await say(second, 'B', 'Dạ hổng có nghen.');
  assert.equal(denied.urgent, false);
  assert.deepEqual(denied.facts, urinary.facts);
  for (const text of ['Có.', 'Có.']) {
    const ambiguous = await say(second, 'B', text);
    assert.deepEqual(ambiguous.followup, urinary.followup);
    assert.deepEqual(ambiguous.facts, urinary.facts);
  }
  const current = await say(second, 'B', 'Tui nói chuyện lúc nãy nghen, tui hổng có sốt.');
  assert.equal(current.facts.fever.state, 'absent');
  const mixed = await say(second, 'B', 'Tui muốn hỏi về cúm vì đang đau ngực và khó thở.');
  assert.equal(mixed.urgent, true);
  assert.equal(mixed.facts.chest_pain.state, 'present');
  assert.equal(mixed.facts.shortness_of_breath.state, 'present');
  await second.screenshot({ path: join(destination, 'tab-b-urgent-mixed-intent.png') });
  const reopened = await openSession(page, base, true);
  assert.equal(reopened.profile.age, 32);
  assert.equal(reopened.facts.cough.state, 'present');
  await say(page, 'A', 'Cảm ơn bạn.');
  const product = (await (await browser.newBrowserCDPSession()).send('Browser.getVersion')).product;
  await writeFile(join(destination, 'conversation.json'), JSON.stringify({ product, intent_router_version: status.intent_router_version,
    provider: provider.provider, same_cookie_context: true,
    popup_isolated: true, restored: true, scoped_reset: true, log }, null, 2), { flag: 'wx' });
  console.log(product, log.length, 'turns; popup, reload, reset passed');
} finally {
  await browser.close();
}
