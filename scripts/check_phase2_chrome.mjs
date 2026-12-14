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
const releaseSuite = scenarios.every(scenario => scenario.objective);
const status = await (await fetch(base + '/api/status')).json();
assert.equal(status.diagnostic_reasoning_version, 'phase2');
const modelDisabled = process.env.DIAGNOSIS_MODEL === 'disabled';
const expectedModelState = process.env.YAI_EXPECT_MODEL_STATE;
if (expectedModelState) assert.equal(status.disease_model_status, expectedModelState);
const modelAvailable = !modelDisabled && (!expectedModelState || ['ready', 'research_only'].includes(expectedModelState));
assert.equal(status.disease_model?.model ?? null, modelAvailable ? 'bernoulli_nb' : null);
const configuration = (await (await fetch(base + '/api/providers/status')).json()).chat;
const expectedProvider = process.env.YAI_EXPECT_QA_PROVIDER || 'disabled';
assert.ok(['disabled', 'lmstudio'].includes(expectedProvider));
assert.equal(configuration.provider, expectedProvider);
assert.equal(configuration.cloud_chat, false);
const { chromium } = createRequire(import.meta.url)(process.env.YAI_PLAYWRIGHT_PATH || 'playwright');
const headless = process.env.YAI_BROWSER_HEADLESS === '1';
const browser = await chromium.launch({ executablePath: installedChrome(), headless });
const records = [];
const pageErrors = [];
const consoleErrors = [];
let blocked = 0;
let sessionControls;
const evidence = new Set(['P202', 'P212', 'P225', 'P233', 'P212-USER', 'C212-SCREEN', 'H2121-A', 'H2121-B', 'H2121-D',
  'dev-life', 'dev-pause', 'hold-resolve', 'fu-detour']);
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
      page.on('pageerror', error => pageErrors.push(error.message));
      page.on('console', message => {
        if (message.type() === 'error') consoleErrors.push({ id: scenario.id, text: message.text() });
      });
      assert.equal((await openSession(page, base)).turn, 0);
      if (scenario.id === 'P212-USER' || scenario.id === 'fu-detour') {
        const input = page.locator('#userInput');
        await input.fill('Một dòng');
        await input.press('Shift+Enter');
        assert.ok((await input.inputValue()).includes('\n'));
        assert.equal((await page.evaluate(() => requestJSON('/api/case'))).turn, 0);
        await input.fill('');
      }
      let visibleFrom = 0;
      for (const [index, row] of scenario.turns.entries()) {
        let loading;
        if (row.check_loading) {
          let finishLoadingCheck, failLoadingCheck;
          loading = new Promise((resolve, reject) => {
            finishLoadingCheck = resolve;
            failLoadingCheck = reject;
          });
          await page.route(base + '/api/chat', async route => {
            try {
              await page.waitForFunction(() => document.getElementById('sendBtn').disabled &&
                document.getElementById('aiLoadingCard').classList.contains('visible'));
              await route.continue();
              finishLoadingCheck(true);
            } catch (error) {
              failLoadingCheck(error);
              await route.abort();
            }
          }, { times: 1 });
        }
        const start = performance.now();
        const [entry, loadingChecked] = await Promise.all([submit(page, base, row.text, index), loading]);
        const ms = performance.now() - start;
        const saved = await page.evaluate(() => requestJSON('/api/case'));
        const { facts, profile, followup, urgent } = saved;
        assert.deepEqual(entry.meta.facts, facts, 'Trạng thái SSE/JSON và SQLite');
        assert.deepEqual(entry.meta.symptom_details, saved.symptom_details, 'Chi tiết theo triệu chứng ở SSE/JSON và SQLite');
        assert.deepEqual(entry.results, saved.results, 'Nhận định SSE/JSON và SQLite');
        assert.deepEqual(entry.meta.pending_question ?? null, followup, 'Pending SSE/JSON và SQLite');
        assert.deepEqual(entry.meta.dialogue ?? null, saved.dialogue ?? null, 'Hành động và trạng thái tạm dừng');
        assert.deepEqual(entry.meta.reported_conditions, saved.reported_conditions, 'Thông tin bệnh được báo');
        const showFollowup = !entry.meta.urgent && !saved.dialogue?.pending_paused && followup?.kind === 'differential';
        assert.equal(await page.locator('#followupPanel').isVisible(), showFollowup, 'Hiển thị câu hỏi đang hoạt động');
        const screen = await view(page);
        assert.deepEqual(screen.messages, scenario.turns.slice(visibleFrom, index + 1).map(turn => turn.text));
        assert.deepEqual(screen.results, saved.results.map(result => result.name_vi));
        const tags = (id) => page.locator('#' + id + '-tags .sym-tag').allTextContents();
        assert.deepEqual(screen.symptoms, saved.symptoms.map(name => 'Có: ' + name));
        assert.deepEqual(screen.denied, saved.denied.map(name => 'Không: ' + name));
        assert.deepEqual(await tags('resolved'), saved.resolved.map(name => 'Đã hết: ' + name));
        assert.deepEqual(await tags('unknown'), saved.unknown.map(name => 'Chưa rõ: ' + name));
        assert.deepEqual(screen.details, (saved.symptom_details ?? []).map(group => ({
          code: group.code,
          title: group.label + (group.state === 'resolved' ? ' · Đã hết' : ''),
          details: group.details.map(item => item.label + ' — ' + item.value),
        })));
        assert.deepEqual(await tags('reported'), saved.reported_conditions.map(item => item.name + ' · ' + item.label));
        const observation = { id: scenario.id, turn: index + 1, text: row.text,
          answer: { ...entry.meta, reply: entry.reply, results: entry.results },
          saved: releaseSuite ? saved : { facts, profile, followup, urgent }, transport: entry.transport, ms };
        if (releaseSuite) {
          observation.ui = { consistent: true, status: screen.status };
          if (loadingChecked) observation.ui.loading_checked = true;
          if (row.browser_reload) {
            const restored = await openSession(page, base, true);
            const restoredTurns = saved.messages.filter(item => item.role === 'user').length;
            visibleFrom = index + 1 - restoredTurns;
            await page.waitForFunction(count => document.querySelectorAll('#messages .user-bubble').length === count, restoredTurns);
            assert.deepEqual(restored, saved, 'Khôi phục hồ sơ sau khi tạm dừng');
            await page.waitForFunction(label => document.getElementById('statusText').textContent === label, screen.status);
            assert.deepEqual(await view(page, { restoredUrgency: restored.urgent }),
              { ...screen, messages: screen.messages.slice(-restoredTurns) });
            assert.equal(await page.locator('#followupPanel').isVisible(), showFollowup);
            observation.ui.reloaded = true;
            await page.screenshot({ path: join(dir, scenario.id + '-restored.png') });
          }
          if (entry.meta.urgent) {
            assert.deepEqual(saved.safety, entry.meta.safety, 'Cờ theo chủ thể nhất quán');
            const other = saved.safety.other_person_flags.length > 0;
            const expected = other ? (saved.urgent ? 'Cảnh báo cho bạn và người được nhắc' : 'Cảnh báo cho người được nhắc') :
              'Cần ưu tiên đánh giá y tế';
            assert.equal(screen.status, expected);
            assert.deepEqual(screen.results, []);
            assert.ok(await page.locator('#followupPanel').isHidden());
            if (index === 0 || scenario.id === 'D211-MIX' || scenario.id === 'R211-02') {
              const reloaded = await openSession(page, base, true);
              await page.waitForFunction(label => document.getElementById('statusText').textContent === label, expected);
              assert.deepEqual(reloaded, saved);
              assert.deepEqual((await view(page)).results, []);
              observation.ui.reloaded = true;
              await page.screenshot({ path: join(dir, scenario.id + '-safety.png') });
            }
          } else {
            assert.equal(screen.status.startsWith('Cảnh báo cho'), false);
          }
        }
        records.push(observation);
        if (scenario.id === 'C212-SCREEN' && index === 9) {
          await page.screenshot({ path: join(dir, 'C212-SCREEN-fever.png') });
        }
        if (evidence.has(scenario.id) && index === scenario.turns.length - 1) {
          await page.screenshot({ path: join(dir, scenario.id + '.png') });
        }
      }
      if (scenario.id === 'C212-SCREEN') {
        sessionControls = await checkSessionControls(page, base, await view(page), dir);
      }
      if (scenario.id === 'P233' || scenario.id === 'fu-detour') {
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
      if (releaseSuite && scenario.turns.length >= 20) {
        await page.screenshot({ path: join(dir, scenario.id + '.png') });
        const isolated = await context.newPage();
        assert.equal((await openSession(isolated, base)).turn, 0);
        await isolated.route(base + '/api/chat', route => route.abort('failed'), { times: 1 });
        await isolated.locator('#userInput').fill('Tui ho.');
        await isolated.locator('#sendBtn').click();
        await isolated.getByText('Kết nối bị gián đoạn.', { exact: false }).waitFor();
        assert.ok(await isolated.locator('#sendBtn').isEnabled());
        assert.deepEqual((await isolated.evaluate(() => requestJSON('/api/case'))).facts, {});
        const prior = await submit(isolated, base, 'Tui 29 tuổi, bị sốt, ho, đau cơ và ớn lạnh.', 0);
        assert.ok(prior.results.length);
        await isolated.route(base + '/api/chat', async route => {
          const response = await route.fetch();
          const complete = await response.text();
          assert.match(complete, /"type": "done"/);
          await route.fulfill({ response, body: complete.split('\n\n').slice(0, 2).join('\n\n') + '\n\n' });
        }, { times: 1 });
        await isolated.locator('#userInput').fill('Con tui ho ra máu, còn tui vẫn ho.');
        await isolated.locator('#sendBtn').click();
        await isolated.waitForFunction(() => !document.getElementById('sendBtn').disabled);
        await isolated.getByText('Kết nối bị gián đoạn.', { exact: false }).last().waitFor();
        assert.deepEqual((await view(isolated)).results, []);
        assert.equal((await view(isolated)).status, 'Cảnh báo cho người được nhắc');
        if (scenario.retry_after_disconnect) {
          assert.equal(await isolated.locator('#userInput').inputValue(), 'Con tui ho ra máu, còn tui vẫn ho.');
          const duplicate = isolated.waitForResponse(response => response.url() === base + '/api/chat');
          await isolated.locator('#sendBtn').click();
          assert.equal((await duplicate).status(), 409);
          await isolated.waitForFunction(() => !document.getElementById('sendBtn').disabled);
          assert.deepEqual((await view(isolated)).messages, ['Tui 29 tuổi, bị sốt, ho, đau cơ và ớn lạnh.', 'Con tui ho ra máu, còn tui vẫn ho.']);
        }
        const afterPause = await openSession(isolated, base, true);
        assert.equal(afterPause.turn, 2);
        assert.equal(afterPause.safety.urgent, true);
        assert.deepEqual(afterPause.results, []);
        await isolated.close();
        if (scenario.turns.length > 30) {
          const before = await page.evaluate(() => requestJSON('/api/case'));
          const reloaded = await openSession(page, base, true);
          await page.waitForFunction(() => document.querySelectorAll('#messages .user-bubble').length === 30);
          assert.deepEqual(reloaded, before);
          assert.deepEqual((await view(page)).messages, scenario.turns.slice(-30).map(turn => turn.text));
          assert.equal(reloaded.turn, scenario.turns.length);
        }
        sessionControls = { ...(scenario.turns.length > 30 ? { restored: true, retained_user_turns: 30 }
          : await checkSessionControls(page, base, await view(page), dir)),
          tabs_isolated: true, interrupted_request_did_not_modify_case: true, stale_results_hidden_before_done: true,
          ...(scenario.retry_after_disconnect ? { replay_did_not_duplicate_turn: true } : {}) };
      }
    } finally {
      await context.close();
    }
  }
  const browserProcesses = (await cdp.send('SystemInfo.getProcessInfo')).processInfo;
  assert.deepEqual(pageErrors, [], 'Lỗi JavaScript không được bắt');
  assert.deepEqual(consoleErrors, [], 'Lỗi console trên trang hội thoại');
  await writeFile(out, JSON.stringify({ product, headless, blocked_external_requests: blocked,
    dataset_sha256: createHash('sha256').update(bytes).digest('hex'), records, session_controls: sessionControls,
    browser_processes: browserProcesses, page_errors: pageErrors, console_errors: consoleErrors,
    disease_model: status.disease_model, chat_provider: configuration.provider }, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' });
  console.log(product + ' | ' + scenarios.length + ' phiên | ' + records.length + ' lượt đã gửi qua UI');
} finally {
  await browser.close();
}
