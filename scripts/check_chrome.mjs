// Run with node scripts/check_chrome.mjs <training-output-dir> [--all | --dialogues-only | --nlp-v2 | --nlp-v3] [--headed].
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createHash } from 'node:crypto';
import { createWriteStream, existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const root = fileURLToPath(new URL('../', import.meta.url));
const ddxSource = 'https://doi.org/10.6084/m9.figshare.22687585.v2';
const compact = text => text.replace(/\s+/g, ' ').trim();
const plainReply = text => compact(text.replace(/\[([^\]]+)\]\(https?:\/\/[^\s)]+\)/g, '$1')
  .replace(/\*\*(.+?)\*\*/g, '$1').replace(/^---$/gm, ''));

function installedChrome() {
  const candidates = [process.env.YAI_CHROME_PATH, ...[
    process.env.ProgramFiles, process.env['ProgramFiles(x86)'], process.env.LOCALAPPDATA,
  ].filter(Boolean).map(parent => join(parent, 'Google', 'Chrome', 'Application', 'chrome.exe'))];
  const executable = candidates.find(path => path && existsSync(path));
  assert.ok(executable, 'Install Google Chrome or set YAI_CHROME_PATH to chrome.exe');
  return resolve(executable);
}

function streamEvents(body) {
  return body.split('\n\n').filter(block => block.startsWith('data: '))
    .map(block => JSON.parse(block.slice(6)));
}

async function openSession(page, base, reload = false) {
  const restoring = page.waitForResponse(base + '/api/case');
  if (reload) {
    await page.reload({ waitUntil: 'load' });
  } else {
    const response = await page.goto(base, { waitUntil: 'load' });
    assert.equal(response.status(), 200);
  }
  const response = await restoring;
  assert.equal(response.status(), 200);
  return response.json();
}

async function view(page, { restoredUrgency = false } = {}) {
  const { restoreNotice, ...state } = await page.evaluate(hasNotice => {
    const nodes = selector => Array.from(document.querySelectorAll(selector));
    const text = selector => nodes(selector).map(node => node.textContent);
    const tags = nodes('#symptom-tags .sym-tag, #denied-tags .sym-tag, #result-cards .result-card');
    const replies = nodes('#messages .bot-bubble');
    const reply = replies.at(hasNotice ? -2 : -1);
    return {
      messages: text('#messages .user-bubble'),
      symptoms: text('#symptom-tags .sym-tag'),
      denied: text('#denied-tags .sym-tag'),
      details: nodes('#symptom-details section').map(section => ({
        code: section.dataset.symptom,
        title: section.querySelector('strong').textContent,
        details: Array.from(section.querySelectorAll('li'), li => li.textContent),
      })),
      results: text('#result-cards .result-card strong'),
      hidden: tags.filter(node => !node.checkVisibility({ opacityProperty: true, visibilityProperty: true }))
        .map(node => node.textContent),
      status: document.querySelector('#statusText').textContent,
      links: Array.from(reply?.querySelectorAll('a') ?? [], link => link.href),
      restoreNotice: hasNotice ? replies.at(-1)?.textContent : null,
    };
  }, restoredUrgency);
  if (restoredUrgency) {
    assert.match(restoreNotice ?? '', /cảnh báo cần ưu tiên đánh giá y tế/);
  }
  return state;
}

async function submit(page, base, message, index) {
  const composer = page.locator('#userInput');
  await composer.fill(message);
  const pending = page.waitForResponse(response =>
    response.url() === base + '/api/chat' && response.request().method() === 'POST');
  if (index % 2 === 0) {
    await composer.press('Enter');
  } else {
    await page.locator('#sendBtn').click();
  }
  const response = await pending;
  assert.equal(response.status(), 200, 'HTTP /api/chat');
  let result;
  if (response.headers()['content-type'].startsWith('text/event-stream')) {
    const events = streamEvents(await response.text());
    assert.deepEqual(events.map(item => item.type), ['meta', 'text', 'done']);
    const [meta, reply, done] = events;
    result = { meta, reply: reply.content, results: done.results, transport: 'sse' };
  } else {
    const meta = await response.json();
    result = { meta, reply: meta.reply, results: meta.results ?? [], transport: 'json' };
  }
  await page.waitForFunction(() => !document.getElementById('sendBtn').disabled);
  assert.equal(await composer.inputValue(), '');
  assert.equal(await page.locator('#aiLoadingCard').evaluate(node => node.classList.contains('visible')), false);
  const actualReply = compact(await page.locator('#messages .bot-bubble').last().innerText());
  assert.equal(actualReply, plainReply(result.reply), 'Chrome rendered the server response');
  return result;
}

async function resetSession(page, base) {
  const resetting = page.waitForResponse(base + '/api/reset');
  await page.getByRole('button', { name: 'Bắt đầu cuộc trò chuyện mới' }).click();
  assert.equal((await resetting).status(), 200);
  await page.waitForFunction(() => !document.getElementById('sendBtn').disabled);
  assert.equal(await page.locator('#messages .user-bubble').count(), 0);
}

async function checkSessionControls(page, base, caseState, screenshotDir) {
  const restored = await openSession(page, base, true);
  await page.waitForFunction(count => document.querySelectorAll('#messages .user-bubble').length === count,
    caseState.messages.length);
  assert.deepEqual(await view(page, { restoredUrgency: restored.urgent }), caseState);
  assert.equal(restored.turn, caseState.messages.length);
  const sidebar = page.locator('#sidebarCollapseBtn');
  await sidebar.click();
  assert.equal(await sidebar.getAttribute('aria-expanded'), 'false');
  await sidebar.click();
  assert.equal(await sidebar.getAttribute('aria-expanded'), 'true');
  const downloading = page.waitForEvent('download');
  await page.locator('#summaryBtn').click();
  const download = await downloading;
  assert.equal(download.suggestedFilename(), 'Tom_tat_phien_Y_AI.txt');
  const summaryPath = join(screenshotDir, 'tom-tat-phien-ddxplus.txt');
  await download.saveAs(summaryPath);
  assert.equal(await readFile(summaryPath, 'utf8'), restored.summary_text);
  await resetSession(page, base);
  const fresh = await view(page);
  assert.deepEqual(fresh.messages, []);
  assert.deepEqual(fresh.symptoms, []);
  assert.deepEqual(fresh.details, []);
  assert.deepEqual(fresh.results, []);
  return { restored: true, sidebar_toggle: true, exported_summary: true, reset: true };
}

function compareView(screen, messages, meta, results) {
  assert.deepEqual(screen.messages, messages);
  if (meta.intent !== 'greeting' && meta.intent !== 'help') {
    assert.deepEqual(screen.symptoms, (meta.symptoms ?? []).map(name => 'Có: ' + name));
    assert.deepEqual(screen.denied, (meta.denied ?? []).map(name => 'Không: ' + name));
  }
  assert.deepEqual(screen.results, results.map(result => result.name_vi));
  assert.deepEqual(screen.hidden, [], 'Sidebar tags and results must be visible in Chrome');
}

async function recordSource(page, base, record, index, observation) {
  for (const [turn, message] of record.messages.entries()) {
    const response = await submit(page, base, message, index + turn);
    assert.equal(response.meta.turn, turn + 1);
    observation.turns.push(response);
  }
  const { meta, results } = observation.turns.at(-1);
  const screen = await view(page);
  observation.screen = screen;
  compareView(screen, record.messages, meta, results);
  observation.web_passed = true;
  observation.fact_differences = Object.entries(record.symptoms)
    .filter(([code, expected]) => meta.facts[code]?.state !== expected)
    .map(([code, expected]) => ({ code, expected, observed: meta.facts[code]?.state ?? null }));
  observation.additional_facts = Object.fromEntries(Object.entries(meta.facts)
    .filter(([code]) => !(code in record.symptoms)).map(([code, fact]) => [code, fact.state]));
  if (record.profile) {
    const caseData = await page.evaluate(() => requestJSON('/api/case'));
    observation.profile_differences = Object.entries(record.profile)
      .filter(([key, expected]) => caseData.profile[key] !== expected);
  }
  observation.source_matches = !observation.fact_differences.length && !observation.profile_differences?.length;
  const modelUsed = meta.processing.diagnosis.provider === 'local_diagnosis_model';
  observation.model_used = modelUsed;
  if (modelUsed) {
    assert.ok(screen.links.includes(ddxSource), 'DDXPlus source link appears in Chrome');
    observation.model_label_matches = results[0]?.disease === record.expected_model_disease;
  }
  if (record.expect_warning) {
    assert.equal(meta.urgent, true, 'The source projection contains a warning pattern');
    assert.deepEqual(results, [], 'Warnings take precedence over disease results');
    assert.match(screen.status, /Cần ưu tiên đánh giá y tế/);
  }
  if (record.profile?.temperature_c >= 40.6) {
    assert.equal(meta.processing.diagnosis.pattern, 'high_measured_temperature');
    assert.deepEqual(results, [], 'High measured temperature takes precedence over ranking');
    assert.ok(screen.links.includes('https://medlineplus.gov/ency/article/003090.htm'));
  }
}

async function recordDialogue(page, base, dialogue, explicitAdultAge) {
  const messages = [];
  const turns = [];
  if (explicitAdultAge !== null) {
    const text = 'Tôi ' + explicitAdultAge + ' tuổi.';
    await submit(page, base, text, 0);
    messages.push(text);
    const stored = await page.evaluate(() => requestJSON('/api/case'));
    assert.equal(stored.profile.age, explicitAdultAge, 'Explicit adult age was stored');
  }
  for (const [index, expected] of dialogue.turns.entries()) {
    const { meta, reply, results } = await submit(page, base, expected.text, index);
    if (meta.intent === 'reset') messages.length = 0;
    else messages.push(expected.text);
    compareView(await view(page), messages, meta, results);
    const stored = await page.evaluate(() => requestJSON('/api/case'));
    turns.push({ meta, reply, results, profile: stored.profile, reported_conditions: stored.reported_conditions });
  }
  return { id: dialogue.id, style: dialogue.style, turns };
}

async function main() {
  const [directory, ...flags] = process.argv.slice(2);
  const scopes = ['--all', '--dialogues-only', '--nlp-v2', '--nlp-v3'];
  const adultArgs = flags.filter(flag => /^--adult-age=(?:[1-9]\d|1[01]\d|120)$/.test(flag));
  const trainingArgs = flags.filter(flag => /^--training-dir=.+$/.test(flag));
  const explicitAdultAge = adultArgs.length ? Number(adultArgs[0].split('=')[1]) : null;
  if (!directory || flags.some(flag => ![...scopes, '--headed', '--source-age', ...adultArgs, ...trainingArgs].includes(flag))
      || trainingArgs.length > 1
      || adultArgs.length > 1 || (explicitAdultAge !== null && explicitAdultAge < 18)
      || flags.filter(flag => scopes.includes(flag)).length > 1) {
    throw new Error('Usage: node scripts/check_chrome.mjs <output-dir> [--training-dir=PATH] [--all | --dialogues-only | --nlp-v2 | --nlp-v3] [--headed] [--source-age] [--adult-age=30]');
  }
  const runDir = resolve(directory);
  const all = flags.includes('--all');
  const nlpV2 = flags.includes('--nlp-v2');
  const nlpV3 = flags.includes('--nlp-v3');
  const dialoguesOnly = flags.includes('--dialogues-only') || nlpV2 || nlpV3;
  const headless = !flags.includes('--headed');
  const screenshotDir = join(runDir, 'chrome');
  await mkdir(screenshotDir, { recursive: true });
  const playwrightPath = process.env.YAI_PLAYWRIGHT_PATH || 'playwright';
  const { chromium } = require(playwrightPath);
  const playwrightVersion = require(join(playwrightPath, 'package.json')).version;
  const startedAt = new Date().toISOString();
  const scriptArgs = ['-B', '-u', '-m', 'scripts.chrome_source_cases', runDir];
  if (trainingArgs.length) scriptArgs.push(...trainingArgs);
  if (flags.includes('--source-age')) scriptArgs.push('--source-age');
  if (all) scriptArgs.push('--all');
  if (dialoguesOnly) scriptArgs.push(nlpV2 ? '--nlp-v2' : nlpV3 ? '--nlp-v3' : '--dialogues-only');
  const server = spawn(join(root, '.venv', 'Scripts', 'python.exe'), scriptArgs, {
    cwd: root, windowsHide: true, env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
  });
  const serverLog = createWriteStream(join(runDir, 'chrome-server.log'));
  server.stderr.pipe(serverLog);
  const exited = once(server, 'exit');
  const lines = createInterface({ input: server.stdout, crlfDelay: Infinity });
  let browser;
  try {
    const [line] = await Promise.race([once(lines, 'line'), exited.then(([code]) => {
      throw new Error('Local demo exited before it was ready (' + code + '). See chrome-server.log.');
    })]);
    const fixture = JSON.parse(line);
    const { cases, dialogues, coverage, base_url: base, web_code_sha256: webCode, ...training } = fixture;
    const executable = installedChrome();
    browser = await chromium.launch({ channel: 'chrome', executablePath: executable, headless });
    const cdp = await browser.newBrowserCDPSession();
    const version = await cdp.send('Browser.getVersion');
    assert.match(version.product, /^Chrome\//);
    console.log(version.product + ' | ' + executable + ' | ' + cases.length + ' source records, ' + dialogues.length + ' dialogue scenarios');
    const checked = new Array(cases.length);
    const checkedDialogues = new Array(dialogues.length);
    const screenshots = {};
    const status = await (await fetch(base + '/api/status')).json();
    const providerStatus = await (await fetch(base + '/api/providers/status')).json();
    assert.equal(status.disease_model?.model, training.model);
    assert.equal(providerStatus.chat.provider, 'disabled');
    assert.equal(providerStatus.chat.cloud_chat, false);
    assert.deepEqual(providerStatus.chat.order, ['knowledge_base']);
    const workerCount = (all || dialoguesOnly) && headless ? 4 : 1;
    let completed = 0;
    let sessionChecks;

    const runWorker = async worker => {
      const context = await browser.newContext({ viewport: { width: 1440, height: 990 }, locale: 'vi-VN',
        timezoneId: 'Asia/Ho_Chi_Minh', reducedMotion: 'reduce' });
      await context.route('**/*', route => route.request().url().startsWith(base + '/')
        ? route.continue() : route.abort());
      const page = await context.newPage();
      page.setDefaultTimeout(8000);
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      try {
        const initial = await openSession(page, base);
        assert.equal(initial.turn, 0, 'Each worker starts with a fresh session');
        for (let index = worker; index < cases.length; index += workerCount) {
          if (!training.flask_testing && index !== worker) {
            // Separate source cases without spending a second POST per row.
            // The two-turn session still exercises the actual reset control.
            await context.clearCookies();
            assert.equal((await openSession(page, base, true)).turn, 0);
          }
          const record = cases[index];
          const observation = { ...record, turns: [] };
          try {
            await recordSource(page, base, record, index, observation);
            assert.deepEqual(errors, []);
            const { meta, results } = observation.turns.at(-1);
            const screenshotKey = record.dataset === 'ddxplus'
              ? (meta.urgent ? 'ddxplus-canh-bao' : observation.model_label_matches
                ? 'ddxplus-mo-hinh' : !results.length ? 'ddxplus-chua-du-du-kien' : null)
              : record.profile?.temperature_c >= 40.6 ? 'acute_inflammations-nhiet-do-cao' : record.dataset;
            if (screenshotKey && !screenshots[screenshotKey]) {
              screenshots[screenshotKey] = record.row_id;
              await page.screenshot({ path: join(screenshotDir, screenshotKey + '.png') });
            }
            if (!sessionChecks && record.messages.length > 1) {
              await page.screenshot({ path: join(screenshotDir, 'ddxplus-hai-luot.png') });
              screenshots['ddxplus-hai-luot'] = record.row_id;
              sessionChecks = await checkSessionControls(page, base, observation.screen, screenshotDir);
            }
          } catch (error) {
            observation.error = error.message;
          }
          checked[index] = observation;
          completed++;
          if (!all || observation.error || !observation.source_matches) {
            const outcome = observation.error ? 'FAIL ' + observation.error
              : 'HTTP/UI OK, source facts ' + (observation.source_matches ? 'OK' : 'DIFFER');
            console.log(record.dataset + '/' + record.row_id + ' | ' + outcome);
          }
          if (all && completed % 250 === 0) console.log('Source rows: ' + completed + '/' + cases.length);
          errors.length = 0;
          if (training.flask_testing && await page.locator('#messages .user-bubble').count()) {
            await resetSession(page, base);
          }
        }
        for (let index = worker; index < dialogues.length; index += workerCount) {
          const dialogue = dialogues[index];
          try {
            checkedDialogues[index] = await recordDialogue(page, base, dialogue, explicitAdultAge);
            assert.deepEqual(errors, []);
          } catch (error) {
            checkedDialogues[index] = { id: dialogue.id, error: error.message };
            console.log(dialogue.id + ' | FAIL ' + error.message);
          }
          errors.length = 0;
          if (await page.locator('#messages .user-bubble').count()) await resetSession(page, base);
        }
      } finally {
        await context.close();
      }
    };
    await Promise.all(Array.from({ length: workerCount }, (_, worker) => runWorker(worker)));

    const output = {
      started_at_utc: startedAt, finished_at_utc: new Date().toISOString(), headless,
      browser: { product: version.product, executable, playwright: playwrightVersion, reduced_motion: 'reduce',
        user_agent: version.userAgent }, server: { base_url: base, status, provider: 'disabled', testing: training.flask_testing },
      code_sha256: createHash('sha256').update(await readFile(fileURLToPath(import.meta.url))).digest('hex'),
      web_code_sha256: webCode, training, coverage, session_checks: sessionChecks, screenshots,
      engineering_age_preamble: explicitAdultAge,
      records: checked, dialogue_records: checkedDialogues,
    };
    await writeFile(join(runDir, 'chrome-results.json'), JSON.stringify(output, null, 2) + '\n', 'utf8');
    if (checked.length) {
      console.log('HTTP/UI: ' + checked.filter(item => item.web_passed).length + '/' + checked.length);
      console.log('Source factual projection: ' + checked.filter(item => item.source_matches).length + '/' + checked.length);
      console.log('DDXPlus cross-checks shown: ' + checked.filter(item => item.model_used).length);
      console.log('Assertion errors: ' + checked.filter(item => item.error).length);
      const shown = checked.some(item => item.model_used);
      const expectsModelOutput = status.disease_model_status !== 'research_only';
      if (!sessionChecks || shown !== expectsModelOutput
          || checked.some(item => item.error || !item.source_matches)) process.exitCode = 1;
    }
    if (dialogues.length) {
      console.log('Dialogue scenarios: ' + checkedDialogues.filter(item => !item.error).length + '/' + dialogues.length);
      if (checkedDialogues.some(item => item.error)) process.exitCode = 1;
    }
  } finally {
    try {
      await browser?.close();
    } finally {
      lines.close();
      server.stdin.end();
      await exited;
    }
  }
}

export { checkSessionControls, installedChrome, openSession, submit, view };

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(error);
    process.exitCode = 1;
  });
}
