'use strict';
const test = require('node:test');
const assert = require('node:assert');
const c = require('./item-check');
const bot = require('./reset-bot');

const bugForm = (over = {}) => {
  const f = {
    'Area': '[Engine]  (speed, kernels, models, the server and API)',
    'Terminal or source?': 'Terminal (the `strata` command)',
    'What happened': 'Decode stops after two minutes with "CUDA error 700". I expected it to continue.',
    'Smallest steps or command that reproduce it': '_No response_',
    'Reproduction status': 'Reproduced locally',
    'PolyStrata version': 'PolyStrata 0.2.0-beta · engine 0.1.45.3',
    'Graphics card, memory and system': 'RTX 5070 12 GB · 64 GB RAM · Windows 11',
    ...over,
  };
  return Object.entries(f).map(([k, v]) => `### ${k}\n\n${v}`).join('\n\n');
};

test('title prefix', () => {
  assert.ok(c.hasAreaPrefix('[Engine] fix decode'));
  assert.ok(c.hasAreaPrefix('[Docs] x'));
  assert.ok(!c.hasAreaPrefix('Engine fix'));
  assert.ok(!c.hasAreaPrefix('[engine] fix'));
  assert.ok(!c.hasAreaPrefix('[Engine]'));
  assert.ok(!c.hasAreaPrefix('[Engine] '));
  assert.ok(!c.hasAreaPrefix('[Area] foo'));
  assert.ok(!c.hasAreaPrefix(''));
  assert.ok(!c.hasAreaPrefix(undefined));
});

test('filled bug form passes in both modes', () => {
  for (const mode of ['intake', 'reopen']) {
    const r = c.checkIssue({ title: '[Engine] decode stops', body: bugForm(), labels: ['bug'], mode });
    assert.deepStrictEqual(r.missing, []);
    assert.strictEqual(r.kind, 'bug');
  }
});

test('bug form: missing parts are named', () => {
  const r = c.checkIssue({ title: 'decode stops', body: bugForm({ 'PolyStrata version': '_No response_', 'What happened': 'bad' }) });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => /title/i.test(m)));
  assert.ok(r.missing.some((m) => m.includes('What happened')));
  assert.ok(r.missing.some((m) => m.includes('PolyStrata version')));
});

test('reopen needs a 0.2 version, intake does not', () => {
  const body = bugForm({ 'PolyStrata version': 'PolyStrata 0.1.44' });
  assert.ok(c.checkIssue({ title: '[Engine] x y', body, mode: 'intake' }).ok);
  const r = c.checkIssue({ title: '[Engine] x y', body, mode: 'reopen' });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => m.includes('0.2.0-beta')));
});

test('html comments and placeholders do not count', () => {
  const r = c.checkIssue({ title: '[Engine] x y', body: bugForm({ 'What happened': '<!-- describe -->' }) });
  assert.ok(r.missing.some((m) => m.includes('What happened')));
});

test('feature and question forms', () => {
  const f = '### Area\n\n[GUI]  (the web page: Monitor, Requests, About)\n\n### What do you want to do?\n\nLet me pin a model to the top of the list on the page.';
  assert.ok(c.checkIssue({ title: '[GUI] pin models', body: f, mode: 'reopen' }).ok);
  assert.ok(!c.checkIssue({ title: '[GUI] pin models', body: '### Area\n\n[GUI]\n\n### What do you want to do?\n\n_No response_' }).ok);
  const q = '### Area\n\n[Other]\n\n### Your question\n\nHow do I move the model folder to another drive?';
  assert.ok(c.checkIssue({ title: '[Other] model folder', body: q }).ok);
});

test('free-form issue', () => {
  const good = 'PolyStrata 0.2.0-beta on an RTX 3060 12 GB with 32 GB RAM on Linux: the server hangs when I send two requests at once. Expected both to finish.';
  assert.ok(c.checkIssue({ title: '[Engine] hang on two requests', body: good, mode: 'reopen' }).ok);
  assert.ok(!c.checkIssue({ title: '[Engine] hang', body: 'it crashes', mode: 'intake' }).ok);
  const old = good.replace('0.2.0-beta', '0.1.40');
  assert.ok(c.checkIssue({ title: '[Engine] hang', body: old, mode: 'intake' }).ok);
  assert.ok(!c.checkIssue({ title: '[Engine] hang', body: old, mode: 'reopen' }).ok);
  assert.ok(c.checkIssue({ title: '[Other] idea', body: 'It would help if the app remembered my last model between runs, today I pick it again.', labels: ['enhancement'], mode: 'reopen' }).ok);
});

const prBody = (over = {}) => {
  const p = {
    problem: 'Decode stopped on prompts above 8k because the stop check read the wrong length. Now it continues.',
    validation: '**Passed:** `ctest -R decode`, commit abcdef1, RTX 3060, 12 of 12.\n\n**Failed:** none observed\n\n**Not run:** HIP build',
    ...over,
  };
  return `## Problem and result\n<!-- hint -->\n${p.problem}\n\n## Related discussion\nnone\n\n## Approach\nFix the length.\n\n## Validation\n${p.validation}\n\n## Limits\nnone`;
};

test('filled PR passes', () => {
  assert.deepStrictEqual(c.checkPull({ title: '[Engine] fix stop', body: prBody(), mode: 'reopen' }).missing, []);
});

test('untouched PR template fails', () => {
  const tpl = '## Problem and result\n<!-- What triggered -->\n\n## Validation\n<!-- cmds -->\n\n**Passed:**\n<!-- x -->\n\n**Failed:**\n\n**Not run:**\n';
  const r = c.checkPull({ title: '[Engine] fix stop', body: tpl });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => m.includes('Problem and result')));
  assert.ok(r.missing.some((m) => m.includes('Validation')));
});

test('PR: empty body and bad title', () => {
  const r = c.checkPull({ title: 'fix', body: null });
  assert.ok(!r.ok);
  assert.ok(r.missing.length >= 2);
});

test('PR reopen needs a revision', () => {
  const body = prBody({ validation: '**Passed:** I tried it and it worked for me on my machine, looked fine.' });
  assert.ok(c.checkPull({ title: '[Engine] x y', body, mode: 'intake' }).ok);
  assert.ok(!c.checkPull({ title: '[Engine] x y', body, mode: 'reopen' }).ok);
});

test('free-form PR', () => {
  const body = 'This fixes a crash when the context is above 8k, because the length was read from the wrong field. Before it aborted, after it continues. I built it on CUDA and ran the decode test, passed.';
  assert.ok(c.checkPull({ title: '[Engine] fix crash', body }).ok);
  assert.ok(!c.checkPull({ title: '[Engine] fix crash', body: 'fixes stuff' }).ok);
});

test('messages', () => {
  const m = c.intakeComment(false, ['a', 'b']);
  assert.ok(m.includes('- [ ] a') && m.includes('/reopen') && m.includes('CONTRIBUTING.md'));
  assert.ok(c.staleComment(true).includes('/reopen'));
});

// handlers with a fake GitHub client
function fake(calls, extra = {}) {
  const rest = {
    issues: {
      getLabel: async () => ({}),
      createLabel: async (a) => calls.push(['createLabel', a.name]),
      addLabels: async (a) => calls.push(['addLabels', a.labels]),
      removeLabel: async (a) => calls.push(['removeLabel', a.name]),
      createComment: async (a) => calls.push(['comment', a.body]),
      update: async (a) => calls.push(['update', a.state]),
      get: async () => ({ data: extra.live }),
      listEvents: async () => {},
      listForRepo: async () => {},
    },
    pulls: { get: async () => ({ data: { mergeable_state: 'clean' } }) },
  };
  return { rest, paginate: async (fn) => (fn === rest.issues.listEvents ? (extra.events || []) : (extra.items || [])) };
}
const core = { info() {} };
const repo = { owner: 'o', repo: 'r' };

test('intake labels and comments once', async () => {
  const calls = [];
  const item = { number: 1, title: 'bad', body: '', labels: [], user: { type: 'User' }, author_association: 'NONE' };
  await bot.intake({ github: fake(calls), context: { repo, payload: { action: 'opened', issue: item } }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['addLabels', 'comment']);
  calls.length = 0;
  item.labels = [{ name: 'needs-format' }];
  await bot.intake({ github: fake(calls), context: { repo, payload: { action: 'edited', issue: item } }, core });
  assert.deepStrictEqual(calls, []);
});

test('intake clears the label when edited into shape', async () => {
  const calls = [];
  const item = { number: 1, title: '[Engine] x y', body: bugForm(), labels: [{ name: 'needs-format' }], user: { type: 'User' } };
  await bot.intake({ github: fake(calls), context: { repo, payload: { action: 'edited', issue: item } }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['removeLabel', 'comment']);
});

test('reopen: ignores strangers, reopens the author when it passes', async () => {
  const issue = { number: 5, state: 'closed', user: { login: 'amy' }, labels: [] };
  let calls = [];
  const comment = { body: '/reopen', user: { login: 'bob', type: 'User' }, author_association: 'NONE' };
  await bot.reopen({ github: fake(calls), context: { repo, payload: { issue, comment } }, core });
  assert.deepStrictEqual(calls, []);

  const live = { number: 5, title: '[Engine] x y', body: bugForm(), labels: [] };
  comment.user.login = 'amy';
  await bot.reopen({ github: fake(calls, { live }), context: { repo, payload: { issue, comment } }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['update', 'removeLabel', 'comment']);
  assert.strictEqual(calls[0][1], 'open');

  calls = [];
  live.title = 'no prefix';
  await bot.reopen({ github: fake(calls, { live }), context: { repo, payload: { issue, comment } }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['comment']);
  assert.ok(calls[0][1].includes('Not reopened'));
});

test('sweep closes only old flagged items', async () => {
  const calls = [];
  const old = new Date(Date.now() - 6 * 86400000).toISOString();
  const fresh = new Date(Date.now() - 1 * 86400000).toISOString();
  const mk = (n, created) => ({ number: n, title: 'bad', body: '', labels: [{ name: 'needs-format' }], created_at: created });
  const gh = fake(calls, { items: [mk(1, old), mk(2, fresh)] });
  await bot.sweep({ github: gh, context: { repo }, core });
  assert.deepStrictEqual(calls.map((c) => c[0]), ['comment', 'update']);
});

// --- PolyStrata's own forms: AMD split report and Model request (added with this fix)
const formBody = (fields) => Object.entries(fields).map(([k, v]) => `### ${k}\n\n${v}`).join('\n\n');

const amdSplitForm = (over = {}) => formBody({
  'Card model and count': '2x Radeon RX 7900 XTX 24 GB',
  'Architecture (the gfx name)': 'gfx1100',
  'ROCm / driver version': 'ROCm 7.0, Mesa 25',
  'Model and quantization': 'qwen36 35B-A3B UD-Q3_K_M',
  'The self-test line': 'AMD split self-test: PASS (2 cards, 24 GB each)',
  'What happened': 'Split engine prints garbage tokens after 800 tokens with --split-engine on.',
  'Speed, tok/s (the split engine, then the layer split with `--split-engine off` if you tried both)': '41 tok/s, 30 tok/s',
  'Anything else': '_No response_',
  ...over,
});

const modelRequestForm = (over = {}) => formBody({
  'Model': 'Acme-7B https://hf.co/acme/acme-7b',
  'GGUF': 'acme-7b-Q4_K_M.gguf on Hugging Face',
  'Does llama.cpp run it?': 'yes, llama.cpp b4000 runs it',
  'Total and active parameters': '7B total, 1B active',
  'Architecture': 'qwen2moe',
  'Why this model?': 'Fast on 8 GB cards and very popular.',
  ...over,
});

test('title prefix accepts [Model]', () => {
  assert.ok(c.hasAreaPrefix('[Model] Acme-7B'));
  assert.ok(!c.hasAreaPrefix('[Model]: Acme-7B'));
});

test('model request form passes against its own headings', () => {
  const r = c.checkIssue({ title: '[Model] Acme-7B', body: modelRequestForm(), labels: ['enhancement'] });
  assert.deepStrictEqual(r.missing, []);
  assert.strictEqual(r.kind, 'model_request');
});

test('AMD split report is checked against its own form, not the bug form', () => {
  const r = c.checkIssue({
    title: '[Engine] AMD split engine: 2x RX 7900 XTX',
    body: amdSplitForm(),
    labels: ['engine', 'amd-split-report'],
  });
  assert.deepStrictEqual(r.missing, []);
  assert.strictEqual(r.kind, 'amd_split');
});

test('AMD split report: a missing self-test line is named', () => {
  const r = c.checkIssue({
    title: '[Engine] AMD split engine: 2x RX 7900 XTX',
    body: amdSplitForm({ 'The self-test line': '_No response_' }),
    labels: ['engine', 'amd-split-report'],
  });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => m.includes('The self-test line')));
});

test('bot links point at this repository', () => {
  const m = c.intakeComment(false, ['a']);
  assert.ok(m.includes('simplexai-labs/PolyStrata'));
  assert.ok(!m.includes('Niko1221/Strata'));
});

test('PR Validation with ### Passed / Failed / Not run subheadings passes in intake and reopen', () => {
  const body = prBody({
    validation: [
      '### Passed',
      '`ctest -R decode`, commit abcdef1, RTX 4070, 12 of 12.',
      '',
      '### Failed',
      'None observed.',
      '',
      '### Not run',
      'HIP build (no AMD GPU on this host).',
    ].join('\n'),
  });
  for (const mode of ['intake', 'reopen']) {
    const r = c.checkPull({ title: '[Engine] fix stop', body, mode });
    assert.deepStrictEqual(r.missing, []);
    assert.ok(r.ok);
  }
  const sections = c.parseSections(body);
  const keys = Object.keys(sections);
  assert.ok(keys.indexOf('Validation') < keys.indexOf('Passed'));
  assert.ok(sections.Validation.includes('abcdef1'));
  assert.ok(!sections.Validation.includes('### Passed'));

  const noRev = prBody({
    validation: '### Passed\nRan the local decode check and all assertions succeeded.\n\n### Failed\nNone observed.\n\n### Not run\nHIP build.',
  });
  assert.ok(c.checkPull({ title: '[Engine] fix stop', body: noRev, mode: 'intake' }).ok);
  assert.ok(!c.checkPull({ title: '[Engine] fix stop', body: noRev, mode: 'reopen' }).ok);
});

test('PR nested L1-L4 Validation and Problem and result subheadings with #### depth pass', () => {
  const body = [
    '## Problem and result',
    '### Context',
    'Nested headings in pull request descriptions emptied the parent section.',
    '### Result',
    '#### Before',
    'Any heading reset the active section, leaving parent sections blank.',
    '#### After',
    'Nested subheading text stays attached to open ancestor sections.',
    '',
    '## Approach',
    'Track open sections on a heading-level stack.',
    '',
    '## Validation',
    '### L1 unit tests',
    '`node --test .github/scripts/item-check.test.js` passed all cases.',
    '### L2 kernel parity',
    'Checked on commit 9876543 with clean results.',
    '### L3 integration',
    'Settings register and dropped-path checks passed.',
    '### L4 stress',
    'Not applicable for pure CI script change.',
    '',
    '## Limits',
    'None.',
  ].join('\n');
  for (const mode of ['intake', 'reopen']) {
    const r = c.checkPull({ title: '[Other] preserve nested PR headings', body, mode });
    assert.deepStrictEqual(r.missing, []);
    assert.ok(r.ok);
  }
  const sections = c.parseSections(body);
  const keys = Object.keys(sections);
  assert.ok(keys.indexOf('Problem and result') < keys.indexOf('Result'));
  assert.ok(keys.indexOf('Validation') < keys.indexOf('L1 unit tests'));
  assert.ok(sections['Problem and result'].includes('Nested headings'));
  assert.ok(sections['Problem and result'].includes('Any heading reset'));
  assert.ok(sections['Problem and result'].includes('open ancestor sections'));
  assert.ok(sections.Validation.includes('9876543'));
  assert.ok(!sections.Validation.includes('### L1 unit tests'));
});

test('empty nested subheadings and HTML comments do not satisfy PR sections', () => {
  const body = [
    '## Problem and result',
    '<!-- What triggered this change. -->',
    '### Context and motivation with a long heading name',
    '<!-- fill in context -->',
    '### Result before and after with another long heading',
    '<!-- fill in result -->',
    '',
    '## Validation',
    '<!-- Exact commands and observed output. -->',
    '### Passed',
    '<!-- command, revision, result -->',
    '### Failed',
    '<!-- failure or none -->',
    '### Not run',
    '<!-- skipped checks -->',
  ].join('\n');
  const sections = c.parseSections(body);
  assert.strictEqual(sections['Problem and result'], '');
  assert.strictEqual(sections.Validation, '');

  const r = c.checkPull({ title: '[Other] empty nested template', body });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => m.includes('Problem and result')));
  assert.ok(r.missing.some((m) => m.includes('Validation')));
});

test('fenced code blocks containing # comments and ## headings do not split parent sections', () => {
  const prWithFence = [
    '## Problem and result',
    'Fixed parser truncation when fenced shell snippets contain hash comments or fake headings.',
    '',
    '## Validation',
    '```bash',
    '# comment inside backtick fence',
    '## fake heading inside backtick fence',
    'node --test .github/scripts/item-check.test.js',
    '```',
    '~~~sh',
    '# comment inside tilde fence',
    '### fake subheading inside tilde fence',
    '~~~~',
    '````markdown',
    '```',
    '## fake heading inside longer fence',
    '```',
    '````',
    'Inline ```ctest -R decode``` passed on commit deadbeef.',
    '',
    '## Limits',
    'None.',
  ].join('\n');
  for (const mode of ['intake', 'reopen']) {
    const r = c.checkPull({ title: '[Other] ignore headings in fenced code', body: prWithFence, mode });
    assert.deepStrictEqual(r.missing, []);
    assert.ok(r.ok);
  }
  const prSections = c.parseSections(prWithFence);
  assert.strictEqual(prSections['fake heading inside backtick fence'], undefined);
  assert.strictEqual(prSections['fake subheading inside tilde fence'], undefined);
  assert.strictEqual(prSections['fake heading inside longer fence'], undefined);
  assert.ok(prSections.Validation.includes('commit deadbeef'));
  assert.strictEqual(prSections.Limits, 'None.');

  const issueWithFence = bugForm({
    'What happened': [
      '```bash',
      '# comment',
      '## fake heading',
      'strata --version',
      '```',
      'Decode stops after two minutes with CUDA error 700.',
    ].join('\n'),
  });
  for (const mode of ['intake', 'reopen']) {
    const r = c.checkIssue({ title: '[Engine] decode stops', body: issueWithFence, labels: ['bug'], mode });
    assert.deepStrictEqual(r.missing, []);
    assert.strictEqual(r.kind, 'bug');
  }
  const issueSections = c.parseSections(issueWithFence);
  assert.strictEqual(issueSections['fake heading'], undefined);
  assert.ok(issueSections['What happened'].includes('CUDA error 700'));
  assert.strictEqual(issueSections['Reproduction status'], 'Reproduced locally');
});

test('issue forms compatibility: all forms pass and #### inside What happened preserves sibling fields', () => {
  const feature = '### Area\n\n[GUI]\n\n### What do you want to do?\n\nLet me pin a model to the top of the list on the page.';
  const question = '### Area\n\n[Other]\n\n### Your question\n\nHow do I move the model folder to another drive?';
  const cases = [
    [{ title: '[Engine] decode stops', body: bugForm(), labels: ['bug'] }, 'bug'],
    [{ title: '[GUI] pin models', body: feature }, 'feature'],
    [{ title: '[Other] model folder', body: question }, 'question'],
    [{ title: '[Engine] AMD split: 2x RX 7900 XTX', body: amdSplitForm(), labels: ['amd-split-report'] }, 'amd_split'],
    [{ title: '[Model] Acme-7B', body: modelRequestForm(), labels: ['enhancement'] }, 'model_request'],
  ];
  for (const [item, expectedKind] of cases) {
    const r = c.checkIssue(item);
    assert.deepStrictEqual(r.missing, []);
    assert.strictEqual(r.kind, expectedKind);
  }

  const nestedBug = bugForm({
    'What happened': [
      '#### Expected',
      'Decode continues until the stop token.',
      '',
      '#### Actual',
      'Decode stops after two minutes with "CUDA error 700".',
    ].join('\n'),
  });
  for (const mode of ['intake', 'reopen']) {
    const r = c.checkIssue({ title: '[Engine] decode stops', body: nestedBug, labels: ['bug'], mode });
    assert.deepStrictEqual(r.missing, []);
    assert.strictEqual(r.kind, 'bug');
  }
  const sections = c.parseSections(nestedBug);
  assert.ok(sections['What happened'].includes('Decode continues'));
  assert.ok(sections['What happened'].includes('CUDA error 700'));
  assert.ok(!sections['What happened'].includes('#### Expected'));
  assert.ok(!sections['What happened'].includes('Reproduced locally'));
  assert.strictEqual(sections['Reproduction status'], 'Reproduced locally');

  const missingSibling = bugForm({
    'What happened': '#### Details\nDecode stops after two minutes with "CUDA error 700".',
    'Reproduction status': '_No response_',
  });
  const r = c.checkIssue({ title: '[Engine] decode stops', body: missingSibling, labels: ['bug'] });
  assert.ok(!r.ok);
  assert.ok(r.missing.some((m) => m.includes('Reproduction status')));
});
