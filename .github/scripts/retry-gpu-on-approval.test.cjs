// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { spawnSync } = require('node:child_process');
const path = require('node:path');
const { test } = require('node:test');
const { retryGpu } = require('./retry-gpu-on-approval.cjs');

const SHA = 'a'.repeat(40);
const OTHER = 'b'.repeat(40);
const bot = login => ({ login, type: 'Bot' });
const approval = { user: bot('copy-pr-bot[bot]'), content: '+1' };

function fixture() {
  const calls = { dispatch: [], comments: [], added: [], removed: [], paginated: [], failed: [] };
  const state = {
    pr: { state: 'open', draft: false, head: { sha: SHA } },
    comment: { id: 12, body: '/ok to test', updated_at: '2026-11-30T12:00:00Z', user: { login: 'maintainer' } },
    reactions: [approval], runs: [], mirror: SHA, permission: 'write', tick: 0,
  };
  const context = {
    repo: { owner: 'NVIDIA', repo: 'kumo-engine' }, runId: 88,
    payload: { action: 'created', issue: { number: 42, pull_request: {} }, comment: { ...state.comment } },
  };
  const rest = {
    reactions: {
      listForIssueComment: async args => { calls.paginated.push(args); return state.reactions; },
      createForIssueComment: async args => { calls.added.push(args.content); return { data: { id: 123 } }; },
      deleteForIssueComment: async args => { calls.removed.push(args.reaction_id); },
    },
    repos: { getCollaboratorPermissionLevel: async () => ({ data: { permission: state.permission } }) },
    pulls: { get: async () => ({ data: state.pr }) },
    issues: {
      getComment: async () => ({ data: state.comment }),
      createComment: async args => { calls.comments.push(args.body); },
    },
    git: { getRef: async () => {
      if (state.mirror instanceof Error) throw state.mirror;
      return { data: { object: { sha: state.mirror } } };
    } },
    actions: {
      listWorkflowRuns: async args => { calls.paginated.push(args); return state.runs; },
      createWorkflowDispatch: async args => { calls.dispatch.push(args); },
    },
  };
  const github = { rest, paginate: async (method, args) => method(args) };
  const core = { info() {}, warning() {}, setFailed: reason => calls.failed.push(reason) };
  const options = { now: () => state.tick, timeoutMs: 30, pollMs: 10,
    sleep: async ms => { state.tick += ms; await state.onSleep?.(); } };
  const run = () => retryGpu({ github, context, core }, options);
  return { state, calls, rest, context, run };
}

function rejected(f, text) {
  assert.equal(f.calls.dispatch.length, 0);
  assert.equal(f.calls.comments.length, 1);
  assert.match(f.calls.comments[0], text);
  assert.match(f.calls.comments[0], /pull\/42#issuecomment-12/);
  assert.ok(f.calls.comments[0].includes('\n\n[Handler run]'));
  assert.equal(f.calls.failed.length, 1);
  assert.deepEqual(f.calls.removed, [123]);
}

test('bare and explicit commands dispatch exact approved SHA with transient acknowledgement', async () => {
  for (const command of ['/ok to test', `/ok to test ${SHA.toUpperCase()}`]) {
    const f = fixture();
    f.context.payload.comment.body = f.state.comment.body = command;
    await f.run();
    assert.equal(f.calls.dispatch.length, 1);
    assert.equal(f.calls.dispatch[0].ref, 'pull-request/42');
    assert.deepEqual(f.calls.dispatch[0].inputs, { expected_sha: SHA });
    assert.deepEqual(f.calls.added, ['eyes', 'rocket']);
    assert.deepEqual(f.calls.removed, [123]);
    assert.equal(f.calls.comments.length, 0);
    assert.ok(f.calls.paginated.every(args => args.per_page === 100));
  }
});

test('waits for bot approval and matching mirror; other thumbs-up identities cannot approve', async () => {
  const f = fixture();
  f.state.reactions = [
    { user: bot('github-actions[bot]'), content: '+1' },
    { user: { login: 'copy-pr-bot[bot]', type: 'User' }, content: '+1' },
  ];
  // An existing own +1 is terminal, so use another bot for the untrusted signal.
  f.state.reactions[0].user.login = 'other[bot]';
  f.state.mirror = OTHER;
  f.state.onSleep = () => {
    assert.equal(f.calls.dispatch.length, 0);
    if (f.state.tick === 10) f.state.reactions.push(approval);
    if (f.state.tick === 20) f.state.mirror = SHA;
  };
  await f.run();
  assert.equal(f.state.tick, 20);
  assert.equal(f.calls.dispatch.length, 1);
});

test('active and successful matching push/dispatch runs are acknowledged without duplicate dispatch', async () => {
  for (const run of [{ status: 'in_progress' }, { status: 'queued' }, { status: 'waiting' },
    { status: 'completed', conclusion: 'success' }]) {
    const f = fixture();
    f.state.runs = [{ ...run, head_sha: SHA, head_branch: 'pull-request/42', event: 'push' }];
    await f.run();
    assert.equal(f.calls.dispatch.length, 0);
    assert.deepEqual(f.calls.added, ['eyes', '+1']);
  }
});

test('failed/rejected runs and unrelated successes do not suppress a retry', async () => {
  const f = fixture();
  const base = { head_sha: SHA, head_branch: 'pull-request/42', event: 'push', status: 'completed' };
  f.state.runs = [
    { ...base, conclusion: 'failure' }, { ...base, conclusion: 'action_required' },
    { ...base, conclusion: 'cancelled' }, { ...base, conclusion: 'skipped' },
    { ...base, conclusion: 'success', head_sha: OTHER },
    { ...base, conclusion: 'success', head_branch: 'main' },
    { ...base, conclusion: 'success', event: 'pull_request' },
  ];
  await f.run();
  assert.equal(f.calls.dispatch.length, 1);
});

test('terminal own reactions make successful commands idempotent', async () => {
  for (const content of ['+1', 'rocket']) {
    const f = fixture();
    f.state.reactions.push({ user: bot('github-actions[bot]'), content });
    await f.run();
    assert.deepEqual(f.calls.added, []);
    assert.equal(f.calls.dispatch.length, 0);
  }
});

test('malformed, stale, unauthorized, closed and draft commands receive linked rejection', async () => {
  for (const [change, message] of [
    [f => { f.context.payload.comment.body = '/ok to test abc'; }, /40-character/],
    [f => { f.context.payload.comment.body = `/ok to test ${OTHER}`; }, /no longer/],
    [f => { f.state.permission = 'read'; }, /Write, Maintain, or Admin/],
    [f => { f.state.pr.state = 'closed'; }, /open and ready/],
    [f => { f.state.pr.draft = true; }, /open and ready/],
  ]) {
    const f = fixture(); change(f); await f.run(); rejected(f, message);
  }
});

test('edits, moved heads, and deleted comments abort approval waits', async () => {
  for (const [change, message] of [
    [f => { f.state.comment.body += ' edited'; }, /edited/],
    [f => { f.state.comment.updated_at = 'later'; }, /edited/],
    [f => { f.state.pr.head.sha = OTHER; }, /no longer/],
    [f => { f.rest.issues.getComment = async () => { throw Object.assign(new Error('secret'), { status: 404 }); }; }, /HTTP 404/],
  ]) {
    const f = fixture(); f.state.reactions = [];
    f.state.onSleep = () => change(f);
    await f.run(); rejected(f, message);
    assert.ok(!f.calls.comments[0].includes('secret'));
  }
});

test('missing mirror and absent approval time out; bot rejection fails immediately', async () => {
  for (const [change, message] of [
    [f => { f.state.reactions = []; }, /Timed out/],
    [f => { f.state.mirror = Object.assign(new Error('missing'), { status: 404 }); }, /Timed out/],
    [f => { f.state.reactions = [{ ...approval, content: '-1' }]; }, /copy-pr-bot rejected/],
  ]) {
    const f = fixture(); change(f); await f.run(); rejected(f, message);
  }
});

test('rechecks head and mirror after run discovery', async () => {
  for (const target of ['head', 'mirror']) {
    const f = fixture();
    f.rest.actions.listWorkflowRuns = async () => {
      if (target === 'head') f.state.pr.head.sha = OTHER;
      else f.state.mirror = OTHER;
      return [];
    };
    await f.run(); rejected(f, /no longer|mirror moved/);
  }
});

test('dispatch errors explain rollout requirements and clean up acknowledgement', async () => {
  for (const status of [422, 403]) {
    const f = fixture();
    f.rest.actions.createWorkflowDispatch = async () => { throw Object.assign(new Error('secret'), { status }); };
    await f.run(); rejected(f, status === 422 ? /Update the PR from main/ : /HTTP 403/);
    assert.ok(!f.calls.comments[0].includes('secret'));
  }
});

test('ordinary comments and issue comments are ignored', async () => {
  for (const change of [f => { f.context.payload.comment.body = 'hello'; },
    f => { delete f.context.payload.issue.pull_request; }]) {
    const f = fixture(); change(f); await f.run();
    assert.deepEqual(f.calls.added, []);
    assert.equal(f.calls.comments.length, 0);
  }
});

test('dispatch guard blocks moved or malformed SHA before build and required check', () => {
  const workflow = readFileSync(path.join(__dirname, '../workflows/kumo-core-gpu.yml'), 'utf8');
  assert.match(workflow, /workflow_dispatch:\n\s+inputs:\n\s+expected_sha:/);
  assert.match(workflow, /needs: \[changes, dispatch-guard\]/);
  assert.match(workflow, /needs\.dispatch-guard\.result == 'success' \|\| needs\.dispatch-guard\.result == 'skipped'/);
  assert.match(workflow, /needs: \[changes, dispatch-guard, diskgraph-wheel, gpu\]/);
  assert.match(workflow, /GUARD_RESULT: \$\{\{ needs\.dispatch-guard\.result \}\}/);
  const guard = workflow.match(/name: Require the approved commit[\s\S]*?run: \|\n([\s\S]*?)(?=\n  changes:)/)[1]
    .split('\n').map(line => line.replace(/^          /, '')).join('\n');
  for (const [expected, sha, status] of [[SHA, SHA, 0], [SHA.toUpperCase(), SHA, 0],
    [SHA, OTHER, 1], ['bad', SHA, 1]]) {
    const result = spawnSync('bash', ['-c', guard], {
      env: { ...process.env, EXPECTED_SHA: expected, GITHUB_SHA: sha }, encoding: 'utf8',
    });
    assert.equal(result.status, status, result.stdout + result.stderr);
  }
  const required = workflow.match(/name: Require an exemption or successful GPU tests[\s\S]*?run: \|\n([\s\S]*)$/)[1]
    .split('\n').map(line => line.replace(/^          /, '')).join('\n');
  for (const [expected, guardResult, status] of [[SHA, 'success', 0], [SHA, 'failure', 1],
    [SHA, 'skipped', 1], ['', 'skipped', 0]]) {
    const result = spawnSync('bash', ['-c', required], {
      env: { ...process.env, EVENT_NAME: 'workflow_dispatch', EXPECTED_SHA: expected,
        GUARD_RESULT: guardResult, WHEEL_RESULT: 'success', GPU_RESULT: 'success' },
      encoding: 'utf8',
    });
    assert.equal(result.status, status, result.stdout + result.stderr);
  }
});
