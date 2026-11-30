// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const assert = require('node:assert/strict');
const { test } = require('node:test');
const { retryGpu } = require('./retry-gpu-on-approval.cjs');

const SHA = 'a'.repeat(40);
const OTHER = 'b'.repeat(40);
const bot = login => ({ login, type: 'Bot' });
const approval = { user: bot('copy-pr-bot[bot]'), content: '+1' };

function fixture() {
  const calls = { dispatch: [], comments: [], added: [], removed: [], paginated: [], failed: [], rerun: [], cancel: [], getRun: [] };
  const state = {
    pr: { state: 'open', draft: false, head: { sha: SHA } },
    comment: { id: 12, body: '/ok to test', updated_at: '2026-11-30T12:00:00Z', user: { login: 'maintainer' } },
    reactions: [approval], runs: [], mirror: SHA, permission: 'write', tick: 0, startedSha: SHA,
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
      createWorkflowDispatch: async args => { calls.dispatch.push(args); return { data: { workflow_run_id: 77 } }; },
      reRunWorkflow: async args => { calls.rerun.push(args); },
      getWorkflowRun: async args => { calls.getRun.push(args); return { data: { id: args.run_id, head_sha: state.startedSha } }; },
      cancelWorkflowRun: async args => { calls.cancel.push(args); },
    },
  };
  const github = { rest, paginate: async (method, args) => method(args) };
  const core = { info() {}, warning() {}, setFailed: reason => calls.failed.push(reason) };
  const options = { now: () => state.tick, timeoutMs: 30, pollMs: 10, verificationTimeoutMs: 30,
    sleep: async ms => { state.tick += ms; await state.onSleep?.(); } };
  const run = () => retryGpu({ github, context, core }, options);
  return { state, calls, rest, context, run };
}

function rejected(f, text, dispatched = 0) {
  assert.equal(f.calls.dispatch.length, dispatched);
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
    assert.equal(f.calls.dispatch[0].inputs, undefined);
    assert.equal(f.calls.dispatch[0].return_run_details, true);
    assert.equal(f.calls.dispatch[0].headers['X-GitHub-Api-Version'], '2022-11-28');
    assert.deepEqual(f.calls.getRun.map(args => args.run_id), [77]);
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

test('reruns latest unsuccessful exact-SHA mirror run instead of dispatching', async () => {
  const f = fixture();
  const base = { head_sha: SHA, head_branch: 'pull-request/42', event: 'push', status: 'completed' };
  f.state.runs = [
    { ...base, id: 50, conclusion: 'failure' }, { ...base, id: 51, conclusion: 'action_required' },
    { ...base, id: 52, conclusion: 'cancelled' }, { ...base, id: 53, conclusion: 'skipped' },
    { ...base, conclusion: 'success', head_sha: OTHER },
    { ...base, conclusion: 'success', head_branch: 'main' },
    { ...base, conclusion: 'success', event: 'pull_request' },
  ];
  await f.run();
  assert.equal(f.calls.dispatch.length, 0);
  assert.deepEqual(f.calls.rerun.map(args => args.run_id), [53]);
  assert.deepEqual(f.calls.getRun.map(args => args.run_id), [53]);
  assert.deepEqual(f.calls.added, ['eyes', 'rocket']);
});

test('unrelated successful runs do not suppress dispatch', async () => {
  const f = fixture();
  const base = { id: 10, head_sha: SHA, head_branch: 'pull-request/42', event: 'push', status: 'completed', conclusion: 'success' };
  f.state.runs = [{ ...base, head_sha: OTHER }, { ...base, head_branch: 'main' }, { ...base, event: 'pull_request' }];
  await f.run();
  assert.equal(f.calls.dispatch.length, 1);
  assert.equal(f.calls.rerun.length, 0);
});

test('moved mirror during dispatch cancels only the exact returned run', async () => {
  const f = fixture();
  f.rest.actions.createWorkflowDispatch = async args => {
    f.calls.dispatch.push(args);
    f.state.mirror = OTHER;
    f.state.startedSha = OTHER;
    return { data: { workflow_run_id: 77 } };
  };
  await f.run();
  rejected(f, /different SHA; cancellation was requested/, 1);
  assert.deepEqual(f.calls.cancel.map(args => args.run_id), [77]);
  assert.deepEqual(f.calls.added, ['eyes']);
});

test('missing dispatch run ID reports uncertainty and never guesses or cancels', async () => {
  const f = fixture();
  f.rest.actions.createWorkflowDispatch = async args => { f.calls.dispatch.push(args); return { status: 204 }; };
  await f.run();
  rejected(f, /did not identify.*Inspect \[Actions\]/, 1);
  assert.deepEqual(f.calls.getRun, []);
  assert.deepEqual(f.calls.cancel, []);
});

test('polls exact run ID for eventual visibility, then acknowledges verified SHA', async () => {
  const f = fixture();
  let attempts = 0;
  f.rest.actions.getWorkflowRun = async args => {
    assert.equal(args.run_id, 77);
    if (++attempts < 3) throw Object.assign(new Error('not visible'), { status: 404 });
    return { data: { head_sha: SHA } };
  };
  await f.run();
  assert.equal(f.state.tick, 20);
  assert.deepEqual(f.calls.added, ['eyes', 'rocket']);
  assert.equal(f.calls.comments.length, 0);
});

test('verification timeout reports uncertainty without cancelling another run', async () => {
  const f = fixture();
  f.rest.actions.getWorkflowRun = async () => { throw Object.assign(new Error('missing'), { status: 404 }); };
  await f.run();
  rejected(f, /Could not verify GPU run 77/, 1);
  assert.equal(f.state.tick, 30);
  assert.deepEqual(f.calls.cancel, []);
});

test('wrong-SHA cancellation failure preserves mismatch warning', async () => {
  const f = fixture();
  f.state.startedSha = OTHER;
  f.rest.actions.cancelWorkflowRun = async args => {
    f.calls.cancel.push(args);
    throw Object.assign(new Error('secret'), { status: 409 });
  };
  await f.run();
  rejected(f, /different SHA and cancellation failed \(HTTP 409\)/, 1);
  assert.deepEqual(f.calls.cancel.map(args => args.run_id), [77]);
  assert.ok(!f.calls.comments[0].includes('secret'));
});

test('rerun API failure reports rejection without dispatch fallback', async () => {
  const f = fixture();
  f.state.runs = [{ id: 60, head_sha: SHA, head_branch: 'pull-request/42', event: 'push', status: 'completed', conclusion: 'failure' }];
  f.rest.actions.reRunWorkflow = async () => { throw Object.assign(new Error('denied'), { status: 403 }); };
  await f.run();
  rejected(f, /HTTP 403/);
});

test('rerun preserves approved SHA when mirror advances after preflight', async () => {
  const f = fixture();
  f.state.runs = [{ id: 60, head_sha: SHA, head_branch: 'pull-request/42', event: 'push', status: 'completed', conclusion: 'failure' }];
  f.rest.actions.reRunWorkflow = async args => {
    f.calls.rerun.push(args);
    f.state.pr.head.sha = OTHER;
    f.state.mirror = OTHER;
  };
  await f.run();
  assert.deepEqual(f.calls.rerun.map(args => args.run_id), [60]);
  assert.deepEqual(f.calls.getRun.map(args => args.run_id), [60]);
  assert.deepEqual(f.calls.added, ['eyes', 'rocket']);
  assert.deepEqual(f.calls.dispatch, []);
  assert.deepEqual(f.calls.cancel, []);
});

test('withdrawn bot approval prevents starting GPU work', async () => {
  const f = fixture();
  f.rest.actions.listWorkflowRuns = async () => { f.state.reactions = []; return []; };
  await f.run();
  rejected(f, /approval changed/);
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

test('dispatch errors report API rejection and clean up acknowledgement', async () => {
  for (const status of [422, 403]) {
    const f = fixture();
    f.rest.actions.createWorkflowDispatch = async () => { throw Object.assign(new Error('secret'), { status }); };
    await f.run(); rejected(f, /HTTP 422|HTTP 403/);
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
