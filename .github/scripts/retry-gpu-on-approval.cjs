// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const WORKFLOW = 'kumo-core-gpu.yml';
const BOT = 'copy-pr-bot[bot]';

class ApprovalError extends Error {}

function isBot(user, login) {
  return user?.login === login && user.type === 'Bot';
}

async function retryGpu({ github, context, core }, options = {}) {
  const { payload, repo } = context;
  const original = payload.comment;
  if (!payload.issue?.pull_request || !original || payload.action !== 'created') return;
  const body = original.body.trim();
  if (!/^\/ok\s+to\s+test\b/.test(body)) return;

  const now = options.now || Date.now;
  const sleep = options.sleep || (ms => new Promise(resolve => setTimeout(resolve, ms)));
  const deadline = now() + (options.timeoutMs ?? 600000);
  const pollMs = options.pollMs ?? 10000;
  const number = payload.issue.number;
  const commentArgs = { ...repo, comment_id: original.id };
  const prArgs = { ...repo, pull_number: number };
  const mirror = `pull-request/${number}`;
  const reactions = () => github.paginate(github.rest.reactions.listForIssueComment, {
    ...commentArgs, per_page: 100,
  });
  const addReaction = content => github.rest.reactions.createForIssueComment({
    ...commentArgs, content,
  });
  let eyes;
  let acted = false;

  try {
    const existing = await reactions();
    if (existing.some(reaction => isBot(reaction.user, 'github-actions[bot]') &&
        ['rocket', '+1'].includes(reaction.content))) return;
    eyes = (await addReaction('eyes')).data.id;

    const command = body.match(/^\/ok to test(?: ([a-fA-F0-9]{40}))?$/);
    if (!command) throw new ApprovalError('Use `/ok to test` or `/ok to test <full 40-character SHA>` in a new comment.');
    const permission = (await github.rest.repos.getCollaboratorPermissionLevel({
      ...repo, username: original.user.login,
    })).data.permission;
    if (!['write', 'maintain', 'admin'].includes(permission)) {
      throw new ApprovalError('The commenter needs repository Write, Maintain, or Admin access. Ask a maintainer to post a new command.');
    }

    const initial = (await github.rest.pulls.get(prArgs)).data;
    const sha = command[1]?.toLowerCase() || initial.head.sha;
    const validatePr = pr => {
      if (pr.state !== 'open' || pr.draft) {
        throw new ApprovalError('The PR must be open and ready for review. Make it ready and post a new command.');
      }
      if (pr.head.sha !== sha) {
        throw new ApprovalError('The approved SHA is no longer the PR head. Review the current head and post a new command.');
      }
    };
    validatePr(initial);

    const validateCurrent = async () => {
      validatePr((await github.rest.pulls.get(prArgs)).data);
      const current = (await github.rest.issues.getComment(commentArgs)).data;
      if (current.body !== original.body || current.updated_at !== original.updated_at) {
        throw new ApprovalError('The approval command was edited. Post a new command so copy-pr-bot can approve that exact request.');
      }
    };
    const mirrorMatches = async () => {
      try {
        return (await github.rest.git.getRef({ ...repo, ref: `heads/${mirror}` })).data.object.sha === sha;
      } catch (error) {
        if (error.status === 404) return false;
        throw error;
      }
    };

    while (true) {
      await validateCurrent();
      const botReactions = (await reactions()).filter(reaction => isBot(reaction.user, BOT));
      if (botReactions.some(reaction => ['-1', 'confused'].includes(reaction.content))) {
        throw new ApprovalError('copy-pr-bot rejected the request. Resolve its reported problem and post a new command.');
      }
      if (botReactions.some(reaction => reaction.content === '+1') && await mirrorMatches()) break;
      if (now() >= deadline) {
        throw new ApprovalError('Timed out after 10 minutes waiting for copy-pr-bot approval and the matching mirror. Check copy-pr-bot and post a new command.');
      }
      await sleep(Math.min(pollMs, deadline - now()));
    }

    const runs = await github.paginate(github.rest.actions.listWorkflowRuns, {
      ...repo, workflow_id: WORKFLOW, head_sha: sha, branch: mirror, per_page: 100,
    });
    const matching = runs.filter(run => run.head_sha === sha && run.head_branch === mirror &&
      ['push', 'workflow_dispatch'].includes(run.event));
    const covered = matching.find(run =>
      (run.conclusion === 'success' || run.status !== 'completed'));
    await validateCurrent();
    if (!await mirrorMatches()) {
      throw new ApprovalError('The mirror moved after approval. Review the current PR head and post a new command.');
    }
    const latest = (await reactions()).filter(reaction => isBot(reaction.user, BOT));
    if (!latest.some(reaction => reaction.content === '+1') ||
        latest.some(reaction => ['-1', 'confused'].includes(reaction.content))) {
      throw new ApprovalError('copy-pr-bot approval changed. Resolve its reported problem and post a new command.');
    }
    if (covered) {
      await addReaction('+1');
      acted = true;
      core.info(`GPU CI already covers ${sha}: ${covered.html_url}`);
      return;
    }

    const previous = matching.filter(run => run.status === 'completed')
      .sort((a, b) => b.id - a.id)[0];
    let runId;
    if (previous) {
      // A rerun preserves the original run's SHA even if the mirror advances.
      await github.rest.actions.reRunWorkflow({ ...repo, run_id: previous.id });
      acted = true;
      runId = previous.id;
    } else {
      const response = await github.rest.actions.createWorkflowDispatch({
        ...repo, workflow_id: WORKFLOW, ref: mirror,
        return_run_details: true,
        headers: { 'X-GitHub-Api-Version': '2022-11-28' },
      });
      acted = true;
      runId = response.data?.workflow_run_id;
      if (!Number.isSafeInteger(runId) || runId <= 0) {
        // Never infer ownership from timing or cancel a possibly unrelated run.
        throw new ApprovalError(`GitHub did not identify the dispatched run. Inspect [Actions](https://github.com/${repo.owner}/${repo.repo}/actions/workflows/${WORKFLOW}?query=branch%3A${encodeURIComponent(mirror)}) to verify its SHA before retrying; no run was cancelled automatically.`);
      }
    }
    const verificationDeadline = now() + (options.verificationTimeoutMs ?? 60000);
    let started;
    while (!started) {
      try {
        started = (await github.rest.actions.getWorkflowRun({ ...repo, run_id: runId })).data;
      } catch (error) {
        if (error.status !== 404) throw error;
        if (now() >= verificationDeadline) {
          throw new ApprovalError(`Could not verify GPU run ${runId} within one minute. Inspect Actions to verify its SHA before retrying.`);
        }
        await sleep(Math.min(pollMs, verificationDeadline - now()));
      }
    }
    if (started.head_sha !== sha) {
      try {
        await github.rest.actions.cancelWorkflowRun({ ...repo, run_id: runId });
      } catch (error) {
        throw new ApprovalError(`GPU run ${runId} selected a different SHA and cancellation failed (HTTP ${error.status || 'unknown'}). Inspect Actions immediately and cancel it if still active, then post a new command for the current head.`);
      }
      throw new ApprovalError('The retry selected a different SHA; cancellation was requested. Review the current PR head and post a new command.');
    }
    await addReaction('rocket');
    core.info(`Started ${WORKFLOW} on ${mirror} for ${sha}: ${started.html_url}`);
  } catch (error) {
    const detail = error instanceof ApprovalError ? error.message
        : 'Unexpected GitHub API failure; inspect the handler run and post a new command.';
    const suffix = acted
      ? ' GPU CI was already requested or found; inspect Actions before retrying.'
      : '';
    // Do not include API response bodies, credentials, or untrusted input in replies.
    const runUrl = `${context.serverUrl || 'https://github.com'}/${repo.owner}/${repo.repo}/actions/runs/${context.runId}`;
    const source = `${context.serverUrl || 'https://github.com'}/${repo.owner}/${repo.repo}/pull/${number}#issuecomment-${original.id}`;
    const reason = error.status
      ? `GitHub API request failed (HTTP ${error.status}). Inspect the handler run and post a new command.`
      : detail;
    await github.rest.issues.createComment({
      ...repo, issue_number: number,
      body: `GPU retry could not complete for [this approval command](${source}). ${reason}${suffix}\n\n[Handler run](${runUrl}).`,
    });
    core.setFailed(reason);
  } finally {
    if (eyes !== undefined) {
      try {
        await github.rest.reactions.deleteForIssueComment({ ...commentArgs, reaction_id: eyes });
      } catch (error) {
        core.warning(`Could not remove processing reaction (HTTP ${error.status || 'unknown'}).`);
      }
    }
  }
}

module.exports = { retryGpu };
