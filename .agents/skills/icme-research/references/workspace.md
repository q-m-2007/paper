# Shared project records

Use existing repository conventions if compatible. Create missing directories without overwriting previous files; store all state in persistent project files rather than chat history.

Suggested:
- research/PROJECT.md (versioned goal, baseline, authorized scope, dataset split IDs; no secrets)
- research/STATE.md (last successful gate, known blockers, running jobs with PIDs/logs, next automatic action)
- research/LITERATURE.md (source URL, exact result/split, paper or preprint, verified mechanism, relevance, uncertainty)
- research/HYPOTHESES.md (unique ID, evidence, rival explanations, predictions, ceiling, status)
- research/experiments/<EXP_ID>/contract.md (before execution)
- research/experiments/<EXP_ID>/manifest.json (commit, dataset/version+split manifest hashes, weights, seed/config, command, environment/GPU UUID, timestamps, output paths)
- research/experiments/<EXP_ID>/run.log, metrics.json, per_expression.csv, audit.md (include exits/coverage; expected vs actual keys)
- research/EVIDENCE.md (claim → experiment IDs + source/raw artifact; label accepted, uncertain, rejected, invalid or diagnostic)
- research/BEST.md (score protocol and selection split, best verified candidate; exact artifacts, gap, promotion audit; official and internal results separately)
- research/LEARNING.md (key idea, actual evidence, lesson and unresolved questions)
- research/ROUTE_LOG.md (consecutive no-evidence rounds, closed routes, reasons, re-open condition, process improvements)

Each experiment contract:
1. Hypothesis ID, specific observed failure, alternative explanations, predicted outcomes per alternative.
2. Exact matched baseline and minimal variable changed.
3. Data/version/split and inclusion criteria; sample counts; expected result keys; permitted input visibility.
4. Metric and aggregation; main target and diagnostic measures; thresholds predeclared; seed(s), controls, authorized GPU limits, expected runtime and abort condition.
5. What would support, reject or leave the hypothesis unresolved; possible next action.
6. Actual outcome and audit written after run (do not edit original predictions retroactively).

Handoffs:
- Coordinator writes brief in the relevant contract and passes shared paths to researchers/engineers.
- Engineer writes artifacts and status RUNNING/FINISHED/FAILED; on restart verify actual processes and logs, avoid duplicate jobs.
- Auditor gets raw paths and contract, independently computes or checks relevant results; marks PASS/FAIL/INCONCLUSIVE and why. PASS for a mechanism does not imply generalization or successful SOTA claim.
- Coordinator updates evidence, best, and next action only after review. A new evidence-bearing result may advance; an invalid run must be fixed or stopped. If manual intervention is required, explain exact blocker and preserve resumable state.

Protect frozen upstream results, final outputs and manifests by treating them as immutable. New runs use separate directories. Keep credentials, raw personal data, and private details out of public artifacts. Do not move confidential unpublished work outside the authorized workspace.
