# Production Deployment Runbook

## Pre-Release Checklist
Before merging a release candidate to main, all continuous integration checks must pass, including unit tests, integration tests, container vulnerability scans, and database migration dry runs. Schema migrations must follow the expand-and-contract pattern so that application rollbacks remain backwards compatible. Feature flags protect high-risk user-facing changes until canary validation succeeds.

## Canary Rollout Strategy
Production deployments follow a progressive canary rollout: 5 percent of traffic for 10 minutes, 25 percent for 15 minutes, and 100 percent once health metrics stay green. Automated rollback triggers immediately if HTTP 5xx error rates exceed 1 percent, p99 latency exceeds 800 milliseconds, or pod crash loops occur twice within five minutes.

## Rollback Procedure
When a deployment degrades service, trigger rollback from the release dashboard or run the revert workflow targeting the previous immutable container digest. Never force-push hotfixes directly to production branches. Confirm queue lag and database connection pool saturation normalize before marking the rollout closed.
