# Incident Response Playbook

## Severity Levels
Severity 1 (SEV-1) covers full production outages, payment pipeline failures, or confirmed security breaches affecting more than 25 percent of active customers. SEV-1 incidents require paging the on-call lead within 5 minutes and opening a dedicated incident bridge immediately. Severity 2 (SEV-2) covers degraded performance, elevated error rates above 2 percent, or partial regional outages with an available workaround. Severity 3 (SEV-3) covers minor bugs or non-blocking UI regressions scheduled for normal triage within one business day.

## Escalation and Communication
The Incident Commander coordinates containment, assigns an operations lead and a communications lead, and posts status updates every 15 minutes during SEV-1 events. Customer-facing status page updates must be reviewed by support or engineering leadership before publishing. Post-incident notifications to enterprise customers must include root cause summary, impact window, and remediation timeline within 24 hours.

## Postmortem Requirements
Every SEV-1 and SEV-2 incident requires a blameless postmortem published within 48 hours of resolution. Each postmortem documents the detection timeline, root cause, contributing factors, what worked well, and concrete corrective action items with an owner and due date. Action items marked P0 must be completed before closing the incident ticket.
