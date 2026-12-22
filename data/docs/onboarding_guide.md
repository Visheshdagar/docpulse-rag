# Engineering Onboarding Guide

## Week One Setup
New engineers complete SSO activation, hardware security key enrollment, and repository access requests on day one. Local environments run through reproducible Docker Compose profiles with seeded synthetic datasets. Every new hire ships one low-risk documentation or bug-fix pull request before the end of week one to verify CI workflows and code review conventions.

## Code Review Standards
Pull requests should stay under 400 lines of changed code whenever possible, link a tracking issue, and explain trade-offs clearly in the description. At least one peer approval is required before merging, and critical paths such as billing, authentication, or migrations require two approvals including a code owner. Automated linters and formatting checks run prior to human review.

## Mentorship and First 30 Days
Each engineer is paired with an onboarding buddy for daily check-ins during the first two weeks. By day 30, new hires shadow an on-call rotation, present a brief architecture walkthrough of their team service, and own one scoped end-to-end feature from technical spec to canary launch.
