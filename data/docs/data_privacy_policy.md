# Data Privacy and Retention Policy

## Personally Identifiable Information Handling
Customer emails, phone numbers, billing addresses, and IP addresses are classified as sensitive PII. Production PII must never be copied to local developer laptops, test fixtures, or public pull requests. All data at rest uses AES-256 encryption and all network traffic uses TLS 1.3. Access to production databases requires least-privilege IAM roles and time-bound approval.

## Retention Schedules
Raw application access logs are retained for 30 days in hot storage and 180 days in encrypted cold archive. Audit logs covering authentication, billing mutations, and permission changes are retained for 7 years to satisfy compliance reviews. Soft-deleted user accounts are permanently purged 30 days after deletion request confirmation unless placed on legal hold.

## Data Subject Requests
Deletion and export requests under GDPR or DPDP regulations must be acknowledged within 48 hours and fulfilled within 30 calendar days. Automated deletion jobs cascade across primary databases, analytics warehouses, and vector search indexes, recording a cryptographic completion receipt for compliance audits.
