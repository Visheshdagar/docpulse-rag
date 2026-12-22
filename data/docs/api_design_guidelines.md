# API Design Guidelines

## Versioning and Endpoints
All public REST endpoints must be prefixed with a major version such as /v1/ or /v2/. Resource paths use lowercase plural nouns separated by hyphens, for example /v1/webhook-subscriptions. Breaking changes such as removing a field, renaming a JSON property, or altering status codes require a new major version with a minimum 90-day deprecation notice in response headers.

## Idempotency and Pagination
Mutating endpoints that create financial records, trigger notifications, or enqueue background jobs must support the Idempotency-Key HTTP header. Repeated requests with the same key inside a 24-hour window return the cached response without executing side effects twice. Collection endpoints use cursor-based pagination with default limit 25 and maximum limit 100, returning next_cursor when additional pages exist.

## Error Contract and Rate Limits
Error responses return JSON containing code, message, request_id, and optional details. Clients exceeding their tier rate limit receive HTTP 429 Too Many Requests along with Retry-After and X-RateLimit-Remaining headers. Avoid returning stack traces or internal SQL errors in any external API response.
