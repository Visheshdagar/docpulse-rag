# SLA and Observability Standards

## Service Level Objectives
Core read APIs target 99.95 percent monthly availability with p95 latency under 250 milliseconds and p99 latency under 600 milliseconds. Asynchronous job processing pipelines guarantee at-least-once delivery with 99.9 percent of jobs completing within 60 seconds of enqueue time. Error budgets reset monthly; exhausting more than 50 percent in two weeks pauses non-critical feature launches in favor of reliability work.

## Logging and Distributed Tracing
Services emit structured JSON logs containing timestamp, severity, service_name, request_id, and trace_id. Every inbound HTTP request propagates OpenTelemetry trace context across downstream RPCs and background queues. High-cardinality fields such as user emails or raw SQL payloads must not be used as Prometheus metric labels.

## Alerting Hygiene
Alerts must be actionable and linked directly to a runbook section. Page on-call engineers only for customer-impacting symptom alerts such as burn-rate spikes or elevated 5xx rates, while routing resource saturation warnings like 75 percent disk usage to Slack during business hours.
