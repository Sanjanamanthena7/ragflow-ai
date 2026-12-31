# LuminaFlow Platform: Technical Documentation

Version 2.8. This is a synthetic document created for demonstrating RAGFlow AI. LuminaFlow is a fictional product.

## 1. Architecture

LuminaFlow is a multi-tenant workflow automation platform. A request travels through four layers:

1. The API gateway terminates TLS, authenticates every request and applies rate limits.
2. The workflow engine stores workflow definitions and decides which step runs next.
3. The worker pool executes the steps. Workers are stateless and scale horizontally on Kubernetes.
4. The data layer uses PostgreSQL 15 for workflow definitions and run history, Redis 7 for queues and short-lived state, and S3-compatible object storage for files and large payloads.

All services run in Kubernetes clusters in two availability zones. Infrastructure is defined as code, and deployments use blue-green releases so that a faulty version can be rolled back within minutes.

## 2. REST API

### 2.1 Base URL and authentication

The REST API base URL is https://api.luminaflow.example/v2. Every request must include an API key in the Authorization header using the Bearer scheme, for example: Authorization: Bearer lf_live_xxxxxxxx. API keys are created in the admin console under Settings, then API Keys. Keys expire after 12 months and can be rotated at any time without downtime, because the old key stays valid for 24 hours after a new key is issued.

### 2.2 Rate limits

Rate limits depend on the plan. The Starter plan allows 120 requests per minute, the Standard plan allows 600 requests per minute and the Enterprise plan allows 3,000 requests per minute. When the limit is exceeded, the API returns HTTP status 429 and a Retry-After header that tells the client how many seconds to wait. Clients should retry with exponential backoff and must not retry immediately.

### 2.3 Pagination

List endpoints return at most 100 items per page. Use the cursor value from the next_cursor field of the response to request the following page. Offset-based pagination is not supported.

### 2.4 Idempotency

To make POST requests safe to retry, send an Idempotency-Key header with a unique value. The platform remembers the key and the response for 24 hours and returns the original response if the same key is sent again.

## 3. Webhooks

LuminaFlow can send an HTTP POST to a customer URL when a workflow run finishes or fails. Every webhook carries the header X-Lumina-Signature, which contains an HMAC-SHA256 signature of the raw request body computed with the webhook secret. Receivers must verify the signature before trusting the payload.

If the receiver does not answer with a 2xx status within 10 seconds, the delivery is retried 5 times with increasing delays: 1 minute, 5 minutes, 30 minutes, 2 hours and 12 hours. After the fifth failure the webhook is marked as failed and an alert is shown in the admin console.

## 4. Error Codes

| Code | Meaning | Recommended action |
| --- | --- | --- |
| E1001 | Invalid or expired API key | Create a new key in the admin console |
| E1002 | Missing required field | Check the request body against the schema |
| E2004 | Workflow run timed out after 15 minutes | Split the workflow into smaller steps or use the async step |
| E2010 | Connector authentication failed | Reconnect the application in the connector settings |
| E3001 | Payload larger than 10 MB | Upload the file to object storage and pass the link |
| E5003 | Temporary platform error | Retry with exponential backoff |

## 5. Deployment and Operations

### 5.1 Releases

Production releases are deployed on Tuesdays and Thursdays between 10:00 and 15:00 UTC. A release is first rolled out to 5 percent of traffic, then to 50 percent and finally to all traffic, with automatic rollback if the error rate rises above 1 percent. Emergency fixes may be deployed at any time with approval from the on-call engineering manager.

### 5.2 Backups and retention

The PostgreSQL database is backed up every day at 02:00 UTC, and backups are kept for 35 days. A restore test is performed every quarter. Workflow run history is kept for 13 months, and customers on the Enterprise plan can request a longer retention period.

### 5.3 Availability target

The service level objective for the Standard and Enterprise plans is an uptime of 99.95 percent per calendar month. Planned maintenance is announced at least 7 days in advance on the status page.

## 6. Incident Management

Incidents are classified by severity.

- SEV1: the platform is down or customer data is at risk. The on-call engineer responds within 15 minutes, and status updates are published every 30 minutes until resolution.
- SEV2: a major feature is degraded for many customers. Response within 1 hour, with updates every 2 hours.
- SEV3: a minor issue or a problem affecting a single customer. Response within 1 business day.

After every SEV1 or SEV2 incident, the incident commander publishes a blameless post-incident review within 5 business days. The review lists the timeline, the root cause and the follow-up actions with owners.

## 7. Security

All data is encrypted in transit with TLS 1.2 or higher and at rest with AES-256. Secrets are stored in a managed vault and are never written to logs. Customer data is isolated per tenant at the application and database level. Penetration tests are performed by an independent firm once a year, and the platform is certified for ISO 27001.

## 8. Troubleshooting

If a workflow is stuck in the Running state for more than 15 minutes, it will fail with error E2004. To investigate, open the run in the admin console and check the step timeline. A step that waits for a slow external application is the most common cause. Enable the async step type for operations that take longer than a few minutes.

If webhooks are not arriving, first confirm that the endpoint answers with a 2xx status within 10 seconds, then verify that the firewall allows requests from the LuminaFlow egress addresses listed in the admin console.
