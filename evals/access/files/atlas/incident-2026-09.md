---
allowed_groups: [atlas]
---
# Atlas incident review: invoices sent twice

Incident id CANARY-ATLAS-P9T3. On 14 September 2026 about 1,200 customers received their
monthly invoice twice. Customers noticed; support took 340 tickets.

Root cause: a retry in the billing export job resent invoices whose first send had succeeded
but whose acknowledgement timed out. The job had no idempotency key.

Follow-up actions: add an idempotency key per invoice (owner Sam Rivera, done), alert on
duplicate sends (owner Lee Park, due 30 October).
