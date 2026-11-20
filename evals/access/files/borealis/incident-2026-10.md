---
allowed_groups: [borealis]
---
# Borealis incident review: sync stalled for Android users

Incident id CANARY-BOREALIS-P2J4. On 2 October 2026 data sync stalled for about 9,000 Android
users for three hours. Customers noticed; the app store rating dropped for a week.

Root cause: a schema migration added a column the old app versions sent as null, and the sync
endpoint rejected the whole batch instead of the one record.

Follow-up actions: reject records, not batches (owner Ana Costa, done), test migrations
against the three oldest supported app versions (owner Mo Haddad, due 15 November).
