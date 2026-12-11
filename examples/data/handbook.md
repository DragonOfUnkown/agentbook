# Northwind platform handbook

This handbook describes how the fictional Northwind platform team runs production. It exists
to give the book's retrieval code a realistic corpus.

## On-call

### Paging policy

The primary on-call engineer is paged for every SEV1 and SEV2 alert, at any hour. SEV3 alerts
open a ticket and wait for business hours. A page must be acknowledged within 5 minutes; after
10 minutes without acknowledgement it escalates to the secondary on-call engineer.

### Handover

Rotations change every Monday at 10:00 Europe/Rome. The outgoing engineer writes a handover
note listing open incidents, silenced alerts and risky deployments still in progress.

## Deployments

### Release windows

Production deployments run Monday to Thursday between 09:00 and 16:00. Friday deployments need
written approval from the engineering manager on duty. Nothing is deployed during a declared
incident.

### Rollbacks

Every deployment must be reversible with one command: `deploy rollback <service> --to <version>`.
A rollback is the default response when the error rate rises above 2% within 30 minutes of a
release; diagnosis happens afterwards.

## Incidents

### Severity levels

SEV1 is a customer-facing outage or data loss. SEV2 is degraded service for a subset of
customers. SEV3 has internal impact only.

### Postmortems

Every SEV1 and SEV2 incident gets a blameless postmortem within five working days. Each action
item has an owner and a due date, and the team reviews open items every week.

## Data retention

Application logs are kept for 30 days, audit logs for 400 days and traces for 14 days. Payment
card numbers never reach the logs: the log pipeline redacts them before storage.
