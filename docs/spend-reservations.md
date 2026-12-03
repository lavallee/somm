# Scoped spend before dispatch

Use `somm.spend_reservation.SpendReservations` at a dispatcher that can
bound a transport's total USD charge before sending. Provision one SQLite
file per job on the dispatcher's side of the trust boundary. The job runner
should have access only to a request interface. Keep the database, transport
credentials, operator provisioning and reconciliation on the trusted side.

The trusted dispatcher binds a stable ID to one logical request and resolves
the counterparty and a worst-case charge, including any billable retries.
`dispatch(request_id, counterparty, maximum, send)` reserves the maximum
before invoking `send`. The transport receives the same ID, counterparty
and maximum and returns `Charge(reference, usd_micros)` once the charge is
authoritative. Use integer USD micros throughout. A matching replay returns
the recorded receipt. Changes to scope require a separate operator decision.
A replacement scope must account for the original job's pending and settled
spend before granting additional authority.

A transport failure leaves the reservation pending. Check the transport's
authoritative outcome before calling `reconcile`. A confirmed zero-charge
outcome releases capacity. Expiry blocks new dispatches and leaves pending
items available for reconciliation. If a transport exceeds its bound, the
ledger records the actual amount and refuses further admissions.

The existing daily workload budget remains available through Somm's usual
entry points. This API requires explicit integration with a transport that
can guarantee the quote as a hard bound. Routing, hidden retries and providers
without a hard charge bound need their own integration before enabling it.
