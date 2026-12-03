-- Support the recurring fleet credit-refusal report without scanning the calls table.
CREATE INDEX idx_calls_credit_refusal_ts_provider
ON calls(ts, provider)
WHERE error_kind = 'SommInsufficientCredit';
