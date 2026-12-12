# Offline ingest and Twilio webhooks

These functions return the frozen `Conversation`/`Turn` contracts; they are not HTTP
endpoints and perform no downloads. They require `twilio` (official local signature
validation) and `opentelemetry-api` (traces), included in the base dependencies.
`uv sync` is enough to use these normalizers and run their tests; the `ml` group is not
required.

## Chat JSON

`normalize_chat(json_string)` accepts this schema; unknown fields are rejected:

```json
{
  "id": "synthetic-chat-001",
  "started_at": "2026-01-01T12:00:00Z",
  "language": "en",
  "messages": [
    {"speaker": "customer", "text": "I need help with the test order."},
    {"speaker": "agent", "text": "I am checking the test order."}
  ],
  "metadata": {"source": "synthetic"}
}
```

`id`, a timezone-aware `started_at`, and at least one message are required. `language`
is optional (default `en`), as is `metadata` (`dict[str, str]`, empty by default).
`speaker` accepts `customer`, `agent`, `bot`, and `unknown`; the text must be non-empty.
A validated `ChatPayload` is also accepted. Message order and metadata are preserved;
indices are generated from zero. The result is NOT redacted.

## Twilio

Build a `TwilioWebhook(url=..., params=..., signature=...)` with the exact external URL,
all original form-urlencoded POST fields, and the `X-Twilio-Signature` header.
Pass it to `normalize_twilio_sms` or `normalize_twilio_recording`. Both functions
unconditionally call `validate_twilio_webhook`: there is no flag to bypass the signature.
The helper uses `Settings.twilio_auth_token`; without a token or valid signature it
raises `ConvIntelError`. If `twilio_account_sid` is configured, that account is also
required.

The future T12 endpoint must reconstruct the URL using trusted proxy configuration,
not arbitrary forwarded headers; it must reject duplicate form keys before converting
them to `dict[str, str]`. Do not discard unknown fields before validating: Twilio may
add fields and all of them participate in the signature. JSON webhooks with `bodySHA256`
are not accepted in this helper. Validation does not provide deduplication/replay
protection; T12 must use `MessageSid` or `RecordingSid` as an idempotency key.

- Inbound SMS: requires `MessageSid` and `Body`, produces a `customer` turn,
  `channel=sms`. Does not normalize textless MMS or WhatsApp. Does not retain phone
  numbers in metadata.
- Completed recording: requires `CallSid`, `RecordingSid`, HTTPS `RecordingUrl` without
  credentials, `RecordingStatus=completed`, finite non-negative duration, and
  `RecordingChannels` 1 or 2. Returns `channel=voice`, with no turns, with `audio_uri`
  and recording metadata. Does not download `RecordingUrl`: the future adapter must
  download it with authentication, allowed destinations, and size limits, and pass a
  local path to the transcriber.
- `started_at` can be provided explicitly. If missing, it is the UTC time of receipt,
  not a claim about the original call time. `From`/`To` are not persisted.

Validation errors do not include the original payload. `ingest.*` spans only record IDs
and statuses, never text, phone numbers, URLs, or exception events. The caller must not
log the full `Conversation` object before T02 PII redaction. Stereo role assignment is
configurable in the transcriber: it depends on the actual call direction and cannot be
inferred from `RecordingChannels`.
