# GipSTT Sample Rate Compatibility Design (8k + 16k)

Date: 2026-05-10  
Status: Draft for review

## 1. Goal

Allow Asterisk streams at `8000 Hz` while keeping current GipSTT inference pipeline at `16000 Hz`.

Success criteria:
- `POST /session/start` accepts `sample_rate` in `{8000, 16000}`
- No regression for existing `16000` callers
- `8000` sessions are transcribed via internal upsampling (`8k -> 16k`)
- Health/session endpoints and callback contract remain stable

## 2. Scope

In scope:
- API validation update for `sample_rate`
- Per-session sample rate propagation
- RTP pipeline resampling for `8000`
- Add resampling dependency if required by project packaging
- Unit/integration test updates
- API docs updates

Out of scope:
- Changing core model sample rate (model remains 16k)
- New endpoint versioning
- Major callback payload changes

## 3. Current State (Code Reality)

Current code assumes 16k end-to-end:
- API schema forces `Literal[16000]`
- `AudioBuffer` is instantiated with `sample_rate=16000`
- Segment duration uses hardcoded `16000`
- VAD requires 512-sample windows at 16k
- Engine `accept_waveform` is called with engine sample rate (16k)

Implication: 8k RTP can be accepted at socket level but timing/VAD/inference behavior is wrong unless converted.

## 4. Proposed Architecture

### 4.1 Contract

`SessionStartRequest.sample_rate` becomes:
- `Literal[8000, 16000]`

Behavior:
- If session rate is `16000`: process unchanged
- If session rate is `8000`: upsample each RTP chunk to 16k before feeding VAD and buffer

### 4.2 Data Flow

For each RTP packet:
1. Parse RTP payload as `int16`
2. Normalize to float32 `[-1, 1]`
3. If session sample rate is 8k: upsample to 16k
4. Feed converted chunk to `AudioBuffer` and VAD windows
5. Segment assembled at 16k
6. Inference unchanged (engine stays 16k)

### 4.3 Resampling Method

Use `scipy.signal.resample_poly`:
- Better quality and deterministic behavior
- Handles non-integer boundaries robustly
- For 8k -> 16k, ratio is simple (`up=2`, `down=1`)

If `scipy` is not already a declared dependency, add it to project packaging so runtime and tests match.

Chunk continuity:
- Because RTP packets are discrete, avoid per-packet discontinuity artifacts by preserving small carry state if needed.
- For first iteration, apply per-chunk polyphase resample; evaluate with tests and sample audio.

### 4.4 Session-Level Rate Ownership

Store `sample_rate` in session/protocol instance.

Places to update:
- `SessionManager.create_session(...)` accepts `sample_rate`
- `RTPSession` and `RTPProtocol` constructors include `sample_rate`
- `AudioBuffer(sample_rate=16000)` remains 16k after conversion
- Duration math in protocol should use output rate (16k), not hardcoded literal

## 5. Error Handling

Validation:
- `422` for unsupported sample rates (values outside 8000/16000)

Runtime:
- Resample failure logs error and drops packet (do not crash session loop)
- Existing exception safety in `datagram_received` remains

## 6. Testing Strategy

### 6.1 Unit Tests

Update/add tests for:
- API schema accepts 8000 and 16000
- RTP protocol with sample_rate=8000 runs conversion path
- Duration calculations remain correct after conversion

### 6.2 Integration Tests

Session lifecycle tests:
- Start session with `sample_rate=8000`
- Send synthetic RTP at 8k
- Verify callback path is still reachable and no crash

### 6.3 Regression Tests

Keep existing 16k tests unchanged as control group.

## 7. Documentation Changes

Update:
- `docs/API.md`
- `docs/API_AGENT_GUIDE.md`
- `README.md` API examples where sample rate is shown

Doc notes:
- Clarify model still runs at 16k internally
- Clarify 8k input is upsampled by server

## 8. Trade-offs

Pros:
- Works with standard Asterisk 8k telephony streams
- Backward compatible for current 16k clients
- No PBX-side transcoding requirement

Cons:
- Slight CPU overhead for resampling
- 8k source quality remains lower than true 16k capture
- Additional code path to maintain/test

## 9. Rollout Plan

1. Implement schema + session rate propagation
2. Implement resampling in RTP ingest path
3. Update tests
4. Update docs
5. Run full suite and one real WAV/RTP smoke test

## 10. Open Risk Notes

- Existing known issue in engine API compatibility (`stream.input_finished()` with sherpa_onnx 1.13.0) is separate and should be patched in same release window to avoid runtime failure masking sample-rate work.
- Callback URL routing bug (fixed placeholder URL usage) is separate but impacts real end-to-end verification.

## 11. Implementation Boundary

No redesign of model stack. No change to webhook schema. No change to public endpoint paths.

This change is limited to input compatibility and ingestion pipeline correctness.
