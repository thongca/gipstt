# Sample Rate Compatibility (8k + 16k) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow GipSTT to accept `sample_rate` 8000 and 16000, and internally upsample 8k RTP audio to 16k for existing VAD/inference pipeline compatibility.

**Architecture:** Keep model/VAD pipeline at 16k. Accept per-session input sample rate via API, propagate it through session manager into RTP protocol, then resample incoming RTP chunks when input is 8k. Keep public endpoints and callback payload unchanged.

**Tech Stack:** FastAPI, Pydantic, NumPy, SciPy (`scipy.signal.resample_poly`), pytest

---

## File Structure

- Modify: `src/gipstt/api/schemas.py`
  - Expand `sample_rate` request validation from only 16k to `{8000, 16000}`.
- Modify: `src/gipstt/api/routes.py`
  - Pass `sample_rate` from request body into `SessionManager.create_session(...)`.
- Modify: `src/gipstt/session/manager.py`
  - Add `sample_rate` argument in `create_session`, forward to `RTPSession`.
- Modify: `src/gipstt/session/rtp_session.py`
  - Add per-session input sample rate state.
  - Add chunk resampling path for 8k input.
  - Replace hardcoded sample-rate literals in duration math with explicit constants/fields.
- Modify: `pyproject.toml`
  - Add `scipy` dependency if not already declared.
- Modify tests:
  - `tests/unit/test_api_schemas.py`
  - `tests/unit/test_session_manager.py`
  - `tests/unit/test_rtp_session.py`
  - `tests/integration/test_api_routes.py`
  - `tests/integration/test_session_lifecycle.py`
- Modify docs:
  - `docs/API.md`
  - `docs/API_AGENT_GUIDE.md`
  - `README.md`

---

### Task 1: API Schema Accepts 8000 and 16000

**Files:**
- Modify: `src/gipstt/api/schemas.py`
- Test: `tests/unit/test_api_schemas.py`

- [ ] **Step 1: Write failing schema test for 8000**

Add this test under `TestSessionStartRequest`:

```python
def test_valid_sample_rate_8000(self):
    """Test 8000Hz sample rate is accepted."""
    data = {
        "call_id": "test-call-8000",
        "speaker": "agent",
        "callback_url": "http://localhost:8080/callback",
        "sample_rate": 8000,
    }
    request = SessionStartRequest(**data)
    assert request.sample_rate == 8000
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/unit/test_api_schemas.py::TestSessionStartRequest::test_valid_sample_rate_8000 -q
```

Expected: FAIL due to `Literal[16000]` validation.

- [ ] **Step 3: Implement minimal schema change**

Update `SessionStartRequest` field:

```python
sample_rate: Literal[8000, 16000] = Field(..., description="Audio sample rate in Hz")
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
python -m pytest tests/unit/test_api_schemas.py::TestSessionStartRequest::test_valid_sample_rate_8000 -q
```

Expected: PASS.

- [ ] **Step 5: Run full schema tests**

Run:

```bash
python -m pytest tests/unit/test_api_schemas.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/gipstt/api/schemas.py tests/unit/test_api_schemas.py
git commit -m "feat(api): accept 8k and 16k session sample rates"
```

---

### Task 2: Thread Sample Rate Through API Route and Session Manager

**Files:**
- Modify: `src/gipstt/api/routes.py`
- Modify: `src/gipstt/session/manager.py`
- Test: `tests/integration/test_api_routes.py`
- Test: `tests/unit/test_session_manager.py`

- [ ] **Step 1: Write failing route test to assert sample_rate forwarding**

Add integration test in `tests/integration/test_api_routes.py`:

```python
def test_session_start_passes_sample_rate_to_manager(mock_app_state):
    from gipstt.api.routes import router
    from fastapi import FastAPI

    app = FastAPI()
    app.state.session_manager = mock_app_state.session_manager
    mock_app_state.session_manager.create_session = AsyncMock(return_value=40012)

    app.include_router(router)
    client = TestClient(app)

    payload = {
        "call_id": "test123",
        "speaker": "agent",
        "callback_url": "http://pbx:8767/transcript",
        "sample_rate": 8000,
    }
    response = client.post("/session/start", json=payload)

    assert response.status_code == 200
    mock_app_state.session_manager.create_session.assert_awaited_once_with(
        call_id="test123",
        speaker="agent",
        callback_url="http://pbx:8767/transcript",
        sample_rate=8000,
    )
```

- [ ] **Step 2: Run route test to verify it fails**

Run:

```bash
python -m pytest tests/integration/test_api_routes.py::test_session_start_passes_sample_rate_to_manager -q
```

Expected: FAIL because route does not pass `sample_rate`.

- [ ] **Step 3: Update route to pass sample_rate**

In `src/gipstt/api/routes.py`, update `create_session(...)` call:

```python
rtp_port = await session_manager.create_session(
    call_id=body.call_id,
    speaker=body.speaker,
    callback_url=str(body.callback_url),
    sample_rate=body.sample_rate,
)
```

- [ ] **Step 4: Add failing manager unit test for new argument forwarding**

In `tests/unit/test_session_manager.py`, update/create test:

```python
@pytest.mark.asyncio
async def test_create_session_passes_sample_rate_to_rtp_session():
    mock_port_pool = Mock()
    mock_port_pool.allocate.return_value = 40012
    mock_config = Mock(rtp=Mock(max_sessions=10))

    manager = SessionManager(
        port_pool=mock_port_pool,
        vad=Mock(),
        engine=Mock(),
        callback_client=AsyncMock(),
        executor=Mock(),
        config=mock_config,
    )

    with patch("gipstt.session.manager.RTPSession") as MockSession:
        session_obj = Mock()
        session_obj.start = AsyncMock()
        MockSession.return_value = session_obj

        await manager.create_session(
            call_id="test123",
            speaker="agent",
            callback_url="http://test",
            sample_rate=8000,
        )

        kwargs = MockSession.call_args.kwargs
        assert kwargs["sample_rate"] == 8000
```

- [ ] **Step 5: Run manager test to verify it fails**

Run:

```bash
python -m pytest tests/unit/test_session_manager.py::test_create_session_passes_sample_rate_to_rtp_session -q
```

Expected: FAIL due to missing function signature/forwarding.

- [ ] **Step 6: Update SessionManager signature and RTPSession construction**

In `src/gipstt/session/manager.py`:

```python
async def create_session(
    self,
    call_id: str,
    speaker: str,
    callback_url: str,
    sample_rate: int,
) -> int:
```

And in `RTPSession(...)` call add:

```python
sample_rate=sample_rate,
```

- [ ] **Step 7: Update existing tests that call create_session**

Adjust `tests/unit/test_session_manager.py` existing invocations to include `sample_rate=16000`.

- [ ] **Step 8: Run focused tests**

Run:

```bash
python -m pytest tests/integration/test_api_routes.py tests/unit/test_session_manager.py -q
```

Expected: PASS.

- [ ] **Step 9: Commit**

```bash
git add src/gipstt/api/routes.py src/gipstt/session/manager.py tests/integration/test_api_routes.py tests/unit/test_session_manager.py
git commit -m "feat(session): propagate request sample_rate into session creation"
```

---

### Task 3: Add 8k->16k Resampling in RTP Protocol

**Files:**
- Modify: `src/gipstt/session/rtp_session.py`
- Modify: `pyproject.toml` (if `scipy` missing)
- Test: `tests/unit/test_rtp_session.py`

- [ ] **Step 1: Write failing unit test for 8k resampling path**

Add test in `tests/unit/test_rtp_session.py`:

```python
def test_datagram_received_resamples_8k_to_16k(mock_vad, mock_engine, mock_callback_client, mock_config, event_loop):
    protocol = RTPProtocol(
        call_id="test123",
        speaker="agent",
        callback_url="http://test/webhook",
        sample_rate=8000,
        vad=mock_vad,
        engine=mock_engine,
        callback_client=mock_callback_client,
        loop=event_loop,
        executor=Mock(),
        config=mock_config,
    )

    header = struct.pack("!BBHII", 0b10000000, 0, 100, 1000, 12345)
    audio_samples = np.random.randint(-32768, 32767, 80, dtype=np.int16)  # 10ms at 8k
    packet = header + audio_samples.tobytes()

    protocol.datagram_received(packet, ("127.0.0.1", 5000))

    # After upsample x2, buffered duration should be ~10ms at 16k representation
    assert protocol.audio_buffer.duration_ms() > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/unit/test_rtp_session.py::test_datagram_received_resamples_8k_to_16k -q
```

Expected: FAIL due to constructor/signature mismatch (`sample_rate` not accepted).

- [ ] **Step 3: Add sample_rate to RTPProtocol and RTPSession constructors**

Update signatures in `src/gipstt/session/rtp_session.py`:

```python
class RTPProtocol(asyncio.DatagramProtocol):
    def __init__(..., sample_rate: int, ...):
        self.input_sample_rate = sample_rate
        self.target_sample_rate = 16000
```

And:

```python
class RTPSession:
    def __init__(..., sample_rate: int, ...):
        ...
        self.protocol = RTPProtocol(..., sample_rate=sample_rate, ...)
```

- [ ] **Step 4: Implement resampler helper**

In `src/gipstt/session/rtp_session.py`, add helper method:

```python
from scipy.signal import resample_poly

def _normalize_and_convert_chunk(self, payload: bytes) -> np.ndarray:
    audio_int16 = np.frombuffer(payload, dtype=np.int16)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0

    if self.input_sample_rate == self.target_sample_rate:
        return audio_float32

    if self.input_sample_rate == 8000 and self.target_sample_rate == 16000:
        return resample_poly(audio_float32, up=2, down=1).astype(np.float32)

    raise ValueError(f"Unsupported sample rate conversion: {self.input_sample_rate}->{self.target_sample_rate}")
```

Then replace direct conversion in `datagram_received` with this helper.

- [ ] **Step 5: Remove hardcoded 16000 duration math literals**

In `src/gipstt/session/rtp_session.py`, replace:

```python
duration_ms = (len(segment) / 16000) * 1000
```

With:

```python
duration_ms = (len(segment) / self.target_sample_rate) * 1000
```

And in `RTPSession.stop()` use protocol target rate consistently.

- [ ] **Step 6: Ensure AudioBuffer stays at target 16k**

Keep:

```python
self.audio_buffer = AudioBuffer(sample_rate=self.target_sample_rate)
```

So buffer/VAD/inference timing all align.

- [ ] **Step 7: Add scipy dependency if missing**

In `pyproject.toml`, ensure:

```toml
dependencies = [
    ...
    "scipy>=1.11.0",
]
```

- [ ] **Step 8: Run focused RTP tests**

Run:

```bash
python -m pytest tests/unit/test_rtp_session.py -q
```

Expected: PASS.

- [ ] **Step 9: Commit**

```bash
git add src/gipstt/session/rtp_session.py pyproject.toml tests/unit/test_rtp_session.py
git commit -m "feat(rtp): upsample 8k input to 16k for vad and inference"
```

---

### Task 4: Add 8k Integration Coverage

**Files:**
- Modify: `tests/integration/test_session_lifecycle.py`

- [ ] **Step 1: Write new integration test for 8k session start and RTP flow**

Add test:

```python
@pytest.mark.asyncio
async def test_session_lifecycle_with_8000_sample_rate(session_manager_components):
    app = FastAPI()
    app.state.session_manager = session_manager_components["session_manager"]
    app.state.port_pool = session_manager_components["port_pool"]
    app.state.engine = session_manager_components["engine"]
    app.state.config = session_manager_components["config"]
    app.include_router(router)

    with TestClient(app) as client:
        start = client.post(
            "/session/start",
            json={
                "call_id": "call_8k",
                "speaker": "agent",
                "callback_url": "http://localhost:8767/transcript",
                "sample_rate": 8000,
            },
        )
        assert start.status_code == 200
        port = start.json()["rtp_port"]

        audio = generate_sine_wave(frequency=440.0, duration_ms=400, sample_rate=8000)
        packets = generate_rtp_packets(audio, sample_rate=8000, samples_per_packet=160)

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for packet in packets:
                sock.sendto(packet, ("127.0.0.1", port))
            await asyncio.sleep(0.2)
        finally:
            sock.close()

        sessions = client.get("/sessions")
        assert sessions.status_code == 200
        assert len(sessions.json()["sessions"]) == 1

        stop = client.post("/session/stop", json={"call_id": "call_8k", "speaker": "agent"})
        assert stop.status_code == 200
```

- [ ] **Step 2: Run the new test (expect fail first if pipeline incomplete)**

Run:

```bash
python -m pytest tests/integration/test_session_lifecycle.py::test_session_lifecycle_with_8000_sample_rate -q
```

Expected before full implementation: FAIL; after Task 3 complete: PASS.

- [ ] **Step 3: Run full integration suite**

Run:

```bash
python -m pytest tests/integration/test_api_routes.py tests/integration/test_session_lifecycle.py -q
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add tests/integration/test_session_lifecycle.py
git commit -m "test(integration): cover 8k session and rtp lifecycle"
```

---

### Task 5: Documentation Updates for New Sample Rate Behavior

**Files:**
- Modify: `docs/API.md`
- Modify: `docs/API_AGENT_GUIDE.md`
- Modify: `README.md`

- [ ] **Step 1: Update API docs request schema examples**

In `docs/API.md`, change `sample_rate` description from only 16000 to:
- supported values: `8000` or `16000`
- note: 8000 is upsampled internally to 16000 for model pipeline

- [ ] **Step 2: Update agent guide behavior section**

In `docs/API_AGENT_GUIDE.md`, update machine contract and RTP notes:
- start accepts `8000` and `16000`
- explain internal conversion path for 8k

- [ ] **Step 3: Update README quick-start/config narrative**

In `README.md`, where `sample_rate` is shown in API usage:
- mention both supported values
- clarify 8k telephony compatibility

- [ ] **Step 4: Run markdown sanity check**

Run:

```bash
rg -n "only `16000`|only 16000|sample_rate" README.md docs/API.md docs/API_AGENT_GUIDE.md
```

Expected: No stale "only 16000" claims.

- [ ] **Step 5: Commit**

```bash
git add README.md docs/API.md docs/API_AGENT_GUIDE.md
git commit -m "docs: document 8k input support with internal 16k upsampling"
```

---

### Task 6: Final Verification and Release Sanity

**Files:**
- No new code files; verification only

- [ ] **Step 1: Run targeted unit + integration tests**

Run:

```bash
python -m pytest tests/unit/test_api_schemas.py tests/unit/test_session_manager.py tests/unit/test_rtp_session.py tests/integration/test_api_routes.py tests/integration/test_session_lifecycle.py -q
```

Expected: PASS.

- [ ] **Step 2: Run full test suite**

Run:

```bash
python -m pytest -q
```

Expected: PASS.

- [ ] **Step 3: Manual smoke check on running server**

Run:

```bash
curl -X POST http://localhost:18090/session/start ^
  -H "Content-Type: application/json" ^
  -d "{\"call_id\":\"smoke-8k\",\"speaker\":\"agent\",\"callback_url\":\"http://localhost:9000/webhook\",\"sample_rate\":8000}"
```

Then:

```bash
curl -X POST http://localhost:18090/session/stop ^
  -H "Content-Type: application/json" ^
  -d "{\"call_id\":\"smoke-8k\",\"speaker\":\"agent\"}"
```

Expected: both return `200`.

- [ ] **Step 4: Final commit if verification-only edits occurred**

If any test/doc cleanup was required in this task:

```bash
git add <adjusted-files>
git commit -m "chore: finalize sample-rate compatibility verification"
```

If no file changes, skip commit.

---

## Spec Coverage Check

- Accept 8k+16k at API level: Task 1
- Propagate per-session sample rate: Task 2
- Convert 8k->16k before VAD/inference: Task 3
- Preserve 16k behavior + add 8k integration coverage: Task 4
- Update docs for agent/dev usage: Task 5
- Validate regressions and smoke path: Task 6

No uncovered requirements from the approved spec.

## Placeholder Scan

No TBD/TODO placeholders remain. All steps include exact files, commands, and expected outcomes.

## Type/Signature Consistency

Planned signatures and field names are consistent:
- `sample_rate` field across schema, route, manager, session/protocol
- target inference sample rate remains 16000
- tests consistently call new manager signature
