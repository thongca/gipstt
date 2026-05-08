import pytest
import httpx
from gipstt.callback.client import CallbackClient, CallbackPayload


@pytest.mark.asyncio
async def test_successful_callback(httpx_mock):
    """Callback succeeds on first attempt with 200 OK"""
    httpx_mock.add_response(status_code=200)

    client = CallbackClient(
        callback_url="https://pbx.example.com/webhook",
        timeout_seconds=2.0,
        retries=1
    )

    payload = CallbackPayload(
        call_id="call-123",
        speaker="caller",
        text="xin chào",
        start_ms=1000,
        end_ms=2500,
        confidence=0.95
    )

    success = await client.send(payload)
    assert success is True


@pytest.mark.asyncio
async def test_retry_on_timeout(httpx_mock):
    """Callback retries on timeout and succeeds on second attempt"""
    # First attempt: timeout
    httpx_mock.add_exception(httpx.TimeoutException("Request timeout"))
    # Second attempt: success
    httpx_mock.add_response(status_code=200)

    client = CallbackClient(
        callback_url="https://pbx.example.com/webhook",
        timeout_seconds=2.0,
        retries=2
    )

    payload = CallbackPayload(
        call_id="call-456",
        speaker="agent",
        text="tôi có thể giúp gì",
        start_ms=3000,
        end_ms=5000,
        confidence=0.88
    )

    success = await client.send(payload)
    assert success is True


@pytest.mark.asyncio
async def test_retry_on_5xx_error(httpx_mock):
    """Callback retries on 5xx server error"""
    # First attempt: 503 Service Unavailable
    httpx_mock.add_response(status_code=503)
    # Second attempt: success
    httpx_mock.add_response(status_code=200)

    client = CallbackClient(
        callback_url="https://pbx.example.com/webhook",
        timeout_seconds=2.0,
        retries=2
    )

    payload = CallbackPayload(
        call_id="call-789",
        speaker="caller",
        text="cảm ơn",
        start_ms=6000,
        end_ms=7000,
        confidence=0.92
    )

    success = await client.send(payload)
    assert success is True


@pytest.mark.asyncio
async def test_no_retry_on_4xx_error(httpx_mock):
    """Callback does not retry on 4xx client error (except 408, 429)"""
    # 404 Not Found - should not retry
    httpx_mock.add_response(status_code=404)

    client = CallbackClient(
        callback_url="https://pbx.example.com/webhook",
        timeout_seconds=2.0,
        retries=2
    )

    payload = CallbackPayload(
        call_id="call-404",
        speaker="caller",
        text="test",
        start_ms=1000,
        end_ms=2000,
        confidence=0.85
    )

    success = await client.send(payload)
    assert success is False
    # Verify only one request was made (no retries)
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
async def test_retry_on_429_and_408(httpx_mock):
    """Callback retries on 429 Too Many Requests and 408 Request Timeout"""
    # First attempt: 429 Too Many Requests
    httpx_mock.add_response(status_code=429)
    # Second attempt: 408 Request Timeout
    httpx_mock.add_response(status_code=408)
    # Third attempt: success
    httpx_mock.add_response(status_code=200)

    client = CallbackClient(
        callback_url="https://pbx.example.com/webhook",
        timeout_seconds=2.0,
        retries=3
    )

    payload = CallbackPayload(
        call_id="call-429",
        speaker="agent",
        text="vui lòng đợi",
        start_ms=2000,
        end_ms=3500,
        confidence=0.90
    )

    success = await client.send(payload)
    assert success is True
    assert len(httpx_mock.get_requests()) == 3


@pytest.mark.asyncio
async def test_hmac_signature_when_secret_provided(httpx_mock):
    """Callback includes HMAC-SHA256 signature when signing_secret is configured"""
    import hmac
    import hashlib

    httpx_mock.add_response(status_code=200)

    signing_secret = "my-secret-key"
    client = CallbackClient(
        callback_url="https://pbx.example.com/webhook",
        timeout_seconds=2.0,
        retries=1,
        signing_secret=signing_secret
    )

    payload = CallbackPayload(
        call_id="call-signed",
        speaker="caller",
        text="xin chào",
        start_ms=1000,
        end_ms=2000,
        confidence=0.95
    )

    success = await client.send(payload)
    assert success is True

    # Verify signature header was sent
    requests = httpx_mock.get_requests()
    assert len(requests) == 1

    request = requests[0]
    assert "X-Signature" in request.headers

    # Verify signature is correct
    body = request.content
    expected_signature = hmac.new(
        signing_secret.encode(),
        body,
        hashlib.sha256
    ).hexdigest()

    assert request.headers["X-Signature"] == expected_signature
