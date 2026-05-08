import hmac
import hashlib
import json
from dataclasses import dataclass, asdict
from typing import Optional
import httpx
import asyncio


@dataclass
class CallbackPayload:
    """Payload for transcript callback to PBX webhook"""
    call_id: str
    speaker: str
    text: str
    start_ms: int
    end_ms: int
    confidence: float


class CallbackClient:
    """Async HTTP client for sending transcripts to PBX webhook with retry logic"""

    def __init__(
        self,
        callback_url: str,
        timeout_seconds: float = 2.0,
        retries: int = 1,
        signing_secret: Optional[str] = None
    ):
        """
        Initialize callback client.

        Args:
            callback_url: PBX webhook URL
            timeout_seconds: Request timeout in seconds
            retries: Number of retry attempts (0 = no retries)
            signing_secret: Optional secret for HMAC-SHA256 signature
        """
        self.callback_url = callback_url
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.signing_secret = signing_secret
        self._client: Optional[httpx.AsyncClient] = None

    async def send(self, payload: CallbackPayload) -> bool:
        """
        Send transcript payload to webhook with retry logic.

        Retries on:
        - Timeout exceptions
        - 5xx server errors
        - 429 Too Many Requests
        - 408 Request Timeout

        Does not retry on:
        - 4xx client errors (except 408, 429)
        - 2xx success responses

        Args:
            payload: Transcript data to send

        Returns:
            True if successful (2xx response), False otherwise
        """
        # Serialize payload to JSON
        body = json.dumps(asdict(payload)).encode('utf-8')

        # Prepare headers
        headers = {
            "Content-Type": "application/json"
        }

        # Add HMAC signature if signing_secret is configured
        if self.signing_secret:
            signature = hmac.new(
                self.signing_secret.encode(),
                body,
                hashlib.sha256
            ).hexdigest()
            headers["X-Signature"] = signature

        # Attempt request with retries
        for attempt in range(self.retries + 1):
            try:
                # Use injected client for testing, or create new one
                if self._client is not None:
                    client = self._client
                    response = await client.post(
                        self.callback_url,
                        content=body,
                        headers=headers,
                        timeout=self.timeout_seconds
                    )
                else:
                    async with httpx.AsyncClient() as client:
                        response = await client.post(
                            self.callback_url,
                            content=body,
                            headers=headers,
                            timeout=self.timeout_seconds
                        )

                # Success on 2xx
                if 200 <= response.status_code < 300:
                    return True

                # Retry on 5xx, 429, 408
                if response.status_code >= 500 or response.status_code in (429, 408):
                    if attempt < self.retries:
                        # Exponential backoff: 0.1s, 0.2s, 0.4s, ...
                        await asyncio.sleep(0.1 * (2 ** attempt))
                        continue
                    return False

                # No retry on other 4xx errors
                return False

            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError):
                # Retry on network/timeout errors
                if attempt < self.retries:
                    await asyncio.sleep(0.1 * (2 ** attempt))
                    continue
                return False

            except Exception:
                # Don't retry on unexpected errors
                return False

        return False
