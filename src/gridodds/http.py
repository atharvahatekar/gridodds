"""GET with retries. Error messages never include the URL, which can hold an API key."""

import time

import requests

RETRY_STATUS = {429, 500, 502, 503, 504}


def get_json(
    url: str, params, source: str, attempts: int = 5, wait_on_429: bool = True
) -> dict | list:
    problem = "no attempts made"
    for attempt in range(attempts):
        if attempt:
            # Open-Meteo limits requests per minute, so a 429 needs a longer wait.
            time.sleep(61 if problem == "HTTP 429" else 2**attempt)
        try:
            response = requests.get(url, params=params, timeout=90)
        except requests.RequestException as exc:
            problem = type(exc).__name__
            continue
        if response.ok:
            return response.json()
        problem = f"HTTP {response.status_code}"
        if response.status_code not in RETRY_STATUS or (
            response.status_code == 429 and not wait_on_429
        ):
            break
    raise RuntimeError(f"{source} request failed: {problem}")
