"""Optional Playwright-based browser automation tool with HTTP fallback for Azerox CLI."""

from __future__ import annotations

import html
from pathlib import Path
import re

import httpx

_TAG_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", re.DOTALL | re.IGNORECASE)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.DOTALL | re.IGNORECASE)
_PLAYWRIGHT_UNAVAILABLE = False


async def _http_fallback(action: str, url: str, timeout_seconds: float = 15.0) -> tuple[bool, str]:
    """Read-only HTTP fallback for 'open' and 'text' when Playwright is unavailable or fails."""
    try:
        async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "Azerox-CLI/0.1"})
            raw = resp.text
    except Exception as exc:
        return False, f"Browser/HTTP error for {url}: {exc}"

    if action == "open":
        m = _TITLE_RE.search(raw)
        title = html.unescape(m.group(1).strip()) if m else "(no title)"
        return resp.status_code < 400, f"Opened {url} (HTTP {resp.status_code}, title: {title})"

    text = _TAG_RE.sub(" ", raw)
    text = html.unescape(" ".join(text.split()))
    return resp.status_code < 400, text[:16000]


async def run_browser_action(
    action: str,
    *,
    url: str = "",
    selector: str = "",
    text: str = "",
    screenshot_path: Path | None = None,
    timeout_ms: int = 15000,
) -> tuple[bool, str]:
    """Execute a headless browser action using Playwright, falling back to HTTP for open/text."""
    global _PLAYWRIGHT_UNAVAILABLE
    act = action.strip().lower()
    if act not in ("open", "text", "click", "fill", "screenshot"):
        return False, f"Unsupported browser action: {action!r}. Use open, text, click, fill, or screenshot."
    if not url:
        return False, "A target 'url' is required for browser actions."

    if _PLAYWRIGHT_UNAVAILABLE:
        if act in ("open", "text"):
            return await _http_fallback(act, url, timeout_seconds=timeout_ms / 1000.0)
        return False, "Playwright driver is unavailable in this environment."

    try:
        from playwright.async_api import async_playwright
    except ImportError:
        _PLAYWRIGHT_UNAVAILABLE = True
        if act in ("open", "text"):
            return await _http_fallback(act, url, timeout_seconds=timeout_ms / 1000.0)
        return (
            False,
            "Playwright is not installed. Install with: pip install playwright && playwright install chromium",
        )

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            try:
                page = await browser.new_page()
                await page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
                if act == "open":
                    title = await page.title()
                    return True, f"Opened {url} (title: {title})"
                if act == "text":
                    body = await page.inner_text(selector or "body", timeout=timeout_ms)
                    return True, body[:16000]
                if act == "click":
                    if not selector:
                        return False, "'selector' is required for click."
                    await page.click(selector, timeout=timeout_ms)
                    return True, f"Clicked '{selector}' on {url} (current URL: {page.url})"
                if act == "fill":
                    if not selector:
                        return False, "'selector' is required for fill."
                    await page.fill(selector, text, timeout=timeout_ms)
                    return True, f"Filled '{selector}' on {url}"
                if act == "screenshot":
                    if screenshot_path is None:
                        return False, "'screenshot_path' is required for screenshot."
                    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                    await page.screenshot(path=str(screenshot_path), full_page=True)
                    return True, f"Saved screenshot to {screenshot_path}"
            finally:
                await browser.close()
    except Exception as exc:
        _PLAYWRIGHT_UNAVAILABLE = True
        if act in ("open", "text"):
            return await _http_fallback(act, url, timeout_seconds=timeout_ms / 1000.0)
        return False, f"Playwright browser error: {exc}"
    return False, "Unknown browser error"
