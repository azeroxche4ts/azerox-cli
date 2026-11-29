"""Optional Playwright-based browser automation tool for Azerox CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any


async def run_browser_action(
    action: str,
    *,
    url: str = "",
    selector: str = "",
    text: str = "",
    screenshot_path: Path | None = None,
    timeout_ms: int = 15000,
) -> tuple[bool, str]:
    """Execute a headless browser action using Playwright if installed."""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return (
            False,
            "Playwright is not installed. Install with: pip install playwright && playwright install chromium",
        )

    act = action.strip().lower()
    if act not in ("open", "text", "click", "fill", "screenshot"):
        return False, f"Unsupported browser action: {action!r}. Use open, text, click, fill, or screenshot."
    if not url:
        return False, "A target 'url' is required for browser actions."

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
    return False, "Unknown browser error"
