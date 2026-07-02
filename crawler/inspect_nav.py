"""Inspect the actual DOM navigation structure after login."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()

VALURA_URL = os.getenv("VALURA_URL", "https://app.valura.ai").rstrip("/")
EMAIL      = os.getenv("VALURA_EMAIL", "")
PASSWORD   = os.getenv("VALURA_PASSWORD", "")

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(headless=True)
    p = b.new_page(viewport={"width": 1440, "height": 900})

    p.goto(f"{VALURA_URL}/auth", wait_until="domcontentloaded")
    p.wait_for_timeout(2000)

    p.locator("input[placeholder='E-mail address']").fill(EMAIL)
    p.locator("input[placeholder='Password']").fill(PASSWORD)
    p.locator("button:has-text('Sign In')").click()
    p.wait_for_url(lambda u: "/auth" not in u, timeout=20000)
    p.wait_for_timeout(5000)  # Let React render

    print("URL   :", p.url)
    print("Title :", p.title())
    print()

    # All <a> tags
    links = p.query_selector_all("a[href]")
    print(f"=== <a href> tags: {len(links)} ===")
    for a in links[:40]:
        href = a.get_attribute("href") or ""
        txt  = (a.inner_text() or "").strip()[:40]
        print(f"  {href:<45}  {txt}")

    print()

    # All buttons
    btns = p.query_selector_all("button:visible")
    print(f"=== Buttons: {len(btns)} ===")
    for btn in btns[:20]:
        txt = (btn.inner_text() or "").strip()[:60]
        cls = btn.get_attribute("class") or ""
        print(f"  [{cls[:30]}]  {txt}")

    print()

    # Any element with text that looks like a nav item
    nav_texts = p.evaluate("""() => {
        const els = document.querySelectorAll('[class*="nav"],[class*="sidebar"],[class*="menu"],[class*="link"]');
        return Array.from(els).slice(0,10).map(e => ({
            tag: e.tagName,
            cls: e.className.substring(0,50),
            txt: e.innerText.substring(0,80)
        }));
    }""")
    print(f"=== Nav/Sidebar elements ===")
    for n in nav_texts:
        print(f"  <{n['tag']}> [{n['cls']}]  {n['txt'][:60]!r}")

    # Take screenshot for visual reference
    p.screenshot(path="crawler_dashboard_inspect.png", full_page=True)
    print("\nScreenshot saved: crawler_dashboard_inspect.png")

    b.close()
