"""Deeper inspection of sidebar navigation buttons."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv; load_dotenv()

VALURA_URL = os.getenv("VALURA_URL","https://app.valura.ai").rstrip("/")
EMAIL      = os.getenv("VALURA_EMAIL","")
PASSWORD   = os.getenv("VALURA_PASSWORD","")

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(headless=True)
    p = b.new_page(viewport={"width":1440,"height":900})
    p.goto(f"{VALURA_URL}/auth", wait_until="domcontentloaded")
    p.wait_for_timeout(2000)
    p.locator("input[placeholder='E-mail address']").fill(EMAIL)
    p.locator("input[placeholder='Password']").fill(PASSWORD)
    p.locator("button:has-text('Sign In')").click()
    p.wait_for_url(lambda u: "/auth" not in u, timeout=20000)
    p.wait_for_timeout(5000)

    # Get all sidebar button texts
    result = p.evaluate("""() => {
        const sidebar = document.querySelector('[class*="custom-scrollbar"]');
        if (!sidebar) return {sidebar: null};
        const btns = sidebar.querySelectorAll('button');
        return {
            sidebar_class: sidebar.className.substring(0,80),
            buttons: Array.from(btns).map(b => ({
                text: b.innerText.trim().substring(0,60),
                cls:  b.className.substring(0,60),
                aria: b.getAttribute('aria-label') || ''
            }))
        };
    }""")

    print("Sidebar:", result.get("sidebar_class","not found"))
    print(f"\nSidebar buttons ({len(result.get('buttons',[]))} found):")
    for btn in result.get("buttons", []):
        print(f"  text={btn['text']!r:30}  aria={btn['aria']!r}")

    # Also check what URL changes on button click
    print("\n\nTrying to click first sidebar button and see URL change...")
    sidebar_btns = p.locator('[class*="custom-scrollbar"] button').all()
    print(f"Found {len(sidebar_btns)} sidebar buttons via Playwright")
    for i, btn in enumerate(sidebar_btns[:10]):
        try:
            txt = btn.inner_text().strip()[:30]
            print(f"  [{i}] {txt!r}")
        except Exception:
            pass

    b.close()
