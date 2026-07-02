"""Check what's on the portfolio page after proper waiting."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv; load_dotenv()
VALURA_URL=os.getenv("VALURA_URL","https://app.valura.ai").rstrip("/")
EMAIL=os.getenv("VALURA_EMAIL",""); PASSWORD=os.getenv("VALURA_PASSWORD","")

from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    b=pw.chromium.launch(headless=True)
    p=b.new_page(viewport={"width":1440,"height":900})
    p.goto(f"{VALURA_URL}/auth",wait_until="domcontentloaded")
    p.wait_for_timeout(2000)
    p.locator("input[placeholder='E-mail address']").fill(EMAIL)
    p.locator("input[placeholder='Password']").fill(PASSWORD)
    p.locator("button:has-text('Sign In')").click()
    p.wait_for_url(lambda u:"/auth" not in u,timeout=20000)
    p.wait_for_timeout(3000)

    # Click sidebar button 2 (portfolio)
    p.locator('[class*="custom-scrollbar"] button').nth(2).click()
    p.wait_for_timeout(2000)
    print("URL:", p.url)

    # Try networkidle
    try:
        p.wait_for_load_state("networkidle", timeout=10000)
    except Exception:
        pass
    p.wait_for_timeout(3000)

    # Dump all visible text
    body = p.inner_text("body")
    print("\n=== Visible text (first 2000 chars) ===")
    print(body[:2000])

    # Buttons
    btns = [e.inner_text().strip() for e in p.query_selector_all("button:visible") if e.inner_text().strip()]
    print(f"\n=== Buttons ({len(btns)}) ===")
    for bt in btns[:20]: print(f"  {bt!r}")

    # Headings
    hs = [e.inner_text().strip() for e in p.query_selector_all("h1,h2,h3,h4") if e.inner_text().strip()]
    print(f"\n=== Headings ({len(hs)}) ===")
    for h in hs[:15]: print(f"  {h!r}")

    p.screenshot(path="portfolio_inspect.png", full_page=True)
    print("\nScreenshot: portfolio_inspect.png")
    b.close()
