"""
Debug script — opens the Valura login page and prints all
input/button selectors found, then tries to log in with a
longer timeout and visible browser so you can see what happens.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()

VALURA_URL  = os.getenv("VALURA_URL",      "https://app.valura.ai").rstrip("/")
EMAIL       = os.getenv("VALURA_EMAIL",    "")
PASSWORD    = os.getenv("VALURA_PASSWORD", "")

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    # Run VISIBLE (headless=False) so you can watch what happens
    browser = pw.chromium.launch(headless=False, slow_mo=600)
    page    = browser.new_page(viewport={"width": 1440, "height": 900})

    print(f"\n1. Opening {VALURA_URL}/auth ...")
    page.goto(f"{VALURA_URL}/auth", wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_timeout(3000)

    print(f"   Current URL: {page.url}")
    print(f"   Page title : {page.title()}")

    # Print all inputs
    print("\n2. Input fields found:")
    for inp in page.query_selector_all("input"):
        t    = inp.get_attribute("type")    or "text"
        name = inp.get_attribute("name")    or ""
        pid  = inp.get_attribute("id")      or ""
        ph   = inp.get_attribute("placeholder") or ""
        print(f"   <input type='{t}' name='{name}' id='{pid}' placeholder='{ph}'>")

    # Print all buttons
    print("\n3. Buttons found:")
    for btn in page.query_selector_all("button"):
        txt  = (btn.inner_text() or "").strip()[:60]
        btyp = btn.get_attribute("type") or ""
        print(f"   <button type='{btyp}'>{txt}</button>")

    # Try filling email
    print("\n4. Filling credentials...")
    filled_email = False
    for sel in [
        "input[type='email']",
        "input[name='email']",
        "input[name='username']",
        "input[placeholder*='email' i]",
        "input[placeholder*='Email' i]",
        "input[id*='email' i]",
        "#email", "#username",
    ]:
        el = page.query_selector(sel)
        if el and el.is_visible():
            el.click()
            el.fill(EMAIL)
            print(f"   ✅ Email filled via: {sel}")
            filled_email = True
            break
    if not filled_email:
        print("   ❌ Could not find email field")

    filled_pass = False
    for sel in [
        "input[type='password']",
        "input[name='password']",
        "input[placeholder*='password' i]",
        "input[id*='password' i]",
        "#password",
    ]:
        el = page.query_selector(sel)
        if el and el.is_visible():
            el.click()
            el.fill(PASSWORD)
            print(f"   ✅ Password filled via: {sel}")
            filled_pass = True
            break
    if not filled_pass:
        print("   ❌ Could not find password field")

    # Screenshot before submit
    page.screenshot(path="crawler_debug_before_submit.png")
    print("\n5. Screenshot saved: crawler_debug_before_submit.png")

    # Try clicking submit
    clicked = False
    for sel in [
        "button[type='submit']",
        "button:has-text('Login')",
        "button:has-text('Sign in')",
        "button:has-text('Sign In')",
        "button:has-text('Log in')",
        "button:has-text('Log In')",
        "button:has-text('Continue')",
        "input[type='submit']",
    ]:
        el = page.query_selector(sel)
        if el and el.is_visible():
            print(f"   Clicking submit: {sel}")
            el.click()
            clicked = True
            break
    if not clicked:
        print("   No submit button found — pressing Enter")
        page.keyboard.press("Enter")

    # Wait and report
    page.wait_for_timeout(5000)
    print(f"\n6. After submit URL: {page.url}")
    page.screenshot(path="crawler_debug_after_submit.png")
    print("   Screenshot saved: crawler_debug_after_submit.png")

    if "/login" in page.url or "/auth" in page.url:
        print("\n   ❌ Still on login page — check for error messages:")
        for sel in ["[role='alert']", ".error", ".alert", "[class*='error']", "[class*='alert']"]:
            msgs = page.query_selector_all(sel)
            for m in msgs:
                txt = m.inner_text().strip()
                if txt:
                    print(f"      Error: {txt}")
    else:
        print("\n   ✅ Login succeeded — now on:", page.url)

    input("\nPress Enter to close browser...")
    browser.close()
