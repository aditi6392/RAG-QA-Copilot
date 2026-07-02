"""
Valura QA Knowledge Base Crawler — Click-based navigation
==========================================================
Logs in and clicks each sidebar button to discover pages,
since Valura uses icon-only nav buttons (no <a href> links).

Usage:  python crawler/run_crawler.py
"""
from __future__ import annotations

import os, re, sys, json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from playwright.sync_api import sync_playwright, Page

load_dotenv()
VALURA_URL = os.getenv("VALURA_URL","https://app.valura.ai").rstrip("/")
EMAIL      = os.getenv("VALURA_EMAIL","")
PASSWORD   = os.getenv("VALURA_PASSWORD","")

if not EMAIL or not PASSWORD:
    print("ERROR: Set VALURA_EMAIL and VALURA_PASSWORD in .env"); sys.exit(1)

OUTPUT_ROOT = Path("valura_knowledge")
IMAGES_DIR  = OUTPUT_ROOT / "images"
for mod in ["authentication","marketplace","kyc","sip","portfolio",
            "structured_products","profile","notifications","global",
            "business_rules","testing","automation","known_issues"]:
    (OUTPUT_ROOT / mod).mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe(t:str)->str: return re.sub(r"[^\w\-]","_",t).strip("_").lower()[:60]
def _mask(t:str)->str:
    t = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b","[MASKED]",t)
    t = re.sub(r"\b\d{10,16}\b","[MASKED]",t)
    return t
def _texts(page:Page,sel:str)->list[str]:
    try: return [e.inner_text().strip() for e in page.query_selector_all(sel) if e.inner_text().strip()]
    except: return []
def _module(url:str)->str:
    u=url.lower()
    for k,m in [("marketplace","marketplace"),("portfolio","portfolio"),("sip","sip"),
                ("structured","structured_products"),("kyc","kyc"),("profile","profile"),
                ("notification","notifications"),("auth","authentication"),("dashboard","global"),
                ("setting","profile")]:
        if k in u: return m
    return "global"
def _shot(page:Page,name:str)->str:
    p=IMAGES_DIR/f"{_safe(name)}.png"
    try: page.screenshot(path=str(p),full_page=True)
    except: pass
    return str(p)
def _bullet(items:list)->str:
    return "\n".join(f"- {i}" for i in items) if items else "- None observed"


# ---------------------------------------------------------------------------
# Component extraction — handles SPAs with delayed rendering
# ---------------------------------------------------------------------------
def _components(page:Page)->dict:
    c={}
    c["headings"]      = _texts(page,"h1:visible,h2:visible,h3:visible")[:12]
    c["buttons"]       = list(set(_texts(page,"button:visible,[role='button']:visible")))[:25]
    c["inputs"]        = []
    for inp in page.query_selector_all("input:visible,textarea:visible"):
        try:
            label=(inp.get_attribute("placeholder") or inp.get_attribute("aria-label")
                   or inp.get_attribute("name") or "input")
            c["inputs"].append(f"{label} [{inp.get_attribute('type') or 'text'}]")
        except: pass
    c["inputs"]        = c["inputs"][:15]
    c["dropdowns"]     = _texts(page,"select:visible,[role='listbox']:visible,[role='combobox']:visible")[:10]
    c["tabs"]          = _texts(page,"[role='tab']:visible")[:12]
    c["table_headers"] = _texts(page,"th:visible,[role='columnheader']:visible")[:20]
    c["navigation"]    = list(set(_texts(page,"nav a:visible,aside a:visible")))[:20]
    c["cards"]         = [t[:80] for t in _texts(page,"[class*='card']:visible,[class*='tile']:visible") if t][:8]
    c["filters"]       = _texts(page,"[class*='filter']:visible,[aria-label*='filter' i]:visible")[:8]
    c["search"]        = [el.get_attribute("placeholder") or "Search"
                          for el in page.query_selector_all("input[type='search']:visible,input[placeholder*='earch' i]:visible")][:5]
    c["messages"]      = [_mask(t) for t in _texts(page,"[role='alert']:visible,[class*='error']:visible")][:8]
    return c


def _locators(page:Page)->list[str]:
    locs=[]
    for el in page.query_selector_all("button:visible,input:visible,[role='button']:visible")[:20]:
        try:
            tid=el.get_attribute("data-testid"); aria=el.get_attribute("aria-label"); txt=el.inner_text().strip()[:40]
            if tid: locs.append(f'page.get_by_test_id("{tid}")')
            elif aria: locs.append(f'page.get_by_role("button", name="{aria}")')
            elif txt: locs.append(f'page.get_by_role("button", name="{txt}")')
        except: pass
    return list(dict.fromkeys(locs))[:12]


# ---------------------------------------------------------------------------
# Markdown writer
# ---------------------------------------------------------------------------
def _write_md(name:str, url:str, module:str, screenshot:str, c:dict, locs:list)->Path:
    ts=datetime.now().strftime("%Y-%m-%d %H:%M")
    rel=Path(screenshot).relative_to(OUTPUT_ROOT).as_posix() if screenshot else "N/A"
    h=c.get("headings",[]); b=c.get("buttons",[]); inp=c.get("inputs",[]); tbl=c.get("table_headers",[])
    pos=[f"Verify page loads and displays '{h[0]}'" if h else "Verify page loads without errors",
         "Verify all buttons are visible and clickable","Verify navigation from main menu"]
    if inp: pos.append(f"Submit form with valid '{inp[0]}' — expect success")
    if tbl: pos.append(f"Verify table columns: {', '.join(tbl[:4])}")
    neg=["Verify unauthenticated access redirects to login","Submit empty required fields — expect validation"]
    if inp: neg.append(f"Enter XSS in '{inp[0]}' — expect sanitised output")
    if b:   neg.append(f"Click '{b[0]}' with no selection — expect graceful error")

    md=f"""# {name.replace("_"," ")}

## Overview
- **URL:** `{url}`
- **Module:** {module}
- **Captured:** {ts}
- **Screenshot:** `{rel}`

---

## UI Components

### Headings
{_bullet(c.get("headings",[]))}

### Buttons
{_bullet(c.get("buttons",[]))}

### Input Fields
{_bullet(c.get("inputs",[]))}

### Dropdowns
{_bullet(c.get("dropdowns",[]))}

### Tabs
{_bullet(c.get("tabs",[]))}

### Table Columns
{_bullet(c.get("table_headers",[]))}

### Navigation Links
{_bullet(c.get("navigation",[]))}

### Cards / Tiles
{_bullet(c.get("cards",[]))}

### Search / Filters
{_bullet(c.get("search",[])+c.get("filters",[]))}

### Messages / Alerts
{_bullet(c.get("messages",[]))}

---

## Business Flow
Document during manual exploration.

---

## QA Checklist

### Positive Tests
{_bullet(pos)}

### Negative Tests
{_bullet(neg)}

### Boundary Tests
- Max characters in text inputs — expect validation
- Zero rows in tables — expect empty state
- 1000+ rows — expect pagination

### Edge Cases
- Mobile viewport (375px)
- 150% zoom
- Session expiry mid-action
- Double-click on action buttons
- Special characters in inputs: < > & " '

### Security
- Unauthenticated access blocked
- HTTPS only
- No tokens in page source
- IDOR via URL manipulation

### Accessibility
- Keyboard navigation (Tab order)
- Alt text on images
- WCAG 2.1 AA colour contrast
- Screen reader compatibility

---

## Automation Notes

### Playwright Locators
```python
{chr(10).join(locs) if locs else "# Inspect manually — icon-only buttons detected"}
```

---

*Generated by Valura QA Knowledge Crawler — {ts}*
"""
    out=OUTPUT_ROOT/module/f"{_safe(name)}.md"
    out.write_text(md,encoding="utf-8")
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------
def _login(page:Page)->bool:
    print(f"\nLogging in as {EMAIL[:3]}***")
    try:
        page.goto(f"{VALURA_URL}/auth",wait_until="domcontentloaded",timeout=30000)
        page.wait_for_timeout(2000)
        page.locator("input[placeholder='E-mail address']").fill(EMAIL)
        page.locator("input[placeholder='Password']").fill(PASSWORD)
        page.locator("button:has-text('Sign In')").click()
        page.wait_for_url(lambda u:"/auth" not in u,timeout=20000)
        page.wait_for_timeout(3000)
        print(f"  Login OK -> {page.url}")
        return True
    except Exception as e:
        print(f"  Login failed: {e}"); return False


# ---------------------------------------------------------------------------
# Crawl one page — extract content + discover sub-page buttons
# ---------------------------------------------------------------------------
def _crawl_page(page:Page, name:str, visited_urls:set, queue:list, index_entries:list):
    url = page.url
    if url in visited_urls:
        return
    visited_urls.add(url)

    # Wait for SPA content — poll until headings or buttons appear (max 8s)
    for _ in range(8):
        page.wait_for_timeout(1000)
        c = _components(page)
        if c.get("headings") or c.get("buttons") or c.get("table_headers"):
            break

    mod     = _module(url)
    shot    = _shot(page, name)
    locs    = _locators(page)
    md_path = _write_md(name, url, mod, shot, c, locs)
    index_entries.append(f"| [{name.replace('_',' ')}]({md_path.as_posix()}) | {mod} | `{url}` |")
    print(f"  [{mod}] {name} -> {url}")
    if c.get("headings"):
        print(f"    Headings: {c['headings'][:3]}")
    if c.get("buttons"):
        print(f"    Buttons : {c['buttons'][:4]}")

    # Capture each tab on this page
    tabs = page.query_selector_all("[role='tab']:visible")
    for i, tab in enumerate(tabs):
        try:
            tab_name = (tab.inner_text() or f"Tab_{i}").strip()[:40]
            tab.click()
            page.wait_for_timeout(2000)
            new_url = page.url
            full_name = f"{name}_{_safe(tab_name)}"
            if new_url not in visited_urls:
                visited_urls.add(new_url)
                tab_c    = _components(page)
                tab_shot = _shot(page, full_name)
                tab_locs = _locators(page)
                tab_path = _write_md(full_name, new_url, mod, tab_shot, tab_c, tab_locs)
                index_entries.append(f"| [{full_name.replace('_',' ')}]({tab_path.as_posix()}) | {mod} | `{new_url}` |")
                print(f"    Tab: {full_name}")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def crawl():
    visited_urls:set     = set()
    index_entries:list   = []

    # Map each sidebar button index to a module name
    # We'll discover these by clicking each button and observing the URL
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx     = browser.new_context(viewport={"width":1440,"height":900})
        page    = ctx.new_page()

        if not _login(page):
            browser.close(); return

        # ── Capture dashboard ──────────────────────────────────────────
        _crawl_page(page, "Dashboard", visited_urls, [], index_entries)

        # ── Navigate via sidebar button text ─────────────────────────
        # Sidebar items discovered: Home, Portfolio, Invest, Valura Tools,
        # AI Agent, Wallet, Settings + Sign Out
        NAV_ITEMS = [
            ("Home",          "Dashboard"),
            ("Portfolio",     "Portfolio"),
            ("Invest",        "Marketplace"),
            ("Valura Tools",  "Valura_Tools"),
            ("AI Agent",      "AI_Agent"),
            ("Wallet",        "Wallet"),
            ("Settings",      "Settings"),
        ]

        print(f"\nNavigating via {len(NAV_ITEMS)} sidebar items...")

        for btn_text, page_name in NAV_ITEMS:
            try:
                # Click the sidebar button by text
                btn = page.locator(f"button:has-text('{btn_text}')").first
                if not btn.is_visible():
                    print(f"\n  [{btn_text}] not visible — skipping")
                    continue

                before_url = page.url
                btn.click()

                # Wait for content to load (networkidle or timeout)
                try:
                    page.wait_for_load_state("networkidle", timeout=8000)
                except Exception:
                    pass
                page.wait_for_timeout(3000)

                after_url = page.url
                print(f"\nNav [{btn_text}]: {after_url}")

                if "/auth" in after_url:
                    print(f"  Redirected to auth — skipping")
                    page.goto(f"{VALURA_URL}/dashboard", wait_until="domcontentloaded")
                    page.wait_for_timeout(3000)
                    continue

                _crawl_page(page, page_name, visited_urls, [], index_entries)

                # Capture tabs on this page
                tab_els = page.query_selector_all("[role='tab']:visible")
                for j, tab in enumerate(tab_els[:8]):
                    try:
                        tab_txt = (tab.inner_text() or f"tab_{j}").strip()[:30]
                        tab.click()
                        try:
                            page.wait_for_load_state("networkidle", timeout=5000)
                        except Exception:
                            pass
                        page.wait_for_timeout(2000)
                        tab_url  = page.url
                        tab_name = f"{page_name}_{_safe(tab_txt)}"
                        if tab_url not in visited_urls:
                            _crawl_page(page, tab_name, visited_urls, [], index_entries)
                    except Exception:
                        pass

                # Go back to dashboard for next iteration
                page.goto(f"{VALURA_URL}/dashboard", wait_until="domcontentloaded")
                try:
                    page.wait_for_load_state("networkidle", timeout=6000)
                except Exception:
                    pass
                page.wait_for_timeout(2000)

            except Exception as e:
                print(f"  [{btn_text}] error: {e}")
                try:
                    page.goto(f"{VALURA_URL}/dashboard", wait_until="domcontentloaded")
                    page.wait_for_timeout(2000)
                except Exception:
                    pass

        # ── Profile / settings via avatar ─────────────────────────────
        try:
            page.locator('[class*="rounded-full"]:visible').first.click()
            page.wait_for_timeout(2000)
            after = page.url
            if after not in visited_urls and "/auth" not in after:
                _crawl_page(page, "Profile_Settings", visited_urls, [], index_entries)
        except Exception:
            pass

        browser.close()

    # Write index
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M")
    idx = OUTPUT_ROOT / "_index.md"
    idx.write_text(
        f"# Valura QA Knowledge Base\n\nGenerated: {ts}\nPages: {len(visited_urls)}\n\n"
        f"| Page | Module | URL |\n|------|--------|-----|\n" + "\n".join(index_entries),
        encoding="utf-8",
    )
    print(f"\nDone -- {len(visited_urls)} pages visited")
    print(f"Output: {OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    print("="*60)
    print("  Valura QA Knowledge Base Crawler")
    print("="*60)
    crawl()
