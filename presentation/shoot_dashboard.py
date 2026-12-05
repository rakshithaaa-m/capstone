"""High-resolution dashboard screenshots for the slides (needs the dashboard running on :8501)."""
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).with_name("dashboard_screens")
OUT.mkdir(exist_ok=True)
URL = "http://localhost:8501"
HIDE = 'header[data-testid="stHeader"]{display:none !important} [data-testid="stToolbar"]{display:none !important}'


def ready(page, text, timeout=60000):
    page.get_by_text(text, exact=False).first.wait_for(timeout=timeout)
    page.wait_for_timeout(1500)


def shot_from(page, text, name, height=900):
    el = page.get_by_text(text, exact=True).first
    el.scroll_into_view_if_needed()
    page.evaluate("(y) => window.scrollBy(0, y)", 0)
    box = el.bounding_box()
    page.wait_for_timeout(600)
    # scroll the main container so the heading sits near the top of the viewport
    page.evaluate("""(t) => {
        const els = [...document.querySelectorAll('h1,h2,h3,p,div')].filter(e => e.innerText && e.innerText.trim() === t);
        if (els.length) els[0].scrollIntoView({block: 'start'});
    }""", text)
    page.wait_for_timeout(800)
    page.screenshot(path=str(OUT / name))
    print("saved", name)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=2)
    page.goto(URL)
    ready(page, "Latest-known fleet position")
    page.add_style_tag(content=HIDE)
    page.wait_for_timeout(2000)
    page.screenshot(path=str(OUT / "1_fleet_overview.png"))
    print("saved 1_fleet_overview.png")
    shot_from(page, "Today's alert queue", "2_alert_queue.png")
    shot_from(page, "Model health", "3_model_health_drift.png")
    shot_from(page, "Drift monitor", "4_drift_monitor.png")

    # drive explorer
    page.get_by_text("Drive explorer", exact=True).first.click()
    ready(page, "Inspect one prediction")
    page.get_by_placeholder("Type part of a serial number").fill("ZTM094RF")
    page.keyboard.press("Enter")
    page.wait_for_timeout(3000)
    page.add_style_tag(content=HIDE)
    shot_from(page, "Inspect one prediction", "5_drive_explorer.png")

    # agent workspace
    page.get_by_text("Agent workspace", exact=True).first.click()
    ready(page, "Turn a prediction into a next step")
    page.get_by_placeholder("Type part of a serial number").fill("ZTM094RF")
    page.keyboard.press("Enter")
    page.wait_for_timeout(3000)
    page.add_style_tag(content=HIDE)
    shot_from(page, "Turn a prediction into a next step", "6_agent_workspace.png")
    page.get_by_role("button", name="Run action agent").click()
    ready(page, "Draft maintenance ticket")
    page.add_style_tag(content=HIDE)
    shot_from(page, "Agent action result", "7_agent_result_ticket.png")
    for exp in ("check_spare_parts_inventory", "check_technician_availability", "draft_maintenance_ticket"):
        try:
            page.get_by_text(exp, exact=False).last.click()
            page.wait_for_timeout(500)
        except Exception:
            pass
    shot_from(page, "Tool trace", "8_tool_trace.png")
    browser.close()
