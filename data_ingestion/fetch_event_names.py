#!/usr/bin/env python
"""Fetch event names via Playwright — uses browser session that works."""
import json, os, asyncio
from pathlib import Path
from playwright.async_api import async_playwright

EVENT_NAMES_FILE = Path("data/raw/event_names.json")

# Load checkpoint
event_names = {}
if EVENT_NAMES_FILE.exists():
    event_names = json.loads(EVENT_NAMES_FILE.read_text())

event_ids = sorted(set(
    int(f.replace(".json", ""))
    for f in os.listdir("data/raw/recent_matches")
    if f.endswith(".json")
))

remaining = [eid for eid in event_ids if str(eid) not in event_names]
print(f"Total: {len(event_ids)}, fetched: {len(event_names)}, remaining: {len(remaining)}")


async def fetch_names():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        # First navigate to any event page to establish session
        await page.goto(
            "https://www.worldtabletennis.com/eventInfo?eventId=2904",
            wait_until="domcontentloaded",
            timeout=30000,
        )
        await page.wait_for_timeout(3000)  # let session establish

        for i, eid in enumerate(remaining):
            try:
                response = await page.evaluate(
                    f"""
                    async () => {{
                        const r = await fetch(
                            'https://liveeventsapi.worldtabletennis.com/api/cms/GetEventName/{eid}'
                        );
                        if (!r.ok) return null;
                        return await r.json();
                    }}
                """
                )
                if response and isinstance(response, list) and len(response) > 0:
                    name = response[0].get("eventName", "?")
                else:
                    name = "?"
                event_names[str(eid)] = name
            except Exception as e:
                event_names[str(eid)] = f"ERROR:{e}"

            if (i + 1) % 50 == 0:
                EVENT_NAMES_FILE.write_text(json.dumps(event_names))
                print(f"  [{i+1}/{len(remaining)}] checkpoint")

            await page.wait_for_timeout(100)

        await browser.close()

    EVENT_NAMES_FILE.write_text(json.dumps(event_names))
    print(f"\nDONE: {len(event_names)} names, {len(remaining) - len(event_names) + len(remaining)} fetched this run")


asyncio.run(fetch_names())

# Print stats
from collections import Counter
names = Counter(event_names.values())
for name, count in names.most_common(15):
    print(f"  {count}x {name}")
