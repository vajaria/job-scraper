#!/usr/bin/env python3
"""
Live LinkedIn job scraper using Playwright + Chromium.

Launches a headless browser, navigates to LinkedIn's public job search,
and extracts the top job listings.
"""

import json
import re
import sys
import time

from playwright.sync_api import sync_playwright, TimeoutError as PwTimeout


CHROMIUM_PATH = "/opt/pw-browsers/chromium-1194/chrome-linux/chrome"

QUERY = "software engineer"
LOCATION = "United States"
NUM_RESULTS = 10


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip() if text else ""


def scrape_linkedin_jobs(query: str, location: str, num: int) -> list[dict]:
    jobs: list[dict] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=CHROMIUM_PATH,
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
            ],
        )
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 900},
        )
        page = context.new_page()

        url = (
            f"https://www.linkedin.com/jobs/search/"
            f"?keywords={query.replace(' ', '%20')}"
            f"&location={location.replace(' ', '%20')}"
            f"&f_TPR=r604800"
            f"&position=1&pageNum=0"
        )
        print(f"[*] Navigating to: {url}")

        try:
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
        except PwTimeout:
            print("[!] Page load timed out, proceeding with partial content")

        time.sleep(3)

        page.screenshot(path="/home/user/aws-laser/linkedin_search.png")
        print("[+] Screenshot saved to linkedin_search.png")

        # Scroll to load more results
        for _ in range(3):
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(2)

        page.screenshot(path="/home/user/aws-laser/linkedin_search_scrolled.png")

        # Try multiple selectors LinkedIn uses for job cards
        selectors = [
            "div.base-card",
            "div.base-search-card",
            "li.jobs-search-results__list-item",
            "div.job-search-card",
            "ul.jobs-search__results-list > li",
        ]

        cards = []
        for sel in selectors:
            cards = page.query_selector_all(sel)
            if cards:
                print(f"[+] Found {len(cards)} cards with selector: {sel}")
                break

        if not cards:
            print("[!] No job cards found with known selectors.")
            print("[*] Dumping page text for debugging...")
            body_text = page.inner_text("body")
            print(body_text[:3000])

            # Try a broader approach: find all links that look like job postings
            all_links = page.query_selector_all("a[href*='/jobs/view/']")
            if all_links:
                print(f"\n[+] Found {len(all_links)} job links via href pattern")
                seen = set()
                for link_el in all_links:
                    href = link_el.get_attribute("href") or ""
                    text = clean(link_el.inner_text())
                    if href and href not in seen and text:
                        seen.add(href)
                        jobs.append({
                            "title": text,
                            "company": "",
                            "location": "",
                            "posted": "",
                            "link": href.split("?")[0],
                            "description_snippet": "",
                        })
            browser.close()
            return jobs[:num]

        for card in cards:
            try:
                title_el = card.query_selector(
                    "h3.base-search-card__title, "
                    "span.sr-only, "
                    "h3"
                )
                company_el = card.query_selector(
                    "h4.base-search-card__subtitle, "
                    "a.hidden-nested-link, "
                    "h4"
                )
                location_el = card.query_selector(
                    "span.job-search-card__location, "
                    "span.job-result-card__location"
                )
                time_el = card.query_selector("time")
                link_el = card.query_selector(
                    "a.base-card__full-link, "
                    "a[href*='/jobs/view/']"
                )
                snippet_el = card.query_selector("p.job-search-card__snippet")

                title = clean(title_el.inner_text()) if title_el else "N/A"
                company = clean(company_el.inner_text()) if company_el else "N/A"
                loc = clean(location_el.inner_text()) if location_el else "N/A"
                posted = (
                    time_el.get_attribute("datetime") or clean(time_el.inner_text())
                    if time_el
                    else "N/A"
                )
                link = link_el.get_attribute("href").split("?")[0] if link_el else ""
                snippet = clean(snippet_el.inner_text()) if snippet_el else ""

                if title == "N/A" and company == "N/A":
                    continue

                jobs.append({
                    "title": title,
                    "company": company,
                    "location": loc,
                    "posted": posted,
                    "link": link,
                    "description_snippet": snippet,
                })
            except Exception as exc:
                print(f"[!] Error parsing card: {exc}")
                continue

        browser.close()

    return jobs[:num]


def display(jobs: list[dict], query: str) -> None:
    print()
    print("=" * 72)
    print(f"  TOP {len(jobs)} LINKEDIN JOBS — \"{query}\"")
    print("=" * 72)

    for i, job in enumerate(jobs, 1):
        print(f"\n{'─' * 72}")
        print(f"  #{i}")
        print(f"  Title    : {job['title']}")
        print(f"  Company  : {job['company']}")
        print(f"  Location : {job['location']}")
        print(f"  Posted   : {job['posted']}")
        if job["description_snippet"]:
            snippet = job["description_snippet"][:200]
            print(f"  Snippet  : {snippet}")
        if job["link"]:
            print(f"  Link     : {job['link']}")

    print(f"\n{'─' * 72}\n")


def main() -> None:
    query = sys.argv[1] if len(sys.argv) > 1 else QUERY
    location = sys.argv[2] if len(sys.argv) > 2 else LOCATION

    print(f"[*] Scraping LinkedIn for \"{query}\" in \"{location}\"...\n")
    jobs = scrape_linkedin_jobs(query, location, NUM_RESULTS)

    if not jobs:
        print("[!] No jobs found.")
        sys.exit(1)

    display(jobs, query)

    out_path = "/home/user/aws-laser/linkedin_results.json"
    with open(out_path, "w") as f:
        json.dump(jobs, f, indent=2)
    print(f"[+] Results saved to {out_path}")


if __name__ == "__main__":
    main()
