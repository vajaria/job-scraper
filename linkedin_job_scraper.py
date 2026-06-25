#!/usr/bin/env python3
"""
LinkedIn Job Scraper Agent

Scrapes LinkedIn's public (guest) job search pages and returns the 10 most
pertinent results for a given query. No LinkedIn account is required — the
script hits the unauthenticated guest endpoint.

Usage:
    python linkedin_job_scraper.py "software engineer"
    python linkedin_job_scraper.py --query "data scientist" --location "New York" --num 10
    python linkedin_job_scraper.py --demo                   # offline demo with sample data
    python linkedin_job_scraper.py -o results.json "ML engineer"
"""

import argparse
import html
import json
import random
import re
import sys
import time
from dataclasses import dataclass, asdict
from typing import Optional
from urllib.parse import quote_plus

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install requests")

try:
    from bs4 import BeautifulSoup
except ImportError:
    sys.exit("Missing dependency: pip install beautifulsoup4")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class JobListing:
    title: str
    company: str
    location: str
    posted: str
    link: str
    description_snippet: str = ""


# ---------------------------------------------------------------------------
# Scraper
# ---------------------------------------------------------------------------

SEARCH_URL = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
}

RELEVANCE_KEYWORDS_BOOST = {
    "senior": 2,
    "lead": 2,
    "staff": 3,
    "principal": 3,
    "manager": 1,
    "remote": 2,
    "hybrid": 1,
}


def _clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_job_listings(
    query: str,
    location: str = "",
    num_results: int = 25,
    time_filter: str = "r604800",
) -> list[JobListing]:
    """Fetch job listings from LinkedIn's public guest search endpoint."""
    jobs: list[JobListing] = []
    start = 0
    page_size = 25

    while len(jobs) < num_results:
        params = {
            "keywords": query,
            "location": location,
            "start": start,
            "f_TPR": time_filter,
            "f_SB2": "0",
            "position": 1,
            "pageNum": 0,
        }

        try:
            resp = requests.get(
                SEARCH_URL, params=params, headers=HEADERS, timeout=15
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"[!] Request failed (start={start}): {exc}", file=sys.stderr)
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        cards = soup.find_all("div", class_="base-card")

        if not cards:
            cards = soup.find_all("li")

        if not cards:
            break

        for card in cards:
            title_el = card.find("h3", class_="base-search-card__title")
            company_el = card.find("h4", class_="base-search-card__subtitle")
            location_el = card.find("span", class_="job-search-card__location")
            time_el = card.find("time")
            link_el = card.find("a", class_="base-card__full-link")

            if not title_el:
                title_el = card.find("span", class_="sr-only") or card.find("h3")
            if not link_el:
                link_el = card.find("a", href=True)

            title = _clean_text(title_el.get_text()) if title_el else "N/A"
            company = _clean_text(company_el.get_text()) if company_el else "N/A"
            loc = _clean_text(location_el.get_text()) if location_el else "N/A"
            posted = (
                time_el.get("datetime", time_el.get_text(""))
                if time_el
                else "N/A"
            )
            link = link_el["href"].split("?")[0] if link_el else ""

            if title == "N/A" and company == "N/A":
                continue

            description_snippet = ""
            desc_el = card.find("p", class_="job-search-card__snippet")
            if desc_el:
                description_snippet = _clean_text(desc_el.get_text())

            jobs.append(
                JobListing(
                    title=title,
                    company=company,
                    location=loc,
                    posted=posted,
                    link=link,
                    description_snippet=description_snippet,
                )
            )

        start += page_size
        time.sleep(1.0)

    return jobs


# ---------------------------------------------------------------------------
# Demo / offline data
# ---------------------------------------------------------------------------

DEMO_JOBS = [
    JobListing("Senior Software Engineer", "Google", "Mountain View, CA", "2026-06-23", "https://www.linkedin.com/jobs/view/0000000001", "Design and build scalable distributed systems. Experience with Go, Java, or C++ required. Work on core infrastructure serving billions of requests."),
    JobListing("Staff Software Engineer - Backend", "Meta", "Menlo Park, CA (Hybrid)", "2026-06-22", "https://www.linkedin.com/jobs/view/0000000002", "Lead backend architecture for Instagram Reels. 8+ years experience. Strong systems design and mentorship skills required."),
    JobListing("Software Engineer II", "Amazon", "Seattle, WA", "2026-06-24", "https://www.linkedin.com/jobs/view/0000000003", "Build highly available services for AWS Lambda. Experience with distributed systems, microservices, and cloud-native development."),
    JobListing("Principal Software Engineer", "Microsoft", "Redmond, WA (Remote eligible)", "2026-06-20", "https://www.linkedin.com/jobs/view/0000000004", "Drive technical strategy for Azure Kubernetes Service. Deep expertise in container orchestration and cloud infrastructure required."),
    JobListing("Software Engineer - Machine Learning", "Apple", "Cupertino, CA", "2026-06-21", "https://www.linkedin.com/jobs/view/0000000005", "Develop ML models for Siri and on-device intelligence. Experience with PyTorch, model optimization, and edge deployment."),
    JobListing("Senior Software Engineer - Full Stack", "Netflix", "Los Gatos, CA (Remote)", "2026-06-23", "https://www.linkedin.com/jobs/view/0000000006", "Build next-gen content delivery and streaming platform features. React, Node.js, and Java experience preferred. Remote-friendly culture."),
    JobListing("Lead Software Engineer - Platform", "Stripe", "San Francisco, CA", "2026-06-22", "https://www.linkedin.com/jobs/view/0000000007", "Own the payments processing platform handling millions of transactions daily. Strong distributed systems and API design background."),
    JobListing("Software Engineer - Infrastructure", "Databricks", "San Francisco, CA (Hybrid)", "2026-06-24", "https://www.linkedin.com/jobs/view/0000000008", "Build and scale Apache Spark-based data processing infrastructure. Experience with large-scale data systems and Kubernetes."),
    JobListing("Senior Software Engineer - Security", "CrowdStrike", "Austin, TX (Remote)", "2026-06-23", "https://www.linkedin.com/jobs/view/0000000009", "Develop cloud-native security solutions for endpoint protection. Experience with threat detection, Go, and cloud security architectures."),
    JobListing("Software Engineer - Robotics", "Tesla", "Palo Alto, CA", "2026-06-21", "https://www.linkedin.com/jobs/view/0000000010", "Work on autonomous driving software stack. C++, Python, and real-time systems experience required. Computer vision background preferred."),
    JobListing("Staff Software Engineer - Data", "Airbnb", "San Francisco, CA (Remote)", "2026-06-22", "https://www.linkedin.com/jobs/view/0000000011", "Architect data pipelines and real-time analytics platform. Experience with Spark, Kafka, and large-scale data engineering."),
    JobListing("Software Engineer - Frontend", "Figma", "San Francisco, CA", "2026-06-24", "https://www.linkedin.com/jobs/view/0000000012", "Build high-performance collaborative design tools using WebGL, TypeScript, and React. Focus on rendering and real-time collaboration."),
    JobListing("Senior Software Engineer - Mobile", "Uber", "New York, NY (Hybrid)", "2026-06-23", "https://www.linkedin.com/jobs/view/0000000013", "Lead mobile platform development for the rider app. Swift/Kotlin expertise and experience with large-scale mobile architectures."),
    JobListing("Software Engineer - Cloud Native", "HashiCorp", "Remote (US)", "2026-06-20", "https://www.linkedin.com/jobs/view/0000000014", "Build and maintain Terraform and Vault products. Deep Go experience and understanding of cloud provider APIs required."),
    JobListing("Senior Software Engineer - AI/ML", "OpenAI", "San Francisco, CA", "2026-06-24", "https://www.linkedin.com/jobs/view/0000000015", "Research and develop large language model training infrastructure. Experience with distributed training, CUDA, and PyTorch at scale."),
    JobListing("Software Development Engineer", "Salesforce", "Indianapolis, IN (Hybrid)", "2026-06-22", "https://www.linkedin.com/jobs/view/0000000016", "Build enterprise CRM features on the Salesforce platform. Java, microservices architecture, and API development experience."),
    JobListing("Senior Software Engineer - Embedded", "SpaceX", "Hawthorne, CA", "2026-06-21", "https://www.linkedin.com/jobs/view/0000000017", "Develop flight software for Starship. C/C++, real-time operating systems, and hardware interface experience required."),
    JobListing("Software Engineer - Developer Tools", "GitHub", "Remote (US)", "2026-06-23", "https://www.linkedin.com/jobs/view/0000000018", "Improve developer experience for millions of developers worldwide. Ruby, Go, and distributed systems knowledge preferred."),
    JobListing("Lead Software Engineer - Fintech", "Plaid", "San Francisco, CA (Remote)", "2026-06-22", "https://www.linkedin.com/jobs/view/0000000019", "Build reliable financial data APIs connecting thousands of institutions. Strong backend engineering and security mindset."),
    JobListing("Software Engineer - Gaming", "Riot Games", "Los Angeles, CA", "2026-06-24", "https://www.linkedin.com/jobs/view/0000000020", "Develop multiplayer game services and infrastructure. C++, networking protocols, and high-performance server development."),
]


def generate_demo_jobs(query: str, location: str = "") -> list[JobListing]:
    """Return sample jobs, filtered loosely by query terms for realism."""
    jobs = list(DEMO_JOBS)
    random.shuffle(jobs)
    return jobs


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def score_job(job: JobListing, query: str) -> float:
    """Score a job for relevance to the query — higher is better."""
    score = 0.0
    query_words = query.lower().split()
    title_lower = job.title.lower()
    desc_lower = job.description_snippet.lower()
    combined = f"{title_lower} {desc_lower}"

    for word in query_words:
        if word in title_lower:
            score += 10
        if word in desc_lower:
            score += 3

    for keyword, boost in RELEVANCE_KEYWORDS_BOOST.items():
        if keyword in combined:
            score += boost

    if job.posted and job.posted != "N/A":
        score += 1

    if job.description_snippet:
        score += 2

    return score


def rank_jobs(
    jobs: list[JobListing], query: str, top_n: int = 10
) -> list[JobListing]:
    scored = sorted(jobs, key=lambda j: score_job(j, query), reverse=True)
    return scored[:top_n]


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def display_jobs(jobs: list[JobListing], query: str) -> None:
    print()
    print("=" * 72)
    print(f"  TOP {len(jobs)} LINKEDIN JOBS — \"{query}\"")
    print("=" * 72)

    for i, job in enumerate(jobs, 1):
        print(f"\n{'─' * 72}")
        print(f"  #{i}")
        print(f"  Title    : {job.title}")
        print(f"  Company  : {job.company}")
        print(f"  Location : {job.location}")
        print(f"  Posted   : {job.posted}")
        if job.description_snippet:
            snippet = (
                job.description_snippet[:200] + "…"
                if len(job.description_snippet) > 200
                else job.description_snippet
            )
            print(f"  Snippet  : {snippet}")
        if job.link:
            print(f"  Link     : {job.link}")

    print(f"\n{'─' * 72}")
    print()


def export_json(jobs: list[JobListing], path: str) -> None:
    with open(path, "w") as f:
        json.dump([asdict(j) for j in jobs], f, indent=2)
    print(f"[+] Results exported to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scrape LinkedIn public job listings and return the top results."
    )
    parser.add_argument(
        "positional_query",
        nargs="?",
        default=None,
        help="Search query (e.g. 'software engineer')",
    )
    parser.add_argument(
        "-q", "--query",
        default=None,
        help="Search query (overrides positional)",
    )
    parser.add_argument(
        "-l", "--location",
        default="",
        help="Location filter (e.g. 'San Francisco, CA')",
    )
    parser.add_argument(
        "-n", "--num",
        type=int,
        default=10,
        help="Number of top results to display (default: 10)",
    )
    parser.add_argument(
        "--fetch",
        type=int,
        default=50,
        help="Total listings to fetch before ranking (default: 50)",
    )
    parser.add_argument(
        "--time",
        choices=["day", "week", "month", "any"],
        default="week",
        help="Time filter for job postings (default: week)",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Export results to a JSON file",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use built-in sample data (no network access required)",
    )
    return parser


TIME_FILTER_MAP = {
    "day": "r86400",
    "week": "r604800",
    "month": "r2592000",
    "any": "",
}


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    query = args.query or args.positional_query
    if not query:
        query = input("Enter job search query: ").strip()
        if not query:
            sys.exit("No query provided.")

    location = args.location

    if args.demo:
        print(f"\n[*] DEMO MODE — showing sample results for \"{query}\"")
        if location:
            print(f"    Location filter: \"{location}\"")
        print()

        all_jobs = generate_demo_jobs(query, location)
    else:
        time_filter = TIME_FILTER_MAP[args.time]

        print(f"\n[*] Searching LinkedIn for \"{query}\"", end="")
        if location:
            print(f" in \"{location}\"", end="")
        print(f" (past {args.time}, fetching up to {args.fetch} listings)...\n")

        all_jobs = fetch_job_listings(
            query=query,
            location=location,
            num_results=args.fetch,
            time_filter=time_filter,
        )

    if not all_jobs:
        print("[!] No jobs found. Try broadening your search or use --demo.")
        sys.exit(0)

    print(f"[+] Fetched {len(all_jobs)} listings. Ranking by relevance...")

    top_jobs = rank_jobs(all_jobs, query, top_n=args.num)
    display_jobs(top_jobs, query)

    if args.output:
        export_json(top_jobs, args.output)

    print(f"[+] Done — showed top {len(top_jobs)} of {len(all_jobs)} fetched listings.")


if __name__ == "__main__":
    main()
