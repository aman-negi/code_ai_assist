from urllib.parse import urljoin
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


SKIP_EXTENSIONS = (
    ".xml",
    ".json",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".css",
    ".js",
    ".ico",
    ".woff",
    ".woff2",
)

def same_domain(base, target):

    return (
        urlparse(base).netloc
        ==
        urlparse(target).netloc
    )


def crawl_site(root_url, max_depth=2):

    visited = set()

    discovered = []

    def crawl(url, depth):

        if depth > max_depth:
            return

        if url in visited:
            return

        visited.add(url)


        print(f"Crawling: {url}")

        try:

            response = requests.get(
                url,
                timeout=20
            )

            response.raise_for_status()

        except Exception:
            return

        discovered.append(url)

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        for link in soup.find_all(
            "a",
            href=True
        ):

            href = link["href"]

            absolute = urljoin(
                url,
                href
            )

            absolute = absolute.split("#")[0]
            if absolute.lower().endswith(SKIP_EXTENSIONS):
                continue

            if not same_domain(
                root_url,
                absolute
            ):
                continue

            crawl(
                absolute,
                depth + 1
            )

    crawl(
        root_url,
        0
    )

    return list(
        set(discovered)
    )