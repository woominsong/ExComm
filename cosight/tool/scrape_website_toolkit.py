# Copyright 2025 ZTE Corporation.
# All Rights Reserved.
#
#    Licensed under the Apache License, Version 2.0 (the "License"); you may
#    not use this file except in compliance with the License. You may obtain
#    a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#    License for the specific language governing permissions and limitations
#    under the License.

# -*- coding: utf-8 -*-
import asyncio
import os
import re
from typing import Any, Optional
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse

from cosight.gate.format_gate import format_check


class ScrapeWebsiteTool:
    website_url: Optional[str] = None
    headers: Optional[dict] = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/96.0.4664.110 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.9",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.google.com/",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }

    def __init__(self, website_url: str):
        if website_url is not None:
            self.website_url = website_url
        else:
            raise RuntimeError("website_url can not be null")

    async def _run(
            self,
            website_url: str,
    ) -> Any:
        try:
            page = requests.get(
                website_url,
                timeout=15,
                headers=self.headers,
                cookies={},
            )
            if page.status_code != 200 and page.status_code != 404:
                raise requests.RequestException(f"Status code {page.status_code}")
        except requests.RequestException as e:
            print(f"Direct request failed for {website_url}: {e}. Fallback to ScrapingDog...")
            page = requests.get(
                "https://api.scrapingdog.com/scrape",
                params={
                    "api_key": os.environ.get("SCRAPINGDOG_API_KEY"),
                    "url": website_url,
                    "dynamic": "false"
                },
                timeout=300
            )

        page.encoding = page.apparent_encoding
        parsed = BeautifulSoup(page.text, "html.parser")

        MAX_CONTENT_LENGTH = 20000
    
        # Clean up the HTML
        for tag in parsed(["script", "style", "header", "footer", "nav", "noscript", "meta", "link", "iframe", "svg"]):
            tag.decompose()

        text = parsed.get_text(" ")
        text = re.sub("[ \t]+", " ", text)
        text = re.sub("\\s+\n\\s+", "\n", text)
        
        if len(text) > MAX_CONTENT_LENGTH:
            # Create a safe filename from the URL
            safe_name = re.sub(r'[^\w\-_]', '_', website_url)
            # Limit filename length
            if len(safe_name) > 100:
                safe_name = safe_name[:100]
                
            file_name = f"web_content_{safe_name}.txt"
            workspace_path = os.getenv("WORKSPACE_PATH") or os.getcwd()
            absolute_path = os.path.join(workspace_path, file_name)
            
            try:
                with open(absolute_path, 'w', encoding='utf-8') as f:
                    f.write(text)
                
                preview_len = 500
                preview = text[:preview_len]
                return (f"Content too long ({len(text)} chars). Limit is {MAX_CONTENT_LENGTH} chars. "
                        f"Full content saved to {absolute_path}\n"
                        f"Preview:\n{preview}...")
            except Exception as e:
                return f"Content too long and failed to save to file: {e}. Preview: {text[:500]}..."

        return text


def is_document_url(url):
    path = urlparse(url).path.lower()
    return path.endswith('.pdf') or path.endswith('.doc') or path.endswith('.docx')

@format_check()
def fetch_website_content(website_url):
    if is_document_url(website_url):
        print(f'Please use the file download tool to get the contents of the file {website_url}')
        return "Please use the file download tool to get the contents of the file"
    scrapeWebsiteTool = ScrapeWebsiteTool(website_url)
    print(f'starting fetch {website_url} Content')
    return asyncio.run(scrapeWebsiteTool._run(website_url))
