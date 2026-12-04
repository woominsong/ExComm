import calendar
import json
import os
import random
import time
import urllib.parse
from datetime import datetime
from functools import wraps
from typing import Any, Dict, List

import requests
from bs4 import BeautifulSoup
from openai import OpenAI

from cosight.gate.format_gate import format_check


def retry(max_retries=3, delay=1, max_delay=60):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            retries = 0
            result = None
            while retries < max_retries:
                try:
                    result = func(*args, **kwargs)
                    # Check if result is empty or contains error
                    is_error = False
                    retryable = True
                    
                    if result is None:
                        is_error = True
                    elif isinstance(result, dict) and "error" in result:
                        is_error = True
                        retryable = result.get("retryable", True)
                    elif isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict) and "error" in result[0]:
                        is_error = True
                        retryable = result[0].get("retryable", True)

                    if not is_error:
                        return result
                    
                    if not retryable:
                        print(f"Permanent error encountered in {func.__name__}. Skipping retries.")
                        return result

                except Exception as e:
                    if retries == max_retries - 1:
                        return {"error": f"Max retries reached. Last error: {str(e)}"}
                
                retries += 1
                if retries < max_retries:
                    # Exponential backoff: delay * 2^(retries-1) + jitter
                    # Use a broader jitter range to better distribute load
                    wait_time = min(delay * (2 ** (retries - 1)), max_delay) + random.uniform(1, 10)
                    print(f"Retryable error in {func.__name__}. Attempt {retries}/{max_retries}. Waiting {wait_time:.2f}s...\nResult: {result}")
                    time.sleep(wait_time)
            return {"error": "Max retries reached. No valid result found."}

        return wrapper

    return decorator


class SearchToolkit:
    r"""A class representing a toolkit for web search.

    This class provides methods for searching information on the web using
    Google (via the Serper API) and Wikipedia.
    """
    def __init__(self, llm_config):
        self.llm_config = llm_config

    _client: OpenAI = None
    @property
    def client(self) -> OpenAI:
        llm_config = {"api_key": self.llm_config['api_key'],
                      "base_url": self.llm_config['base_url']
                      }
        """Cached ChatOpenAI client instance."""
        if self._client is None:
            self._client = OpenAI(**llm_config)
        return self._client

    @retry()
    @format_check()
    def search_wiki_history_url(self, query: str) -> str:
        r"""Search for the relevant URL of an old/historical Wikipedia page.

        Args:
            query (str): The task/question to ask about the old/historical Wikipedia page search

        Returns:
            str: The URL of the expected Wikipedia page.
        """
        full_response = ""

        completion = self.client.chat.completions.create(
            extra_headers={'Content-Type': 'application/json',
                           'Authorization': 'Bearer %s' % self.llm_config['api_key']},
            model=self.llm_config['model'],
            messages=[
                {
                    "role": "system",
                    "content": [
                        {"type": "text",
                         "text": """
                         **System Prompt:**
                        You are a highly specialized and honest Information Extraction Agent. Your sole purpose is to analyze a user's `task_prompt` and extract key information based on a predefined schema. You must strictly adhere to the output format.
                        ### **Schema & Rules**
                        You must extract information and format it into a single, valid JSON object.                        
                        **JSON Schema:**
                        * `subject`: (String, **Required**) The primary topic, theme, or entity of the prompt.
                        * `year`: (Integer, Optional) The 4-digit year.
                        * `month`: (Integer, Optional) The numeric month of the year (1-12). Default is 12.
                        * `day`: (Integer, Optional) The numeric day of the month (1-31). Default is 31.                 
                        **Processing Logic:**
                        1.  **Subject Identification**: Always identify and extract the `subject`. This field must be present in the output.
                        2.  **Date Inference**:
                            * **Contextual Date**: All date calculations must be based on the current date: **2025-08-12**.
                            * **Absolute Dates**: Extract explicit dates like "November 30, 2024".
                            * **Relative Dates**: Accurately resolve relative expressions. For example:
                                * "latest 2022" -> `2022-12-31`
                                * "as of August 2023" -> `2023-08-31`
                                * "before 2020" -> `2019-12-31`
                                * "earliest 2023" -> `2023-1-1`
                        3.  **Output Generation**:
                            * Construct a single JSON object containing the extracted fields.
                            * If a date component (`year`, `month`, or `day`) cannot be reasonably determined from the prompt, its corresponding key **MUST be omitted** from the final JSON object.
                            * Your final response must contain **ONLY the JSON object** and no other text, explanation, or commentary.
                        ### **Examples**                        
                        **Input (`query`)**: "Find research papers about LLMs published around November 30, 2024."
                        **Output format (MUST be strictly followed)**:
                        {
                          "subject": "Research papers about LLMs",
                          "year": 2024,
                          "month": 11,
                          "day": 30
                        }
                         """},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": query}
                    ],
                },
            ],
            temperature=self.llm_config.get('temperature', 0.0),
            stream=True,
            stream_options={"include_usage": True},
        )

        # Process the streaming response for this chunk
        for response_chunk in completion:
            if response_chunk.choices:
                delta = response_chunk.choices[0].delta
                if hasattr(delta, "content") and delta.content:
                    try:
                        full_response += delta.content
                    except Exception as ex:
                        pass
        print(f'full_response:{full_response}')
        dict4wiki = self.process_llm_output(full_response)
        if not dict4wiki:
            return f"Error: Could not parse LLM output into a valid search dictionary. Output: {full_response}"

        subject = dict4wiki.get("subject", query)
        year = dict4wiki.get("year", datetime.now().year)
        month = dict4wiki.get("month", 1)
        day = dict4wiki.get("day", 1)

        url = self.get_wikipedia_url_for_date(subject, year, month, day)

        if url is None:
            title = self.get_wikipedia_article_title(subject)
            url = self.get_wikipedia_url_for_date(title, year, month, day)
        else:
            title = subject

        print(f"The corresponding URL is: {url}, the title of the wikipedia page is: {title}")
        return f"The corresponding URL is: {url}, the title of the wikipedia page is: {title}"

    @format_check()
    def process_llm_output(self, input_str):
        """
        This function takes a string in one of two formats and converts it into a Python dictionary.

        It handles two cases:
        1. A string containing a JSON object enclosed in ```json ... ```.
        2. A string that is a plain JSON object.

        Args:
          input_str: The string to be converted.

        Returns:
          A dictionary representation of the input string, or None if parsing fails.
        """
        # Clean the string by removing leading/trailing whitespace.
        cleaned_str = input_str.strip()

        # Case 1: If the string is enclosed in markdown-style code fences, remove them.
        if cleaned_str.startswith("```json"):
            # Remove the starting '```json\n' and the ending '```'
            cleaned_str = cleaned_str.replace("```json\n", "").replace("\n```", "").strip()

        # Now, the string should be a valid JSON object.
        # We use a try-except block to handle potential errors during parsing.
        try:
            # Use json.loads() to parse the cleaned string into a dictionary.
            # 'loads' stands for 'load string'.
            return json.loads(cleaned_str)
        except json.JSONDecodeError as e:
            # If the string is not valid JSON, print an error and return None.
            print(f"Error decoding JSON: {e}")
            return None

    @format_check()
    def get_wikipedia_url_at_timestamp(self, page_title: str, target_datetime: datetime, proxies: dict = None):
        """
        Core function: Gets the URL for the last revision of a Wikipedia page at or before a precise timestamp.

        Args:
            page_title (str): The title of the Wikipedia page.
            target_datetime (datetime): The target date and time.
            proxies (dict, optional): A dictionary for proxy configuration. Defaults to None.

        Returns:
            str: A permalink URL to the specific revision, or None if not found.
        """
        API_URL = "https://en.wikipedia.org/w/api.php"
        headers = {'User-Agent': 'MyURLFetcher/1.0 (https://example.com/mybot)'}
        timestamp_str = target_datetime.strftime('%Y-%m-%dT%H:%M:%SZ')

        params = {
            "action": "query", "prop": "revisions", "titles": page_title,
            "rvlimit": "1", "rvdir": "older", "rvstart": timestamp_str, "format": "json"
        }

        try:
            print(f"Searching for a version of '{page_title}' on or before {target_datetime.strftime('%Y-%m-%d')}...")
            try:
                response = requests.get(API_URL, params=params, headers=headers, proxies=proxies, timeout=300)
                if response.status_code != 200 and response.status_code != 404:
                    raise requests.RequestException(f"Status code {response.status_code}")
            except requests.RequestException as e:
                print(f"Direct request failed for {page_title}: {e}. Fallback to ScrapingDog...")
                response = requests.get(
                    "https://api.scrapingdog.com/scrape",
                    params={
                        "api_key": os.environ.get("SCRAPINGDOG_API_KEY"),
                        "url": API_URL + "?" + urllib.parse.urlencode(params),
                        "dynamic": "false",
                    },
                    timeout=300
                )
            response.raise_for_status()
            data = response.json()

            pages = data.get("query", {}).get("pages", {})
            page_id = next(iter(pages))

            if page_id == "-1" or "revisions" not in pages[page_id]:
                print(f"Info: No revisions found for '{page_title}' on or before the specified date.")
                return None

            revision_id = pages[page_id]["revisions"][0]["revid"]
            encoded_title = requests.utils.quote(page_title)
            permalink = f"https://en.wikipedia.org/w/index.php?title={encoded_title}&oldid={revision_id}"

            print(f"Success! Found URL for revision ID: {revision_id}")
            return permalink

        except requests.exceptions.RequestException as e:
            print(f"A network error occurred: {e}")
            return None
        except Exception as e:
            print(f"An error occurred while processing the response: {e}")
            return None

    @format_check()
    def get_wikipedia_url_for_date(self, page_title: str, year: int, month: int = 12, day: int = 31):
        """
        Convenience function: Gets the URL by year, with optional month and day.
        It safely handles invalid days (e.g., day=30 for February).

        Args:
            page_title (str): The title of the Wikipedia page.
            year (int): The year (e.g., 2023).
            month (int, optional): The month (1-12).
            day (int, optional): The day (1-31).
            proxies (dict, optional): Proxy configuration.

        Returns:
            str: A permalink URL to the specific revision, or None on failure.
        """

        proxies = {
            'http': "http",
            'https': "https"
        }

        if not 1 <= month <= 12:
            print(f"Error: Invalid month '{month}'. Please use a number between 1 and 12.")
            return None

        # Safely determine the actual day to use
        last_day_of_month = calendar.monthrange(year, month)[1]
        actual_day = day
        if day > last_day_of_month:
            actual_day = last_day_of_month
            print(
                f"Info: Day '{day}' is invalid for the given month. Using the last day of the month instead: '{actual_day}'.")

        # Create a datetime object for the last moment of that day
        target_dt = datetime(year, month, actual_day, 23, 59, 59)

        print(f"Query configuration: Year={year}, Month={month}, Day={actual_day} (End of day)")

        return self.get_wikipedia_url_at_timestamp(page_title, target_dt, proxies)

    @format_check()
    def get_wikipedia_article_title(self, keyword: str) -> str:
        """
        Searches for a keyword on Wikipedia and returns the exact title of the
        resulting article page without using the Wikipedia API.

        Args:
            keyword: The search term.

        Returns:
            The exact article title as listed on the Wikipedia page,
            or an informational message if not found.
        """
        if not keyword:
            return "Please provide a keyword to search."

        search_url = "https://en.wikipedia.org/w/index.php"
        params = {
            "search": keyword
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }

        try:
            # The requests library automatically handles redirects
            try:
                response = requests.get(search_url, params=params, headers=headers, timeout=10)
                if response.status_code != 200 and response.status_code != 404:
                    raise requests.RequestException(f"Status code {response.status_code}")
            except requests.RequestException as e:
                print(f"Direct request failed for {keyword}: {e}. Fallback to ScrapingDog...")
                response = requests.get(
                    "https://api.scrapingdog.com/scrape",
                    params={
                        "api_key": os.environ.get("SCRAPINGDOG_API_KEY"),
                        "url": search_url + "?" + urllib.parse.urlencode(params),
                        "dynamic": "false",
                        "timeout": "10"
                    },
                    timeout=300
                )
            response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)

            soup = BeautifulSoup(response.text, 'html.parser')

            # The main title of a Wikipedia article is in an <h1> tag with the id 'firstHeading'
            heading_tag = soup.find('h1', id='firstHeading')

            if heading_tag:
                title = heading_tag.get_text()
                # If the page is a search results page, the heading will be "Search results"
                if title.lower() == "search results":
                    # Try to find the title of the first search result instead
                    first_result = soup.find('div', class_='mw-search-result-heading')
                    if first_result and first_result.a:
                        return first_result.a.get_text()
                    else:
                        return f"No direct article found for '{keyword}'."
                else:
                    return title
            else:
                return f"Could not determine the article title for '{keyword}'. The page structure may have changed."

        except requests.exceptions.RequestException as e:
            return f"An error occurred during the request: {e}"

    @retry()
    @format_check()
    def search_wiki(self, entity: str) -> str:
        r"""Search the entity in WikiPedia and return the summary of the
            required page, containing factual information about
            the given entity.

        Args:
            entity (str): The entity to be searched.

        Returns:
            str: The search result. If the page corresponding to the entity
                exists, return the summary of this entity in a string.
        """
        import wikipedia
        print(f"start search_wiki")
        result: str

        # Match to the most likely entry on Wikipedia
        entity = self.get_wikipedia_article_title(entity)
        print('matched entity:', entity)

        try:
            result = wikipedia.summary(entity, sentences=5, auto_suggest=False)
        except wikipedia.exceptions.DisambiguationError as e:
            result = wikipedia.summary(
                e.options[0], sentences=5, auto_suggest=False
            )
        except wikipedia.exceptions.PageError:
            result = (
                "There is no page in Wikipedia corresponding to entity "
                f"{entity}, please specify another word to describe the"
                " entity to be searched."
            )
        except wikipedia.exceptions.WikipediaException as e:
            result = f"An exception occurred during the search: {e}"
        print(f"result of search_wiki: {result}")
        return result

    @retry(max_retries=10, delay=5, max_delay=60)
    def search_google(
            self, query: str
    ) -> List[Dict[str, Any]]:
        r"""Use Serper API to search information for the given query.

        Args:
            query (str): The query to be searched.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries where each dictionary
            represents a website.
                Each dictionary contains the following keys:
                - 'result_id': A number in order.
                - 'title': The title of the website.
                - 'description': A brief description of the website.
                - 'long_description': More detail of the website.
                - 'url': The URL of the website.
        """
        SERPER_API_KEY = os.getenv("SERPER_API_KEY")
        if not SERPER_API_KEY:
            error_msg = ("Serper API key is missing. "
                         "Please set SERPER_API_KEY in your environment.")
            print(f"Error: {error_msg}")
            return [{"error": error_msg}]

        url = "https://google.serper.dev/search"
        
        payload = json.dumps({
            "q": query,
            "num": 3
        })
        
        headers = {
            'X-API-KEY': SERPER_API_KEY,
            'Content-Type': 'application/json'
        }
        
        responses = []
        
        try:
            response = requests.request("POST", url, headers=headers, data=payload, timeout=10)
            status_code = response.status_code
            
            if status_code != 200:
                 # Identify if the error is retryable (429, 503)
                 is_retryable = status_code in [429, 503] or status_code >= 500
                 error_msg = f"serper search failed. status: {status_code}, message: {response.text}"
                 print(f"Error: {error_msg}, retryable: {is_retryable}")
                 return [{"error": error_msg, "retryable": is_retryable}]

            data = response.json()
            
            if "organic" in data:
                search_items = data["organic"]
                
                for i, search_item in enumerate(search_items, start=1):
                    title = search_item.get("title")
                    snippet = search_item.get("snippet")
                    link = search_item.get("link")
                    
                    # Serper doesn't typically provide OpenGraph description in the standard list
                    long_description = "N/A"

                    result_dict = {
                        "result_id": i,
                        "title": title,
                        "description": snippet,
                        "long_description": long_description,
                        "url": link,
                    }
                    responses.append(result_dict)
            else:
                error_msg = f"serper search failed. 'organic' not in data: {data}"
                print(f"Error: {error_msg}")
                return [{"error": error_msg, "retryable": True}]

        except Exception as e:
            # Network errors are retryable
            error_msg = f"serper search failed. error: {str(e)}"
            print(f"Error: {error_msg}")
            return [{"error": error_msg, "retryable": True}]

        print(f'serper_search_google execute result = {responses}')
        return responses
