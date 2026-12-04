"""Thin wrapper around the Gemini API: search, read pages, return JSON.

Tools (Google Search, URL context) return free text, so each tool call is
followed by a second, tool-free call that converts the text into a schema.
That two-step pattern works on every Gemini model.
"""
import threading
import time
from typing import List, Optional, Tuple, Type

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

import config


class Usage:
    """Running token and call counts for one pipeline run."""

    def __init__(self):
        self._lock = threading.Lock()
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self.search_calls = 0
        self.url_calls = 0

    def add(self, response, search=False, url=False):
        meta = getattr(response, "usage_metadata", None)
        with self._lock:
            self.calls += 1
            self.search_calls += int(search)
            self.url_calls += int(url)
            if meta:
                self.input_tokens += meta.prompt_token_count or 0
                # Thinking tokens are billed as output.
                self.output_tokens += (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)

    def as_dict(self):
        return {
            "model_calls": self.calls,
            "search_calls": self.search_calls,
            "url_read_calls": self.url_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


class Gemini:
    def __init__(self, api_key: str, fast_model: str, smart_model: str):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Add it to the .env file.")
        self.client = genai.Client(api_key=api_key)
        self.fast_model = fast_model
        self.smart_model = smart_model
        self.usage = Usage()

    # ---- low level -------------------------------------------------------
    def _call(self, model: str, prompt: str, cfg: types.GenerateContentConfig, search=False, url=False):
        delay = 5
        for attempt in range(5):
            try:
                response = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
                self.usage.add(response, search=search, url=url)
                return response
            except (errors.ClientError, errors.ServerError) as exc:
                retryable = isinstance(exc, errors.ServerError) or getattr(exc, "code", None) == 429
                if not retryable or attempt == 4:
                    raise
                time.sleep(delay)
                delay *= 2

    @staticmethod
    def _sources(response) -> List[dict]:
        found, seen = [], set()
        for cand in response.candidates or []:
            gm = cand.grounding_metadata
            for chunk in (gm.grounding_chunks if gm and gm.grounding_chunks else []):
                if chunk.web and chunk.web.uri and chunk.web.uri not in seen:
                    seen.add(chunk.web.uri)
                    found.append({"title": chunk.web.title or chunk.web.domain or chunk.web.uri, "url": chunk.web.uri})
            um = cand.url_context_metadata
            for item in (um.url_metadata if um and um.url_metadata else []):
                if item.retrieved_url and item.retrieved_url not in seen:
                    seen.add(item.retrieved_url)
                    found.append({"title": item.retrieved_url, "url": item.retrieved_url,
                                  "status": str(item.url_retrieval_status)})
        return found

    # ---- public helpers --------------------------------------------------
    def search(self, prompt: str) -> Tuple[str, List[dict]]:
        """Answer a prompt using Google Search grounding."""
        cfg = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())], temperature=0.2)
        response = self._call(self.fast_model, prompt, cfg, search=True)
        return response.text or "", self._sources(response)

    def read_urls(self, prompt: str) -> Tuple[str, List[dict]]:
        """Answer a prompt that contains URLs, letting Gemini fetch those pages."""
        cfg = types.GenerateContentConfig(tools=[types.Tool(url_context=types.UrlContext())], temperature=0.2)
        response = self._call(self.fast_model, prompt, cfg, url=True)
        return response.text or "", self._sources(response)

    def to_json(self, prompt: str, schema: Type[BaseModel], smart: bool = False) -> BaseModel:
        """Return a validated pydantic object matching `schema`."""
        cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema, temperature=0.1)
        model = self.smart_model if smart else self.fast_model
        response = self._call(model, prompt, cfg)
        if isinstance(response.parsed, schema):
            return response.parsed
        return schema.model_validate_json(response.text)

    def write(self, prompt: str, smart: bool = True) -> str:
        cfg = types.GenerateContentConfig(temperature=0.3)
        response = self._call(self.smart_model if smart else self.fast_model, prompt, cfg)
        return response.text or ""

    def list_models(self) -> List[str]:
        names = []
        for m in self.client.models.list():
            if "generateContent" in (m.supported_actions or []):
                names.append(m.name.replace("models/", ""))
        return sorted(names)
