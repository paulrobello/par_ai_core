"""Tests for search_utils module"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest
import requests
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from youtube_transcript_api import FetchedTranscript, FetchedTranscriptSnippet

from par_ai_core.search_utils import (
    SearchResult,
    brave_search,
    jina_search,
    keenable_search,
    reddit_search,
    serper_search,
    tavily_search,
    youtube_get_comments,
    youtube_get_transcript,
    youtube_get_video_id,
    youtube_search,
)


def test_youtube_get_video_id():
    """Test extracting video IDs from various YouTube URL formats."""
    test_cases = [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("invalid_url", None),
    ]

    for url, expected in test_cases:
        assert youtube_get_video_id(url) == expected


@pytest.mark.parametrize("days", [-1, 0, 7])
def test_youtube_search_days_validation(days):
    """Test days parameter validation in youtube_search."""
    if days < 0:
        with pytest.raises(ValueError, match="days parameter must be >= 0"):
            youtube_search("test query", days=days)
    else:
        with patch("googleapiclient.discovery.build") as mock_build:
            mock_youtube = MagicMock()
            mock_build.return_value = mock_youtube
            mock_youtube.search().list().execute.return_value = {"items": []}

            result = youtube_search("test query", days=days)
            assert isinstance(result, list)

            # Verify date filtering
            if days > 0:
                expected_date = date.today() - timedelta(days=days)
                # Get the actual call arguments
                assert mock_youtube.search.called
                assert mock_youtube.search().list.called
                call_kwargs = mock_youtube.search().list.call_args[1]
                assert "publishedAfter" in call_kwargs
                assert expected_date.strftime("%Y-%m-%dT%H:%M:%SZ") in call_kwargs["publishedAfter"]


@patch("tavily.TavilyClient")
def test_tavily_search(mock_tavily):
    """Test Tavily search functionality."""
    mock_results = [
        {
            "title": "Test Title",
            "url": "https://example.com",
            "content": "Test content",
        }
    ]
    mock_tavily.return_value.search.return_value = {"results": mock_results}

    results = tavily_search("test query", max_results=1)
    assert len(results) == 1
    assert results[0]["title"] == "Test Title"
    assert results[0]["url"] == "https://example.com"
    assert results[0]["content"] == "Test content"
    mock_tavily.return_value.search.assert_called_once_with(
        "test query",
        max_results=1,
        topic="general",
        days=3,
        include_raw_content=True,
    )


@patch("langchain_community.utilities.brave_search.BraveSearchWrapper")
def test_brave_search(mock_brave):
    """Test Brave search functionality."""
    mock_results = [
        {
            "title": "Test Title",
            "link": "https://example.com",
            "snippet": "Test snippet",
        }
    ]
    mock_brave.return_value.run.return_value = json.dumps(mock_results)

    with patch.dict(os.environ, {"BRAVE_API_KEY": "test_key"}):
        # Test basic search
        results = brave_search("test query", max_results=1)
        assert len(results) == 1
        assert results[0]["title"] == "Test Title"
        assert results[0]["url"] == "https://example.com"
        assert results[0]["content"] == "Test snippet"

        # Test with days parameter
        results = brave_search("test query", days=7, max_results=1)
        assert len(results) == 1

        # Test with scraping enabled
        with patch("par_ai_core.web_tools.fetch_url_and_convert_to_markdown") as mock_fetch:
            mock_fetch.return_value = ["Scraped content"]
            results = brave_search("test query", max_results=1, scrape=True)
            assert results[0]["raw_content"] == "Scraped content"

        # Test with negative days
        with pytest.raises(ValueError, match="days parameter must be >= 0"):
            brave_search("test query", days=-1)


@patch("langchain_community.utilities.GoogleSerperAPIWrapper")
def test_serper_search(mock_serper):
    """Test Google Serper search functionality."""
    # Test organic search
    mock_results = [
        {
            "title": "Test Title",
            "link": "https://example.com",
            "snippet": "Test snippet",
        }
    ]
    mock_serper.return_value.results.return_value = {"search": mock_results}

    results = serper_search("test query", max_results=1)
    assert len(results) == 1
    assert results[0]["title"] == "Test Title"
    assert results[0]["url"] == "https://example.com"
    assert results[0]["content"] == "Test snippet"
    assert results[0]["raw_content"] == ""

    # Test news search
    mock_news_results = {
        "news": [
            {
                "title": "News Title",
                "link": "https://news.com",
                "snippet": "News snippet",
                "section": "News section",
            }
        ]
    }
    mock_serper.return_value.results.return_value = mock_news_results

    results = serper_search("test query", search_type="news", days=7, max_results=1)
    assert len(results) == 1
    assert results[0]["title"] == "News Title"
    assert results[0]["content"] == "News snippet"

    # Test with scraping enabled
    mock_serper.return_value.results.return_value = {"search": mock_results}  # Reset mock response
    with patch("par_ai_core.web_tools.fetch_url_and_convert_to_markdown") as mock_fetch:
        mock_fetch.return_value = ["Scraped content"]
        results = serper_search("test query", max_results=1, scrape=True)
        assert len(results) == 1
        assert results[0]["raw_content"] == "Scraped content"

    # Test with negative days
    with pytest.raises(ValueError, match="days parameter must be >= 0"):
        serper_search("test query", days=-1)


def _fetched_transcript(*texts: str) -> FetchedTranscript:
    return FetchedTranscript(
        snippets=[FetchedTranscriptSnippet(text=text, start=float(i), duration=1.0) for i, text in enumerate(texts)],
        video_id="test_id",
        language="English",
        language_code="en",
        is_generated=False,
    )


@pytest.mark.parametrize(("languages", "expected_languages"), [(None, ["en"]), (["fr", "en"], ["fr", "en"])])
@patch("youtube_transcript_api.YouTubeTranscriptApi", autospec=True)
def test_youtube_get_transcript(mock_transcript_api, languages, expected_languages):
    """Fetch captions via the current instance API and preserve plain-text output."""
    mock_transcript_api.return_value.fetch.return_value = _fetched_transcript("Hello", "World", "Test\nNewline")

    assert youtube_get_transcript("test_id", languages=languages) == "Hello World Test Newline"
    mock_transcript_api.return_value.fetch.assert_called_once_with("test_id", languages=expected_languages)


@patch("googleapiclient.discovery.build")
def test_youtube_get_comments(mock_build):
    """Test fetching YouTube video comments."""
    mock_youtube = MagicMock()
    mock_build.return_value = mock_youtube

    # Test basic comments
    mock_response = {
        "items": [
            {
                "snippet": {"topLevelComment": {"snippet": {"textDisplay": "Top comment"}}},
                "replies": {"comments": [{"snippet": {"textDisplay": "Reply comment"}}]},
            }
        ],
        "nextPageToken": None,
    }
    mock_youtube.commentThreads().list().execute.return_value = mock_response

    comments = youtube_get_comments(mock_youtube, "test_video_id")
    assert len(comments) == 2
    assert comments[0] == "Top comment"
    assert comments[1] == "    - Reply comment"

    # Test pagination
    mock_response_with_next = {
        "items": [
            {
                "snippet": {"topLevelComment": {"snippet": {"textDisplay": "Comment 1"}}},
                "replies": {},
            }
        ],
        "nextPageToken": "next_token",
    }
    mock_response_next_page = {
        "items": [
            {
                "snippet": {"topLevelComment": {"snippet": {"textDisplay": "Comment 2"}}},
                "replies": {},
            }
        ],
    }

    # Set up the mock for pagination
    mock_list = mock_youtube.commentThreads().list
    mock_list.return_value.execute.side_effect = [mock_response_with_next]
    mock_youtube.commentThreads().list_next.return_value.execute.side_effect = [mock_response_next_page]
    comments = youtube_get_comments(mock_youtube, "test_video_id")
    assert len(comments) == 2
    assert comments[0] == "Comment 1"
    assert comments[1] == "Comment 2"

    # Test error handling
    mock_youtube.commentThreads().list().execute.side_effect = Exception("API Error")
    comments = youtube_get_comments(mock_youtube, "test_video_id")
    assert comments == []


@patch("par_ai_core.search_utils.requests.get")
def test_jina_search(mock_get):
    """Test Jina search functionality."""
    mock_response = {
        "data": [
            {
                "title": "Test Title",
                "url": "https://example.com",
                "description": "Test description",
                "content": "Test content",
            }
        ]
    }
    mock_get.return_value.status_code = 200
    mock_get.return_value.json.return_value = mock_response

    with patch.dict(os.environ, {"JINA_API_KEY": "test_key"}):
        results = jina_search("test query", max_results=1)
        assert len(results) == 1
        assert results[0]["title"] == "Test Title"
        assert results[0]["url"] == "https://example.com"
        assert results[0]["content"] == "Test description"
        assert results[0]["raw_content"] == "Test content"

        # Verify API call
        mock_get.assert_called_once()
        args, kwargs = mock_get.call_args
        assert "https://s.jina.ai/" in args[0]
        assert kwargs["headers"]["Authorization"] == "Bearer test_key"


@patch("par_ai_core.search_utils.requests.get")
def test_jina_search_error(mock_get):
    """Test Jina search error handling via raise_for_status."""
    mock_response = MagicMock()
    mock_response.status_code = 400
    mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("400 Client Error")
    mock_get.return_value = mock_response

    with (
        patch.dict(os.environ, {"JINA_API_KEY": "test_key"}),
        pytest.raises(requests.exceptions.HTTPError),
    ):
        jina_search("test query")


@patch("googleapiclient.discovery.build")
@patch("youtube_transcript_api.YouTubeTranscriptApi", autospec=True)
def test_youtube_search_with_transcript_and_summary(mock_transcript_api, mock_build):
    """Test YouTube search with transcript and summary functionality."""
    mock_youtube = MagicMock()
    mock_build.return_value = mock_youtube

    # Mock search response
    mock_response = {
        "items": [
            {
                "id": {"videoId": "test_id"},
                "snippet": {
                    "title": "Test Title",
                    "publishedAt": "2024-01-01T00:00:00Z",
                    "channelId": "test_channel",
                    "description": "Test description",
                },
            }
        ]
    }
    mock_youtube.search().list().execute.return_value = mock_response

    mock_transcript_api.return_value.fetch.return_value = _fetched_transcript("Test\ntranscript")

    # Mock LLM for summary
    mock_llm = MagicMock(spec=BaseChatModel)
    mock_llm.name = "test_llm"
    mock_llm.invoke.return_value = AIMessage(content="Summary of transcript")

    results = youtube_search(
        "test query",
        max_results=1,
        fetch_transcript=True,
        summarize_llm=mock_llm,
    )

    assert len(results) == 1
    assert results[0]["title"] == "Test Title"
    assert "Summary of transcript" in results[0]["content"]
    assert results[0]["raw_content"] == "Test transcript"
    mock_transcript_api.return_value.fetch.assert_called_once_with("test_id", languages=["en"])


@patch("googleapiclient.discovery.build")
def test_youtube_search_with_summarizer_callable(mock_build):
    """ARC-014: ``summarizer`` callable decouples search from the LLM config stack."""
    mock_youtube = MagicMock()
    mock_build.return_value = mock_youtube
    mock_response = {
        "items": [
            {
                "id": {"videoId": "test_id"},
                "snippet": {
                    "title": "Test Title",
                    "publishedAt": "2024-01-01T00:00:00Z",
                    "channelId": "test_channel",
                    "description": "Test description",
                },
            }
        ]
    }
    mock_youtube.search().list().execute.return_value = mock_response

    with patch("par_ai_core.search_utils.youtube_get_transcript", return_value="Test transcript"):
        results = youtube_search(
            "test query",
            max_results=1,
            fetch_transcript=True,
            summarizer=lambda text: f"SUMMARIZED:{text}",
        )

        assert len(results) == 1
        assert "SUMMARIZED:Test transcript" in results[0]["content"]
        assert results[0]["raw_content"] == "Test transcript"


@patch("googleapiclient.discovery.build")
def test_youtube_search_with_comments(mock_build):
    """Test YouTube search with comments functionality."""
    mock_youtube = MagicMock()
    mock_build.return_value = mock_youtube

    # Mock search response
    mock_response = {
        "items": [
            {
                "id": {"videoId": "test_id"},
                "snippet": {
                    "title": "Test Title",
                    "publishedAt": "2024-01-01T00:00:00Z",
                    "channelId": "test_channel",
                    "description": "Test description",
                },
            }
        ]
    }
    mock_youtube.search().list().execute.return_value = mock_response

    with patch("par_ai_core.search_utils.youtube_get_comments", return_value=["Comment 1", "Comment 2"]):
        results = youtube_search("test query", max_results=1, max_comments=2)

        assert len(results) == 1
        assert "Comment 1" in results[0]["content"]
        assert "Comment 2" in results[0]["content"]


@patch("youtube_transcript_api.YouTubeTranscriptApi", autospec=True)
def test_youtube_get_transcript_error(mock_transcript_api):
    """Test YouTube transcript fetching error handling."""
    mock_transcript_api.return_value.fetch.side_effect = Exception("Transcript error")

    with pytest.raises(Exception, match="Transcript error"):
        youtube_get_transcript("test_video_id")


@patch("praw.Reddit")
def test_reddit_search_subreddit_fallback(mock_reddit):
    """Test Reddit search with subreddit fallback."""
    mock_subreddit = MagicMock()
    # Set up the mock submission
    mock_submission = MagicMock()
    mock_submission.title = "Test Title"
    mock_submission.url = "https://example.com"
    mock_submission.selftext = "Test content"
    mock_author = MagicMock()
    mock_author.name = "TestAuthor"
    mock_submission.author = mock_author
    mock_submission.score = 100

    # Configure the mock subreddit's behavior
    mock_subreddit.search.return_value = [mock_submission]
    mock_subreddit.hot.return_value = [mock_submission]
    mock_subreddit.new.return_value = [mock_submission]
    mock_subreddit.controversial.return_value = [mock_submission]

    # Configure the Reddit client mock
    mock_reddit.return_value.subreddit.return_value = mock_subreddit

    with patch.dict(
        os.environ,
        {
            "REDDIT_CLIENT_ID": "test_id",
            "REDDIT_CLIENT_SECRET": "test_secret",
            "REDDIT_USERNAME": "test_user",
            "REDDIT_PASSWORD": "test_pass",
        },
    ):
        # Test subreddit fallback
        results = reddit_search("test query", subreddit="nonexistent")
        assert len(results) == 1
        assert results[0]["title"] == "Test Title"

        # Test hot posts
        results = reddit_search("hot", subreddit="all")
        assert len(results) == 1

        # Test new posts
        results = reddit_search("new", subreddit="all")
        assert len(results) == 1

        # Test controversial posts
        results = reddit_search("controversial", subreddit="all")
        assert len(results) == 1

        # Test with deleted author
        mock_submission.author = None
        results = reddit_search("test query")
        assert len(results) == 1
        assert "Unknown" in results[0]["raw_content"]


@patch("praw.Reddit")
def test_reddit_search(mock_reddit):
    """Test Reddit search functionality."""
    mock_submission = MagicMock()
    mock_submission.title = "Test Title"
    mock_submission.url = "https://example.com"
    mock_submission.selftext = "Test content"
    mock_submission.author = MagicMock()
    mock_submission.author.name = "TestAuthor"
    mock_submission.score = 100

    mock_subreddit = MagicMock()
    mock_subreddit.search.return_value = [mock_submission]
    mock_reddit.return_value.subreddit.return_value = mock_subreddit

    with patch.dict(
        os.environ,
        {
            "REDDIT_CLIENT_ID": "test_id",
            "REDDIT_CLIENT_SECRET": "test_secret",
            "REDDIT_USERNAME": "test_user",
            "REDDIT_PASSWORD": "test_pass",
        },
    ):
        results = reddit_search("test query", max_results=1)
        assert len(results) == 1
        assert results[0]["title"] == "Test Title"
        assert results[0]["url"] == "https://example.com"
        assert results[0]["content"] == "Test content"


@patch("langchain_community.utilities.GoogleSerperAPIWrapper")
def test_serper_search_wires_days_to_tbs(mock_serper):
    """QA-010: ``days`` must drive Serper's ``tbs`` freshness filter (was ignored)."""
    mock_serper.return_value.results.return_value = {"search": []}

    serper_search("test query", days=7, max_results=1)
    assert mock_serper.call_args.kwargs.get("tbs") == "qdr:w"

    serper_search("test query", days=1, max_results=1)
    assert mock_serper.call_args.kwargs.get("tbs") == "qdr:d"

    serper_search("test query", days=0, max_results=1)
    assert mock_serper.call_args.kwargs.get("tbs") is None

    # search_type is forwarded as the wrapper's ``type`` argument.
    serper_search("test query", search_type="news", max_results=1)
    assert mock_serper.call_args.kwargs.get("type") == "news"


def test_youtube_search_passes_max_comments(monkeypatch):
    """QA-011: youtube_search must forward max_comments to youtube_get_comments."""
    built = MagicMock()
    monkeypatch.setattr("googleapiclient.discovery.build", built, raising=False)
    mock_response = {
        "items": [
            {
                "id": {"videoId": "vid1"},
                "snippet": {
                    "title": "T",
                    "publishedAt": "2024-01-01T00:00:00Z",
                    "channelId": "c",
                    "description": "d",
                },
            }
        ]
    }
    built.return_value.search().list().execute.return_value = mock_response

    with patch("par_ai_core.search_utils.youtube_get_comments", return_value=[]) as mock_comments:
        youtube_search("test query", max_results=1, max_comments=50)
        mock_comments.assert_called_once()
        assert mock_comments.call_args.kwargs.get("max_results") == 50


def test_search_result_dict_compatibility():
    """SearchResult must support dict-style access for backward compat (ARC-014)."""
    sr = SearchResult(title="T", url="https://example.com", content="C", raw_content="R", score=0.9)

    # __getitem__
    assert sr["title"] == "T"
    assert sr["url"] == "https://example.com"
    assert sr["content"] == "C"
    assert sr["raw_content"] == "R"
    assert sr["score"] == 0.9

    # KeyError on unknown key
    with pytest.raises(KeyError):
        sr["nonexistent"]

    # __contains__
    assert "title" in sr
    assert "url" in sr
    assert "nonexistent" not in sr

    # get with default
    assert sr.get("title") == "T"
    assert sr.get("nonexistent") is None
    assert sr.get("nonexistent", "fallback") == "fallback"

    # keys / values / items
    assert set(sr.keys()) == {"title", "url", "content", "raw_content", "score"}
    assert dict(sr) == {
        "title": "T",
        "url": "https://example.com",
        "content": "C",
        "raw_content": "R",
        "score": 0.9,
    }
    assert dict(sr.items()) == dict(sr)

    # iteration yields field names (like dict)
    assert sorted(sr) == sorted(["title", "url", "content", "raw_content", "score"])

    # attribute access still works
    assert sr.title == "T"
    assert sr.url == "https://example.com"


def test_web_search_reexported_from_web_tools():
    """web_search must be importable from web_tools (backward-compat re-export, ARC-014)."""
    from par_ai_core.search_utils import web_search as ws_from_search_utils
    from par_ai_core.web_tools import web_search as ws_from_web_tools

    assert ws_from_web_tools is ws_from_search_utils


@patch("par_ai_core.search_utils.requests.post")
def test_keenable_search_keyless(mock_post, monkeypatch):
    """Keenable uses the public endpoint when no API key is set."""
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    mock_post.return_value.json.return_value = {
        "results": [
            {"title": "T", "url": "https://example.com", "snippet": "S"},
            {"title": "D", "url": "https://example.org", "description": "D-desc"},
            {"title": "no url"},
        ]
    }

    results = keenable_search("test query", days=7, max_results=2)

    assert mock_post.call_args.args[0] == "https://api.keenable.ai/v1/search/public"
    assert "X-API-Key" not in mock_post.call_args.kwargs["headers"]
    assert mock_post.call_args.kwargs["json"] == {"query": "test query", "max_results": 2, "published_after": "7d"}
    assert len(results) == 2
    assert results[0].title == "T"
    assert results[0].url == "https://example.com"
    assert results[0].content == "S"
    assert results[1].title == "D"
    assert results[1].url == "https://example.org"
    assert results[1].content == "D-desc"


@patch("par_ai_core.search_utils.requests.post")
def test_keenable_search_with_key_and_validation(mock_post, monkeypatch):
    """A key switches to the keyed endpoint; days and max_results are validated."""
    monkeypatch.setenv("KEENABLE_API_KEY", "test-key")
    mock_post.return_value.json.return_value = {"results": []}

    assert keenable_search("test query") == []
    assert mock_post.call_args.args[0] == "https://api.keenable.ai/v1/search"
    assert mock_post.call_args.kwargs["headers"]["X-API-Key"] == "test-key"
    assert "published_after" not in mock_post.call_args.kwargs["json"]

    with pytest.raises(ValueError, match="days parameter must be >= 0"):
        keenable_search("test query", days=-1)
    with pytest.raises(ValueError, match="max_results parameter must be between 1 and 50"):
        keenable_search("test query", max_results=0)
    with pytest.raises(ValueError, match="max_results parameter must be between 1 and 50"):
        keenable_search("test query", max_results=51)


@patch("par_ai_core.search_utils.requests.post")
def test_keenable_search_null_payload(mock_post, monkeypatch):
    """A null results list or null payload yields no results instead of raising."""
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    mock_post.return_value.raise_for_status.return_value = None

    mock_post.return_value.json.return_value = {"results": None}
    assert keenable_search("test query") == []
    mock_post.return_value.json.return_value = None
    assert keenable_search("test query") == []
