"""Tests for web tools module."""

from __future__ import annotations

import socket
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from bs4 import BeautifulSoup
from rich.console import Console

from par_ai_core.web_tools import (
    GoogleSearchResult,
    ScraperWaitType,
    fetch_url,
    fetch_url_and_convert_to_markdown,
    fetch_url_playwright,
    fetch_url_selenium,
    get_html_element,
    html_to_markdown,
    normalize_url,
    web_search,
)


@pytest.fixture(autouse=True)
def mock_browser_prerequisites(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests mock browser I/O; don't resolve fixture domains or download a driver."""
    resolve = socket.getaddrinfo

    def resolve_fixture(host, port, *args, **kwargs):
        if host in {"example.com", "example1.com", "example2.com", "test.com"}:
            return resolve("93.184.216.34", port, *args, **kwargs)
        return resolve(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve_fixture)
    monkeypatch.setattr("webdriver_manager.chrome.ChromeDriverManager.install", lambda _manager: "/mock/chromedriver")
    # Chrome is mocked below, so constructing a real service (which binds a port)
    # is unnecessary and fails in sandboxed test environments.
    monkeypatch.setattr("selenium.webdriver.chrome.service.Service", MagicMock())


def test_normalize_url():
    """Test URL normalization with various parameters."""
    test_cases = [
        # (input_url, strip_fragment, strip_query, strip_slash, expected)
        ("https://example.com/path/#frag", True, False, False, "https://example.com/path/"),
        ("https://example.com/path/?q=1", False, True, False, "https://example.com/path/"),
        ("https://example.com/path/", False, False, True, "https://example.com/path"),
        ("https://example.com/path//", False, False, True, "https://example.com/path//".rstrip("/")),
        ("https://example.com/path?q=1#frag", True, True, True, "https://example.com/path"),
        ("https://example.com/path/?q=1#frag", True, True, True, "https://example.com/path"),
        ("https://example.com:8080/path?q=1", False, False, False, "https://example.com:8080/path?q=1"),
        ("http://example.com/path/", False, False, False, "http://example.com/path/"),
    ]

    for url, strip_frag, strip_q, strip_slash, expected in test_cases:
        assert normalize_url(url, strip_frag, strip_q, strip_slash) == expected

    # Test default parameters (all stripping enabled)
    assert normalize_url("https://example.com/path/?q=1#frag") == "https://example.com/path"
    assert normalize_url("https://example.com//") == "https://example.com"


def test_google_search_result_model():
    """Test GoogleSearchResult model creation and validation."""
    result = GoogleSearchResult(title="Test Title", link="https://example.com", snippet="Test snippet text")
    assert result.title == "Test Title"
    assert result.link == "https://example.com"
    assert result.snippet == "Test snippet text"


def test_get_html_element():
    """Test extracting text from HTML elements."""
    html = """
    <html>
        <body>
            <h1>Test Header</h1>
            <div class="content">Test Content</div>
            <p>Test Paragraph</p>
        </body>
    </html>
    """
    soup = BeautifulSoup(html, "html.parser")

    assert get_html_element("h1", soup) == "Test Header"
    assert get_html_element("div", soup) == "Test Content"
    assert get_html_element("p", soup) == "Test Paragraph"
    assert get_html_element("nonexistent", soup) == ""


def test_fetch_url_invalid_url():
    """Test fetch_url with invalid URLs."""
    # No scheme (also rejected by the SSRF guard).
    with pytest.raises(ValueError, match="unsafe or non-public URL"):
        fetch_url("example.com")


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:8080/admin",
        "http://127.0.0.1/",
        "chrome://settings",
    ],
)
def test_fetch_url_ssrf_guard(url):
    """SSRF/local-file guard rejects non-public or non-http(s) URLs (SEC-001)."""
    with pytest.raises(ValueError, match="unsafe or non-public URL"):
        fetch_url(url)


def test_fetch_url_ignore_ssl_with_credentials_refused():
    """ignore_ssl=True combined with http_credentials must raise (SEC-002)."""
    with pytest.raises(ValueError, match="credentials"):
        fetch_url(
            "https://example.com",
            ignore_ssl=True,
            http_credentials={"username": "user", "password": "pass"},
        )


@pytest.mark.parametrize("fetch_using", ["playwright", "selenium"])
def test_fetch_url_parameters(fetch_using, monkeypatch):
    """Test fetch_url parameter validation."""
    url = "https://example.com"

    # Mock the browser functions to raise exceptions
    if fetch_using == "playwright":
        monkeypatch.setattr("playwright.async_api.async_playwright", lambda: exec('raise Exception("No playwright")'))
    else:
        monkeypatch.setattr("selenium.webdriver.Chrome", lambda *args, **kwargs: exec('raise Exception("No selenium")'))

    # Test that fetch_url handles exceptions by returning empty string
    result = fetch_url(url, fetch_using=fetch_using, sleep_time=1, timeout=5, verbose=True)
    assert result == [""]  # Should return list with empty string when error occurs


def test_fetch_url_and_convert_to_markdown_parameters(monkeypatch):
    """Test markdown conversion parameter validation."""
    url = "https://example.com"

    # Mock fetch_url to raise an exception
    def mock_fetch(*args, **kwargs):
        raise RuntimeError("Mock fetch error")

    monkeypatch.setattr("par_ai_core.web_tools.fetch_url", mock_fetch)

    with pytest.raises(RuntimeError, match="Mock fetch error"):
        fetch_url_and_convert_to_markdown(
            url,
            include_links=True,
            include_images=True,
            include_metadata=True,
            tags=["test", "example"],
            meta=["description", "keywords"],
            verbose=True,
            console=Console(),
        )


@pytest.mark.asyncio
async def test_web_search_missing_env_vars(monkeypatch):
    """Test web search fails appropriately with missing env vars."""
    # Clear environment variables
    monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CSE_API_KEY", raising=False)

    with pytest.raises(ValueError, match=".*Missing required environment variables.*"):
        web_search("test query", num_results=1)


def test_web_search_default_console():
    """Test web_search uses console_err when no console provided."""
    with patch("langchain_google_community.GoogleSearchAPIWrapper") as mock_search:
        mock_search.return_value.results.return_value = [
            {"title": "Test", "link": "https://test.com", "snippet": "Test snippet"}
        ]
        with patch("par_ai_core.search_utils.console_err") as mock_console:
            # Set required env vars
            with patch.dict(
                "os.environ",
                {"GOOGLE_CSE_ID": "test_id", "GOOGLE_CSE_API_KEY": "test_key"},
            ):
                results = web_search("test query", verbose=True)

                # Verify console_err was used
                mock_console.print.assert_called_once_with("[bold green]Web search:[bold yellow] test query")

                # Verify search results (web_search now returns SearchResult)
                assert len(results) == 1
                assert results[0].title == "Test"
                assert results[0].url == "https://test.com"
                assert results[0].content == "Test snippet"


def test_fetch_url_playwright_success(monkeypatch) -> None:
    """Test successful URL fetch using playwright with proper async mocks."""
    # Set up the browser mock with an async close method.
    # Create an async mock for the page and its methods
    mock_page = AsyncMock()
    mock_page.content.return_value = "<html><body>Test content</body></html>"

    # Create an async mock for the page and its methods
    mock_page = AsyncMock()
    mock_page.content.return_value = "<html><body>Test content</body></html>"
    mock_page.goto.return_value = AsyncMock(return_value=None)
    mock_page.wait_for_timeout = AsyncMock(return_value=None)
    mock_page.wait_for_load_state.return_value = AsyncMock(return_value=None)
    mock_page.wait_for_selector.return_value = AsyncMock(return_value=None)
    # If wait_for_text is ever called via a locator, simulate that as well.
    mock_locator = AsyncMock()
    mock_locator.wait_for_text.return_value = AsyncMock(return_value=None)

    # Create an async mock for the context and its methods
    mock_context = AsyncMock()
    mock_context.new_page.return_value = mock_page
    mock_context.close.return_value = AsyncMock(return_value=None)
    # Create an async mock for the browser and its methods
    mock_browser = AsyncMock()
    mock_browser.new_context.return_value = mock_context
    mock_browser.close.return_value = AsyncMock(return_value=None)

    mock_playwright = MagicMock()
    mock_playwright.chromium.launch = AsyncMock(return_value=mock_browser)

    # Create an async context manager for async_playwright.
    class MockAsyncPlaywright:
        async def __aenter__(self):
            return mock_playwright

        async def __aexit__(self, exc_type, exc, tb):
            pass

    # Define a mock async playwright context manager
    with patch("playwright.async_api.async_playwright", return_value=MockAsyncPlaywright()):
        # Call the function under test.
        result = fetch_url(["https://example.com"], fetch_using="playwright", verbose=False)

    # Verify that the fetched content is as expected.
    assert result[0] == "<html><body>Test content</body></html>"


@pytest.mark.asyncio
async def test_fetch_url_playwright_direct_success(monkeypatch) -> None:
    """Test successful URL fetch using playwright (direct call) with proper async mocks."""
    # Create async mocks for the page and its methods.
    mock_page = AsyncMock()
    mock_page.content.return_value = "<html><body>Test content</body></html>"
    mock_page.goto.return_value = AsyncMock()  # simulate async no-op
    mock_page.wait_for_timeout.return_value = AsyncMock()

    # Create async mocks for the browser context.
    mock_context = AsyncMock()
    mock_context.new_page.return_value = mock_page
    mock_context.close.return_value = AsyncMock()

    # Create async mocks for the browser.
    mock_browser = AsyncMock()
    mock_browser.new_context.return_value = mock_context
    mock_browser.close.return_value = AsyncMock()

    # Create a mock for playwright's chromium with an async launch method.
    mock_chromium = MagicMock()
    mock_chromium.launch = AsyncMock(return_value=mock_browser)

    # Create a mock playwright object.
    mock_playwright = MagicMock()
    mock_playwright.chromium = mock_chromium

    # Define an async context manager to simulate async_playwright.
    class MockAsyncPlaywright:
        async def __aenter__(self) -> MagicMock:
            return mock_playwright

        async def __aexit__(self, exc_type, exc, tb) -> None:
            pass

    # Patch the async_playwright context manager with our mock.
    with patch("playwright.async_api.async_playwright", return_value=MockAsyncPlaywright()):
        result = await fetch_url_playwright("https://example.com", verbose=False)
        assert result[0] == "<html><body>Test content</body></html>"


def test_fetch_url_selenium_success(monkeypatch):
    """Test successful URL fetch using selenium."""
    mock_driver = MagicMock()
    mock_driver.page_source = "<html><body>Test content</body></html>"

    with patch("selenium.webdriver.Chrome", return_value=mock_driver):
        # Test with URL as string
        result = fetch_url("https://example.com", fetch_using="selenium")
        assert result[0] == "<html><body>Test content</body></html>"
        assert isinstance(result, list)
        assert len(result) == 1

        # Test with URL as list
        result = fetch_url(["https://example.com"], fetch_using="selenium")
        assert result[0] == "<html><body>Test content</body></html>"
        assert isinstance(result, list)
        assert len(result) == 1


def test_fetch_url_selenium_verbose():
    """Test fetch_url_selenium with verbose output."""
    mock_driver = MagicMock()
    mock_driver.page_source = "<html><body>Test content</body></html>"
    mock_console = MagicMock()

    with patch("selenium.webdriver.Chrome", return_value=mock_driver):
        result = fetch_url("https://example.com", fetch_using="selenium", verbose=True, console=mock_console)

        # Verify console output messages
        mock_console.print.assert_any_call(
            "[bold blue]Selenium fetching content from https://example.com...[/bold blue]"
        )
        mock_console.print.assert_any_call(
            "[bold green]Page loaded. Scrolling and waiting for dynamic content...[/bold green]"
        )
        mock_console.print.assert_any_call("[bold yellow]Sleeping for 1 seconds...[/bold yellow]")

        # Verify the result
        assert result[0] == "<html><body>Test content</body></html>"
        assert isinstance(result, list)
        assert len(result) == 1


def test_fetch_url_list():
    """Test fetching multiple URLs."""
    urls = ["https://example1.com", "https://example2.com"]
    with patch("par_ai_core.web_tools.fetch_url_playwright", return_value=["<html>1</html>", "<html>2</html>"]):
        results = fetch_url(urls, fetch_using="playwright")
        assert len(results) == 2
        assert all(isinstance(r, str) for r in results)


def test_fetch_url_timeout():
    """Test URL fetch with timeout."""
    with patch("par_ai_core.web_tools.fetch_url_playwright", side_effect=TimeoutError("Timeout")):
        result = fetch_url("https://example.com", timeout=1)
        assert result == [""]


def test_fetch_url_selenium_options():
    """Test Selenium options configuration."""
    mock_options = MagicMock()
    mock_driver = MagicMock()

    with patch("selenium.webdriver.chrome.options.Options", return_value=mock_options) as mock_opts:
        with patch("selenium.webdriver.Chrome", return_value=mock_driver):
            fetch_url("https://example.com", fetch_using="selenium", ignore_ssl=True)

            # Verify options were set correctly
            assert any("--ignore-certificate-errors" in call[0][0] for call in mock_opts().add_argument.call_args_list)
            assert any("--headless=new" in call[0][0] for call in mock_opts().add_argument.call_args_list)


def test_fetch_url_and_convert_to_markdown_success():
    """Test successful markdown conversion."""
    test_html = """
    <html>
        <head><title>Test Page</title></head>
        <body>
            <h1>Test Header</h1>
            <p>Test paragraph</p>
            <a href="https://example.com">Test link</a>
            <img src="test.jpg" alt="Test image"/>
        </body>
    </html>
    """

    with patch("par_ai_core.web_tools.fetch_url", return_value=[test_html]):
        result = fetch_url_and_convert_to_markdown(
            "https://example.com",
            include_links=True,
            include_images=True,
            include_metadata=True,
            tags=["test"],
            meta=["description"],
        )

        assert "Test Header" in result[0]
        assert "Test paragraph" in result[0]
        assert "Test link" in result[0]
        assert "test.jpg" in result[0]
        assert "Metadata" in result[0]
        assert "source: https://example.com" in result[0]


def test_fetch_url_error_handling():
    """Test error handling in URL fetching."""
    mock_console = MagicMock()
    with patch("par_ai_core.web_tools.fetch_url_playwright", side_effect=Exception("Test error")):
        result = fetch_url("https://example.com", fetch_using="playwright", verbose=True, console=mock_console)
        assert result == [""]
        mock_console.print.assert_called_with("[bold red]Error fetching URL: Test error[/bold red]")


def test_fetch_url_and_convert_to_markdown_no_metadata():
    """Test markdown conversion without metadata."""
    test_html = "<html><body><h1>Test</h1></body></html>"

    with patch("par_ai_core.web_tools.fetch_url", return_value=[test_html]):
        result = fetch_url_and_convert_to_markdown("https://example.com", include_metadata=False)
        assert "Metadata" not in result[0]
        assert "Test" in result[0]


def test_fetch_url_and_convert_to_markdown_no_links():
    """Test markdown conversion with links disabled."""
    test_html = """
    <html><body>
        <a href="https://example.com">Link</a>
        <p>Text</p>
    </body></html>
    """

    with patch("par_ai_core.web_tools.fetch_url", return_value=[test_html]):
        result = fetch_url_and_convert_to_markdown("https://example.com", include_links=False)
        assert "https://example.com" not in result[0]
        assert "Text" in result[0]


def test_html_to_markdown_special_elements():
    """Test conversion of special HTML elements to markdown."""
    test_html = """
    <html>
        <body>
            <hr class="separator"/>
            <pre><code>Test code</code></pre>
            <div class="content">Test content</div>
        </body>
    </html>
    """

    with patch("par_ai_core.web_tools.fetch_url", return_value=[test_html]):
        result = fetch_url_and_convert_to_markdown("https://example.com")
        assert "* * *" in result[0]  # Check for separator (html2text format)
        assert "```" in result[0]  # Check for code block
        assert "Test content" in result[0]


def test_playwright_browser_cleanup():
    """Test that playwright browser is cleaned up after use."""
    # Set up the browser mock with an async close method.
    mock_browser = MagicMock()
    mock_browser.close = AsyncMock()

    # Set up the playwright mock with an async launch method.
    mock_playwright = MagicMock()
    mock_playwright.chromium.launch = AsyncMock(return_value=mock_browser)

    # Create an async context manager for async_playwright.
    class MockAsyncPlaywright:
        async def __aenter__(self):
            return mock_playwright

        async def __aexit__(self, exc_type, exc, tb):
            pass

    # Patch async_playwright to return our async context manager.
    with patch("playwright.async_api.async_playwright", return_value=MockAsyncPlaywright()):
        # Assuming fetch_url synchronously runs the async fetch logic (e.g., via asyncio.run)
        fetch_url("https://example.com", fetch_using="playwright")

    # Verify that browser.close() was awaited.
    mock_browser.close.assert_called_once()


def test_playwright_launch_error():
    """Test handling of playwright launch errors."""
    with patch("playwright.async_api.async_playwright", side_effect=Exception("Failed to launch")):
        result = fetch_url("https://example.com", fetch_using="playwright", verbose=True)
        assert result == [""]


@pytest.mark.asyncio
async def test_fetch_url_playwright_verbose_error():
    """Test fetch_url_playwright error handling with verbose output."""
    # Create async mocks for async methods.
    mock_page = AsyncMock()
    # When page.goto is awaited, it raises an exception.
    mock_page.goto = AsyncMock(side_effect=Exception("Test playwright error"))
    mock_page.wait_for_timeout = AsyncMock(return_value=None)
    # (Setting content here in case it is accidentally called; in error scenario it shouldn’t be.)
    mock_page.content = AsyncMock(return_value="<html><body>Test content</body></html>")
    # Also mock wait_for_load_state, since in the IDLE branch it is used.
    mock_page.wait_for_load_state = AsyncMock(return_value=None)

    mock_context = AsyncMock()
    mock_context.new_page.return_value = mock_page
    mock_context.close = AsyncMock(return_value=None)

    mock_browser = AsyncMock()
    mock_browser.new_context.return_value = mock_context
    mock_browser.close = AsyncMock(return_value=None)

    # Create a mock for chromium.launch with an async launch method.
    mock_chromium = MagicMock()
    mock_chromium.launch = AsyncMock(return_value=mock_browser)

    # Set up the playwright mock with a chromium attribute.
    mock_playwright = MagicMock()
    mock_playwright.chromium = mock_chromium

    # Create a mock console.
    mock_console = MagicMock()

    # Define an async context manager for async_playwright.
    class MockAsyncPlaywright:
        async def __aenter__(self):
            return mock_playwright

        async def __aexit__(self, exc_type, exc, tb):
            pass

    # Patch the async_playwright in the module where fetch_url_playwright is imported.
    with patch("playwright.async_api.async_playwright", return_value=MockAsyncPlaywright()):
        # Await the asynchronous function
        result = await fetch_url_playwright("https://example.com", verbose=True, console=mock_console)

    # Retrieve all the printed messages.
    printed_messages = [call.args[0] for call in mock_console.print.call_args_list]

    # Instead of an exact match, verify that the expected substrings are present.
    assert any("Playwright fetching content from https://example.com" in msg for msg in printed_messages), (
        "Expected verbose fetching message not found in console output."
    )
    assert any("Error fetching content from https://example.com" in msg for msg in printed_messages), (
        "Expected verbose error message not found in console output."
    )

    # Verify that an empty string is returned on error.
    assert result == [""], f"Expected [''] but got {result}"


@pytest.mark.asyncio
async def test_fetch_url_playwright_wait_types():
    """Test fetch_url with different wait types using playwright."""
    # Use AsyncMock for all awaited methods.
    mock_page = AsyncMock()
    mock_page.content = AsyncMock(return_value="<html><body>Test content</body></html>")
    mock_page.goto = AsyncMock()  # Simulate navigation.
    mock_page.wait_for_timeout = AsyncMock(return_value=None)
    mock_page.wait_for_load_state = AsyncMock(return_value=None)
    mock_page.wait_for_selector = AsyncMock(return_value=None)

    mock_context = AsyncMock()
    mock_context.new_page.return_value = mock_page

    mock_browser = AsyncMock()
    mock_browser.new_context.return_value = mock_context

    mock_playwright = AsyncMock()
    # Ensure that p.chromium is also an AsyncMock.
    mock_playwright.chromium = AsyncMock()
    # Set up launch as an async function that returns mock_browser.
    mock_playwright.chromium.launch = AsyncMock(return_value=mock_browser)

    mock_console = MagicMock()

    # Create a proper async context manager for async_playwright.
    class MockAsyncPlaywright:
        async def __aenter__(self):
            return mock_playwright

        async def __aexit__(self, exc_type, exc, tb):
            pass

    # Patch the async_playwright symbol in our module.
    with patch("playwright.async_api.async_playwright", return_value=MockAsyncPlaywright()):
        # Test SLEEP wait type
        result = await fetch_url_playwright(
            "https://example.com",
            wait_type=ScraperWaitType.SLEEP,
            sleep_time=2,  # 2 seconds
            verbose=True,
            console=mock_console,
        )
        # Verify that wait_for_timeout was called with 2000ms.
        assert mock_page.wait_for_timeout.call_args_list[0] == call(2000)
        assert result[0] == "<html><body>Test content</body></html>"

        # Test IDLE wait type.
        result = await fetch_url_playwright(
            "https://example.com",
            wait_type=ScraperWaitType.IDLE,
            timeout=5,  # 5 seconds
            verbose=True,
            console=mock_console,
        )
        mock_page.wait_for_load_state.assert_called_with("networkidle", timeout=5000)
        assert result[0] == "<html><body>Test content</body></html>"

        # Test SELECTOR wait type.
        result = await fetch_url_playwright(
            "https://example.com",
            wait_type=ScraperWaitType.SELECTOR,
            wait_selector="#content",
            timeout=5,
            verbose=True,
            console=mock_console,
        )
        mock_page.wait_for_selector.assert_called_with("#content", timeout=5000)
        assert result[0] == "<html><body>Test content</body></html>"

        # Test SELECTOR wait type with empty selector.
        mock_page.wait_for_selector.reset_mock()  # Reset before testing.
        result = await fetch_url_playwright(
            "https://example.com",
            wait_type=ScraperWaitType.SELECTOR,
            wait_selector="",
            timeout=5,
            verbose=True,
            console=mock_console,
        )
        mock_page.wait_for_selector.assert_not_called()
        assert result[0] == "<html><body>Test content</body></html>"

        # Test TEXT wait type with empty selector.
        mock_page.wait_for_function = AsyncMock(return_value=None)
        result = await fetch_url_playwright(
            "https://example.com",
            wait_type=ScraperWaitType.TEXT,
            wait_selector="",
            timeout=5,
            verbose=True,
            console=mock_console,
        )
        mock_page.wait_for_function.assert_not_called()
        assert result[0] == "<html><body>Test content</body></html>"

        # Test TEXT wait type with non-empty selector. This must call the real
        # ``Page.wait_for_function`` primitive; the old code called a nonexistent
        # ``Locator.wait_for_text`` whose AttributeError was silently swallowed,
        # so TEXT wait always returned empty content (QA-001).
        mock_page.wait_for_function.reset_mock()
        wait_selector = "Expected Text"
        page_content = f"<html><body>Test content {wait_selector}</body></html>"
        mock_page.content = AsyncMock(return_value=page_content)

        result = await fetch_url_playwright(
            "https://example.com",
            wait_type=ScraperWaitType.TEXT,
            wait_selector=wait_selector,
            timeout=5,
            verbose=True,
            console=mock_console,
        )

        mock_page.goto.assert_called_with("https://example.com", timeout=5000)
        mock_page.wait_for_function.assert_called_with(
            "text => document.body && document.body.innerText.includes(text)",
            arg=wait_selector,
            timeout=5000,
        )

        # Retrieve all the printed messages.
        printed_messages = [call.args[0] for call in mock_console.print.call_args_list]
        # Instead of an exact match, verify that the expected substrings are present.
        assert not any("[bold red]Error" in msg for msg in printed_messages), "Expected no errors"

        assert result[0] == page_content


def test_fetch_url_selenium_wait_types():
    """Test fetch_url_selenium with different wait types."""
    mock_driver = MagicMock()
    mock_driver.page_source = "<html><body>Test content</body></html>"
    mock_console = MagicMock()
    mock_wait = MagicMock()

    with (
        patch("selenium.webdriver.Chrome", return_value=mock_driver),
        patch("time.sleep") as mock_sleep,
        patch("selenium.webdriver.support.wait.WebDriverWait", return_value=mock_wait),
    ):
        # Test SLEEP wait type
        result = fetch_url(
            "https://example.com",
            fetch_using="selenium",
            wait_type=ScraperWaitType.SLEEP,
            sleep_time=2,
            verbose=True,
            console=mock_console,
        )
        mock_sleep.assert_called_with(2)
        assert result[0] == "<html><body>Test content</body></html>"

        # Test IDLE wait type
        result = fetch_url(
            "https://example.com",
            fetch_using="selenium",
            wait_type=ScraperWaitType.IDLE,
            timeout=5,
            verbose=True,
            console=mock_console,
        )
        # Selenium uses a simple sleep for IDLE
        mock_sleep.assert_called_with(1)
        assert result[0] == "<html><body>Test content</body></html>"

        # Test SELECTOR wait type
        result = fetch_url(
            "https://example.com",
            fetch_using="selenium",
            wait_type=ScraperWaitType.SELECTOR,
            wait_selector="#content",
            timeout=5,
            verbose=True,
            console=mock_console,
        )
        mock_wait.until.assert_called()
        assert result[0] == "<html><body>Test content</body></html>"

        # Test TEXT wait type
        result = fetch_url(
            "https://example.com",
            fetch_using="selenium",
            wait_type=ScraperWaitType.TEXT,
            wait_selector="Expected Text",
            timeout=5,
            verbose=True,
            console=mock_console,
        )
        mock_wait.until.assert_called()
        assert result[0] == "<html><body>Test content</body></html>"


def test_fetch_url_selenium_none_wait_skips_sleep():
    """QA-003: NONE and SLEEP with sleep_time=0 must not call time.sleep at all."""
    mock_driver = MagicMock()
    mock_driver.page_source = "<html><body>Test content</body></html>"
    mock_console = MagicMock()

    with (
        patch("selenium.webdriver.Chrome", return_value=mock_driver),
        patch("time.sleep") as mock_sleep,
    ):
        # NONE wait: no sleep whatsoever.
        result = fetch_url(
            "https://example.com",
            fetch_using="selenium",
            wait_type=ScraperWaitType.NONE,
            sleep_time=5,
            console=mock_console,
        )
        mock_sleep.assert_not_called()
        assert result[0] == "<html><body>Test content</body></html>"

        # SLEEP with sleep_time=0: also no sleep.
        mock_sleep.reset_mock()
        result = fetch_url(
            "https://example.com",
            fetch_using="selenium",
            wait_type=ScraperWaitType.SLEEP,
            sleep_time=0,
            console=mock_console,
        )
        mock_sleep.assert_not_called()
        assert result[0] == "<html><body>Test content</body></html>"

        # SLEEP with sleep_time=3 sleeps exactly once for 3 seconds (was a no-op
        # branch plus two unconditional sleeps before QA-003).
        mock_sleep.reset_mock()
        result = fetch_url(
            "https://example.com",
            fetch_using="selenium",
            wait_type=ScraperWaitType.SLEEP,
            sleep_time=3,
            console=mock_console,
        )
        mock_sleep.assert_called_once_with(3)


@pytest.mark.asyncio
async def test_fetch_url_playwright_text_wait_uses_real_api():
    """QA-001: TEXT wait must call the real ``Page.wait_for_function``.

    A spec-constrained page mock (built from ``playwright.async_api.Page``) only
    allows real Page methods. The old code called ``Locator.wait_for_text`` (which
    does not exist), so its AttributeError was swallowed and TEXT wait returned
    empty content. This test would fail against the old code: ``wait_for_text``
    is not a Page method, and the result would be ``""`` not the page content.
    """
    from playwright.async_api import Page

    # Page has wait_for_function but NOT wait_for_text (lock the API constraint).
    assert hasattr(Page, "wait_for_function")
    assert not hasattr(Page, "wait_for_text")

    mock_page = AsyncMock(spec=Page)
    mock_page.content = AsyncMock(return_value="<html><body>Expected Text</body></html>")
    mock_page.goto = AsyncMock()

    mock_context = AsyncMock()
    mock_context.new_page.return_value = mock_page
    mock_browser = AsyncMock()
    mock_browser.new_context.return_value = mock_context
    mock_browser.close = AsyncMock()
    mock_playwright = AsyncMock()
    mock_playwright.chromium.launch = AsyncMock(return_value=mock_browser)

    class MockAsyncPlaywright:
        async def __aenter__(self):
            return mock_playwright

        async def __aexit__(self, exc_type, exc, tb):
            pass

    with patch("playwright.async_api.async_playwright", return_value=MockAsyncPlaywright()):
        result = await fetch_url_playwright(
            "https://example.com",
            wait_type=ScraperWaitType.TEXT,
            wait_selector="Expected Text",
            timeout=5,
        )

    # The real primitive was invoked with the text as its arg.
    mock_page.wait_for_function.assert_called_once()
    called_kwargs = mock_page.wait_for_function.call_args.kwargs
    assert called_kwargs["arg"] == "Expected Text"
    assert called_kwargs["timeout"] == 5000
    # And the content was returned (old code returned "" here).
    assert result[0] == "<html><body>Expected Text</body></html>"


def test_fetch_url_raise_on_error():
    """QA-006: ``raise_on_error=True`` re-raises instead of returning empty strings."""
    with patch("par_ai_core.web_tools.fetch_url_playwright", side_effect=RuntimeError("boom")):
        # Default: silent fallback.
        result = fetch_url("https://example.com", fetch_using="playwright")
        assert result == [""]

        # Opt-in: re-raise.
        with pytest.raises(RuntimeError, match="boom"):
            fetch_url("https://example.com", fetch_using="playwright", raise_on_error=True)


def test_html_to_markdown_literal_pre_in_text_not_corrupted():
    """QA-024: a literal ``<pre`` in element text must not be turned into a code fence."""
    html = "<html><body><p>The token &lt;pre means preformatted</p></body></html>"
    markdown = html_to_markdown(html, include_links=False, include_images=False)
    # The escaped &lt;pre should not become a ``` fence marker.
    assert "```" not in markdown
    assert "<pre means preformatted" in markdown


@pytest.mark.asyncio
async def test_fetch_url_playwright_verbose():
    """Test fetch_url_playwright with verbose output."""

    mock_page = AsyncMock()
    mock_page.content = AsyncMock(return_value="<html><body>Test content</body></html>")
    mock_page.goto = AsyncMock()  # Simulate navigation.
    mock_page.wait_for_timeout = AsyncMock(return_value=None)
    mock_page.wait_for_load_state = AsyncMock(return_value=None)
    mock_page.wait_for_selector = AsyncMock(return_value=None)

    mock_context = AsyncMock()
    mock_context.new_page.return_value = mock_page

    mock_browser = AsyncMock()
    mock_browser.new_context.return_value = mock_context

    mock_browser = AsyncMock()
    mock_browser.new_context.return_value = mock_context

    mock_playwright = AsyncMock()
    # Ensure that p.chromium is also an AsyncMock.
    mock_playwright.chromium = AsyncMock()
    # Set up launch as an async function that returns mock_browser.
    mock_playwright.chromium.launch = AsyncMock(return_value=mock_browser)

    mock_console = MagicMock()

    # Create a proper async context manager for async_playwright.
    class MockAsyncPlaywright:
        async def __aenter__(self):
            return mock_playwright

        async def __aexit__(self, exc_type, exc, tb):
            pass

    with patch("playwright.async_api.async_playwright", return_value=MockAsyncPlaywright()):
        result = await fetch_url_playwright("https://example.com", verbose=True, console=mock_console)

        # Verify console output messages
        mock_console.print.assert_any_call(
            "[bold blue]Playwright fetching content from https://example.com...[/bold blue]"
        )

        # Verify the result
        assert result[0] == "<html><body>Test content</body></html>"
        assert isinstance(result, list)
        assert len(result) == 1


def test_fetch_url_selenium_direct():
    """Test fetch_url_selenium with a string URL parameter."""
    mock_driver = MagicMock()
    mock_driver.page_source = "<html><body>Test content</body></html>"
    mock_console = MagicMock()

    with patch("selenium.webdriver.Chrome", return_value=mock_driver):
        result = fetch_url_selenium("https://example.com", verbose=True, console=mock_console)

        # Verify the URL was processed as a string
        mock_driver.get.assert_called_once_with("https://example.com")

        # Verify the result is a list with one item
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0] == "<html><body>Test content</body></html>"


def test_fetch_url_selenium_browser_launch_error():
    """Test handling of selenium browser launch errors."""
    mock_console = MagicMock()

    with patch("selenium.webdriver.Chrome", side_effect=Exception("Failed to launch browser")):
        result = fetch_url("https://example.com", fetch_using="selenium", verbose=True, console=mock_console)

        # Verify error message was printed (now includes exception details)
        mock_console.print.assert_called_with(
            "[bold red]Error initializing Selenium driver: Failed to launch browser[/bold red]"
        )

        # Verify empty string is returned
        assert result == [""]


def test_fetch_url_selenium_verbose_error():
    """Test fetch_url_selenium error handling with verbose output."""
    mock_driver = MagicMock()
    mock_driver.get.side_effect = Exception("Test selenium error")
    mock_console = MagicMock()

    with patch("selenium.webdriver.Chrome", return_value=mock_driver):
        result = fetch_url("https://example.com", fetch_using="selenium", verbose=True, console=mock_console)

        # Verify error message was printed to console
        mock_console.print.assert_any_call(
            "[bold blue]Selenium fetching content from https://example.com...[/bold blue]"
        )
        mock_console.print.assert_any_call(
            "[bold red]Error fetching content from https://example.com: Test selenium error[/bold red]"
        )

        # Verify empty string is returned on error
        assert result == [""]


def test_markdown_element_removal():
    """Test removal of unwanted HTML elements during markdown conversion."""
    test_html = """
    <html>
        <head><script>alert('test')</script></head>
        <body>
            <header>Header content</header>
            <div>Main content</div>
            <footer>Footer content</footer>
            <iframe src="test.html"></iframe>
        </body>
    </html>
    """

    with patch("par_ai_core.web_tools.fetch_url", return_value=[test_html]):
        result = fetch_url_and_convert_to_markdown("https://example.com")
        assert "Header content" not in result[0]
        assert "Main content" in result[0]
        assert "Footer content" not in result[0]
        assert "test.html" not in result[0]


def test_relative_url_conversion():
    """Test conversion of relative URLs to absolute URLs."""
    test_html = """
    <html>
        <body>
            <a href="/relative/path">Link</a>
            <img src="//example.com/image.jpg" alt="Test Image">
            <a href="form.php">Form</a>
        </body>
    </html>
    """

    base_url = "https://example.com"
    with patch("par_ai_core.web_tools.fetch_url", return_value=[test_html]):
        result = fetch_url_and_convert_to_markdown(base_url, include_links=True, include_images=True)
        assert f"{base_url}/relative/path" in result[0]
        # html2text adds newlines around images, so we need to handle that
        assert "![Test\nImage](https://example.com/image.jpg)" in result[0]
        assert f"{base_url}/form.php" in result[0]


def test_fetch_url_and_convert_to_markdown_verbose():
    """Test fetch_url_and_convert_to_markdown with verbose output."""
    test_html = """
    <html>
        <head><title>Test Page</title></head>
        <body>
            <h1>Test Header</h1>
            <p>Test paragraph</p>
        </body>
    </html>
    """

    mock_console = MagicMock()

    with patch("par_ai_core.web_tools.fetch_url", return_value=[test_html]):
        result = fetch_url_and_convert_to_markdown("https://example.com", verbose=True, console=mock_console)

        # Verify console output messages
        mock_console.print.assert_any_call("[bold green]Converting fetched content to markdown...[/bold green]")
        mock_console.print.assert_any_call("[bold green]Conversion to markdown complete.[/bold green]")

        # Verify the result contains converted content
        assert "Test Header" in result[0]
        assert "Test paragraph" in result[0]


def test_html_to_markdown_basic():
    """Test basic HTML to markdown conversion."""
    test_html = """
    <html>
        <body>
            <h1>Test Header</h1>
            <p>Test paragraph</p>
            <a href="https://example.com">Test link</a>
        </body>
    </html>
    """
    result = html_to_markdown(test_html)
    assert "# Test Header" in result
    assert "Test paragraph" in result
    assert "[Test link](https://example.com)" in result


def test_html_to_markdown_metadata():
    """Test HTML to markdown conversion with metadata."""
    test_html = """
    <html>
        <head>
            <title>Test Title</title>
            <meta name="description" content="Test Description">
            <meta name="keywords" content="test,keywords">
        </head>
        <body>
            <h1>Content</h1>
        </body>
    </html>
    """
    result = html_to_markdown(
        test_html, url="https://example.com", include_metadata=True, meta=["description", "keywords"]
    )
    assert "# Metadata" in result
    assert "source: https://example.com" in result
    assert "title: Test Title" in result
    assert "description: Test Description" in result
    assert "keywords: test,keywords" in result


def test_html_to_markdown_relative_urls():
    """Test conversion of relative URLs in HTML to absolute URLs."""
    test_html = """
    <html>
        <body>
            <a href="/page">Relative Link</a>
            <img src="../image.jpg" alt="Test Image">
            <form action="submit.php">Form</form>
        </body>
    </html>
    """
    result = html_to_markdown(test_html, url="https://example.com/path/", include_links=True, include_images=True)
    assert "https://example.com/page" in result
    assert "https://example.com/image.jpg" in result
    # Form action URLs are not converted to markdown links by html2text
    assert "Form" in result


def test_html_to_markdown_element_filtering():
    """Test filtering of HTML elements during markdown conversion."""
    test_html = """
    <html>
        <head>
            <script>alert('test')</script>
            <style>.test{color:red}</style>
        </head>
        <body>
            <header>Header</header>
            <main>Content</main>
            <footer>Footer</footer>
            <iframe src="frame.html"></iframe>
        </body>
    </html>
    """
    result = html_to_markdown(test_html)
    assert "alert" not in result
    assert ".test" not in result
    assert "Header" not in result
    assert "Content" in result
    assert "Footer" not in result
    assert "frame.html" not in result


def test_html_to_markdown_code_blocks():
    """Test conversion of code blocks in HTML to markdown."""
    test_html = """
    <html>
        <body>
            <pre><code>def test():
    print("hello")</code></pre>
            <pre>Plain preformatted text</pre>
        </body>
    </html>
    """
    result = html_to_markdown(test_html)
    assert "```" in result
    assert "def test():" in result
    assert 'print("hello")' in result
    assert "Plain preformatted text" in result


def test_separator_elements_conversion():
    """Test conversion of separator elements to horizontal rules."""
    test_html = """
    <html>
        <body>
            <div>Before separator</div>
            <div role="separator"></div>
            <span role="separator" class="custom-separator"></span>
            <div>After separator</div>
        </body>
    </html>
    """

    with patch("par_ai_core.web_tools.fetch_url", return_value=[test_html]):
        result = fetch_url_and_convert_to_markdown("https://example.com")

        # html2text converts <hr> tags to "* * *"
        assert "Before separator" in result[0]
        assert "* * *" in result[0]
        # Should have two separators
        assert result[0].count("* * *") == 2
        assert "After separator" in result[0]


def test_metadata_extraction():
    """Test extraction of metadata from HTML."""
    test_html = """
    <html>
        <head>
            <title>Test Title</title>
            <meta name="description" content="Test Description">
            <meta name="keywords" content="test,keywords">
            <meta name="author" content="Test Author">
        </head>
        <body>
            <div>Content</div>
        </body>
    </html>
    """

    with patch("par_ai_core.web_tools.fetch_url", return_value=[test_html]):
        result = fetch_url_and_convert_to_markdown(
            "https://example.com", include_metadata=True, meta=["description", "keywords", "author"]
        )
        assert "Test Title" in result[0]
        assert "Test Description" in result[0]
        assert "test,keywords" in result[0]
        assert "Test Author" in result[0]
