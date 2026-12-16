"""The web page in a real Chrome, using a fake microphone and fake models.

Skipped when Playwright or Google Chrome is not installed.
"""

import socket
import threading
import time

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")
import uvicorn  # noqa: E402

from backend.app import app  # noqa: E402

RECORDER_STATE = "mediaRecorder ? mediaRecorder.state : 'none'"


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as p:
        try:
            chrome = p.chromium.launch(channel="chrome", args=[
                "--no-sandbox", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
        except playwright_api.Error as exc:
            pytest.skip(f"Google Chrome is not available: {exc.message.splitlines()[0]}")
        yield chrome
        chrome.close()


@pytest.fixture
def site(fake_app):
    """Serve the app, with fake models, on a free port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive(), "server failed to start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def open_page(browser, site):
    contexts = []

    def _open(**options):
        context = browser.new_context(permissions=["microphone"], **options)
        contexts.append(context)
        page = context.new_page()
        page.set_default_timeout(10_000)
        page.external = []
        page.on("request", lambda r: None if r.url.startswith((site, "data:", "blob:"))
                else page.external.append(r.url))
        page.goto(site)
        return page

    yield _open
    for context in contexts:
        context.close()


def hold(page, button="left"):
    page.locator("#recordBtn").hover()
    page.mouse.down(button=button)


def wait_for_state(page, state):
    page.wait_for_function(f"({RECORDER_STATE}) === '{state}'")


def test_backend_serves_the_page_without_outside_requests(open_page):
    page = open_page()
    assert "EmoVoice" in page.title()
    assert page.external == [], "the page must work offline"
    assert page.locator("#resultArea").is_hidden()


def test_hold_to_record_shows_the_result(open_page):
    page = open_page()
    hold(page)
    wait_for_state(page, "recording")
    page.wait_for_timeout(1200)
    page.mouse.up()
    page.get_by_text("Sarcasm or Passive-Aggressive Tone Detected").wait_for()


def test_recording_stops_when_the_touch_is_cancelled(open_page):
    """Phones cancel a touch for a call or a system gesture; the microphone must not stay on."""
    page = open_page()
    hold(page)
    wait_for_state(page, "recording")
    page.evaluate("recordBtn.dispatchEvent(new PointerEvent('pointercancel', {bubbles: true}))")
    wait_for_state(page, "inactive")


def test_right_click_does_not_start_a_recording(open_page):
    page = open_page()
    hold(page, button="right")
    page.wait_for_timeout(500)
    assert page.evaluate(RECORDER_STATE) == "none"


def test_recording_stops_by_itself_before_the_length_limit(open_page):
    page = open_page()
    page.clock.install()
    hold(page)
    wait_for_state(page, "recording")
    page.clock.fast_forward(28_000)
    assert page.evaluate(RECORDER_STATE) == "recording"
    page.clock.fast_forward(2_000)
    wait_for_state(page, "inactive")


def test_too_short_recording_is_explained(open_page):
    page = open_page()
    hold(page)
    wait_for_state(page, "recording")
    page.mouse.up()
    page.get_by_text("Recording too short").wait_for()


def test_file_can_be_dropped_on_the_page(open_page, wav_bytes):
    page = open_page()
    page.evaluate("""bytes => {
        const transfer = new DataTransfer();
        transfer.items.add(new File([new Uint8Array(bytes)], 'dropped.wav', {type: 'audio/wav'}));
        document.getElementById('dropZone').dispatchEvent(
            new DragEvent('drop', {dataTransfer: transfer, bubbles: true, cancelable: true}));
    }""", list(wav_bytes))
    page.get_by_text("Fusion Decision").wait_for()
    assert page.inner_text("#fileLabel") == "dropped.wav"


def test_another_file_cannot_be_picked_during_an_analysis(open_page, fake_app, wav_bytes):
    fake_app.asr_delay = 1
    page = open_page()
    page.set_input_files("#fileInput", {"name": "a.wav", "mimeType": "audio/wav", "buffer": wav_bytes})
    page.wait_for_function("isBusy")
    assert page.locator("#fileInput").is_disabled()
    page.get_by_text("Fusion Decision").wait_for()
    assert page.locator("#fileInput").is_enabled()


def test_server_error_message_is_shown(open_page):
    page = open_page()
    page.set_input_files("#fileInput", {"name": "a.wav", "mimeType": "audio/wav", "buffer": b"not audio"})
    page.get_by_text("Could not decode the audio file").wait_for()


def test_results_fit_on_a_phone(open_page, fake_app, wav_bytes):
    fake_app.voice, fake_app.sentiment_result = "surprised", ("NEGATIVE", 0.99)
    page = open_page(viewport={"width": 360, "height": 740})
    page.set_input_files("#fileInput", {"name": "a.wav", "mimeType": "audio/wav", "buffer": wav_bytes})
    page.get_by_text("Fusion Decision").wait_for()
    overflowing = page.evaluate("""[...document.querySelectorAll('#results p, button, label')]
        .filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.textContent.trim())""")
    assert overflowing == []


def test_file_picker_is_reachable_by_keyboard(open_page):
    page = open_page()
    page.locator("#recordBtn").focus()
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.id") == "fileInput"
