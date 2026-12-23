"""Source matching and probe reuse, with no website, model, or API requests."""

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from source_identity import file_identity, video_identity
import transcribe
from yt_dlp.utils import DownloadError


class SourceIdentityTests(unittest.TestCase):
    def test_file_content_survives_rename_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "first.wav"
            content = b"same media" * 120_000
            path.write_bytes(content)
            expected = "file:sha256:" + hashlib.sha256(content).hexdigest()
            self.assertEqual(file_identity(path), expected)
            renamed = path.rename(path.with_name("another-name.mp4"))
            self.assertEqual(file_identity(renamed), expected)
            renamed.write_bytes(content + b"changed")
            self.assertNotEqual(file_identity(renamed), expected)

    def test_known_video_matches_short_links_shares_and_titles(self):
        info = {"extractor_key": "BiliBili", "id": "BV13x41117TL", "title": "first"}
        expected = video_identity(info, "https://b23.tv/short")
        for url in ("https://www.bilibili.com/video/BV13x41117TL",
                    "https://www.bilibili.com/video/BV13x41117TL?share_source=copy_link&t=33"):
            self.assertEqual(video_identity({**info, "title": "renamed"}, url), expected)

    def test_bilibili_pages_and_special_extractors_do_not_collide(self):
        base = {"extractor_key": "BiliBili", "id": "BV13x41117TL"}
        first = video_identity(base, "https://b23.tv/short")
        self.assertEqual(first, video_identity({**base, "id": "BV13x41117TL_p1"}, ""))
        second = video_identity({**base, "id": "BV13x41117TL_p2"}, "")
        self.assertNotEqual(first, second)
        self.assertEqual(second, video_identity(base, "https://www.bilibili.com/video/BV13x41117TL?p=2"))
        self.assertNotEqual(first, video_identity({**base, "id": "BV13x41117TL_999"}, ""))
        self.assertNotEqual(first, video_identity({**base, "extractor_key": "BiliBiliBangumi"}, ""))

    def test_known_extractors_use_ids_and_namespace(self):
        info = {"extractor_key": "Youtube", "id": "xyz"}
        self.assertEqual(video_identity(info, "https://youtu.be/xyz"),
                         video_identity(info, "https://www.youtube.com/watch?v=xyz&t=10"))
        self.assertNotEqual(video_identity(info, ""), video_identity({**info, "id": "abc"}, ""))
        self.assertNotEqual(video_identity(info, ""), video_identity({**info, "extractor_key": "Vimeo"}, ""))

    def test_generic_urls_keep_host_and_query_but_hide_private_values(self):
        info = {"extractor_key": "Generic", "id": "watch", "title": "same title"}
        url = "https://first.example/watch?id=1&token=private"
        key = video_identity(info, url)
        self.assertNotIn("private", key)
        self.assertEqual(key, video_identity(info, url + "#reply"))
        self.assertEqual(key, video_identity({**info, "webpage_url": url}, "https://short.example/a"))
        self.assertNotEqual(key, video_identity(info, url.replace("first", "second")))
        self.assertNotEqual(key, video_identity(info, url.replace("id=1", "id=2")))

    def test_missing_ids_or_extractors_fall_back_to_full_url(self):
        first, second = "https://video.example/watch?id=1", "https://video.example/watch?id=2"
        for info in ({"extractor_key": "Site"}, {"id": "watch"}, {}):
            self.assertNotEqual(video_identity(info, first), video_identity(info, second))
        with self.assertRaises(ValueError):
            video_identity({}, "")


class VideoProbeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.info = {"extractor_key": "BiliBili", "id": "BV13x41117TL", "title": "测试视频",
                     "subtitles": {"zh": [{"ext": "srt", "data": "1\n00:00:00,000 --> 00:00:01,000\n中文\n"}]}}
        self.options, self.extracts, self.downloads = [], [], []
        self.errors = []
        fixture = self

        class FakeYoutubeDL:
            def __init__(self, options):
                self.params = options
                fixture.options.append(options)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download):
                fixture.extracts.append((url, download))
                if fixture.errors:
                    raise fixture.errors.pop(0)
                return deepcopy(fixture.info)

            def process_ie_result(self, info, download):
                fixture.downloads.append((info, download))
                (fixture.directory / "audio.wav").write_bytes(b"fake audio")
                return info

            def prepare_filename(self, info):
                return str(fixture.directory / "audio.wav")

        mocked = patch.object(transcribe, "YoutubeDL", FakeYoutubeDL)
        mocked.start()
        self.addCleanup(mocked.stop)

    def test_probe_resolves_without_media_download_then_reuses_subtitles(self):
        cookies = self.directory / "cookies.txt"
        probe = transcribe.probe_video("https://b23.tv/short", self.directory, cookies)
        self.assertEqual(probe["source_id"], "video:bilibili:BV13x41117TL_p1")
        self.assertEqual(self.downloads, [])
        result = transcribe.fetch_video("https://b23.tv/short", self.directory, "zh", cookies, False, probe=probe)
        self.assertEqual(result, ("测试视频", None, "中文"))
        self.assertEqual(self.extracts, [("https://b23.tv/short", False)])
        self.assertEqual(self.downloads, [])
        self.assertTrue(all(options["cookiefile"] == str(cookies) for options in self.options))

    def test_upgrade_forces_audio_even_when_probe_contains_subtitles(self):
        probe = transcribe.probe_video("https://b23.tv/short", self.directory)
        with patch.object(transcribe, "get_subtitles", side_effect=AssertionError("must skip captions")):
            title, audio, text = transcribe.fetch_video("https://b23.tv/short", self.directory, "zh", None, True, probe=probe)
        self.assertEqual(title, "测试视频")
        self.assertTrue(audio.is_file())
        self.assertIsNone(text)
        self.assertEqual(len(self.extracts), 1)
        self.assertEqual(len(self.downloads), 1)

    def test_unavailable_selected_language_falls_back_to_audio(self):
        title, audio, text = transcribe.fetch_video("https://b23.tv/short", self.directory, "en", None, False)
        self.assertEqual(title, "测试视频")
        self.assertTrue(audio.is_file())
        self.assertIsNone(text)
        self.assertEqual(len(self.extracts), 1)

    def test_subtitle_extraction_failure_retries_metadata_without_subtitle_flags(self):
        self.errors = [DownloadError("subtitle endpoint unavailable")]
        probe = transcribe.probe_video("https://b23.tv/short", self.directory)
        self.assertEqual(len(self.extracts), 2)
        self.assertTrue(self.options[0]["writesubtitles"])
        self.assertNotIn("writesubtitles", self.options[1])
        self.assertEqual(self.downloads, [])
        self.assertEqual(probe["title"], "测试视频")

    def test_multi_video_is_rejected_before_any_download(self):
        self.info = {"_type": "playlist", "entries": [self.info, self.info]}
        with self.assertRaisesRegex(ValueError, "分P"):
            transcribe.fetch_video("https://b23.tv/short", self.directory, "auto", None, True)
        self.assertEqual(self.downloads, [])
        self.assertEqual(len(self.extracts), 1)


if __name__ == "__main__":
    unittest.main()
