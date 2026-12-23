"""Stable source keys for saved transcripts; never identify media by its title."""

import hashlib
from pathlib import Path
import re
from urllib.parse import parse_qs, quote, urlsplit, urlunsplit


def file_identity(path):
    """Hash content in chunks so renamed uploads share a key without loading all bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return "file:sha256:" + digest.hexdigest()


def video_identity(info, url):
    """Use extractor IDs when available, and retain every query field for generic URLs."""
    extractor = str(info.get("extractor_key") or info.get("extractor") or "").casefold()
    video_id = str(info.get("id") or "")
    if extractor and extractor != "generic" and video_id:
        if extractor == "bilibili":
            # Only ordinary BV videos use page suffixes. Bangumi, live streams,
            # interactive branches, etc. keep their own extractor and full ID.
            match = re.fullmatch(r"(BV[A-Za-z0-9]+)(?:_p([1-9][0-9]*))?", video_id)
            if match:
                page = match.group(2)
                if page is None:
                    for candidate in (info.get("webpage_url"), url):
                        pages = parse_qs(urlsplit(candidate or "").query).get("p", [])
                        if pages and pages[-1].isdigit() and int(pages[-1]) > 0:
                            page = pages[-1]
                            break
                video_id = f"{match.group(1)}_p{int(page or 1)}"
        return f"video:{quote(extractor, safe='')}:{quote(video_id, safe='')}"

    # A generic extractor's ID is often only a basename. Two sites, or two query
    # values on one site, can therefore have the same ID and completely different media.
    canonical = info.get("webpage_url") or url
    if not canonical:
        raise ValueError("无法确定视频来源链接。")
    parts = urlsplit(canonical)
    userinfo, separator, host = parts.netloc.rpartition("@")
    netloc = userinfo + separator + host.lower() if separator else parts.netloc.lower()
    canonical = urlunsplit((parts.scheme.lower(), netloc, parts.path, parts.query, ""))
    return "url:sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
