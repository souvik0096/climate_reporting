import os
import re
import csv
import time
import hashlib
import requests

from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from PIL import Image
from io import BytesIO

# -----------------------------------------
# 1. ARTICLE URLS
# -----------------------------------------

ARTICLE_URLS = [
    "https://www.nationalgeographic.com/environment/article/photos-show-a-climate-change-crises-unfoldingand-hope-for-the-future?",
    "https://www.theguardian.com/environment/gallery/2016/jun/03/from-floods-to-forest-fires-a-warming-planet-in-pictures?",
    "https://apnews.com/photo-gallery/climate-change-environment-weather-photos-2025-6981b6aff56a36e054b85bbb76d1d449"
]

# -----------------------------------------
# 2. CREATE OUTPUT FOLDERS
# -----------------------------------------

os.makedirs("climate_dataset/images", exist_ok=True)

OUTPUT_CSV = "climate_dataset/image_metadata.csv"

# -----------------------------------------
# 3. REQUEST SETTINGS
# -----------------------------------------

session = requests.Session()

session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
})


# -----------------------------------------
# 4. HELPER: GET META TAG CONTENT
# -----------------------------------------

def get_meta(soup, *names):
    for name in names:

        tag = soup.find(
            "meta",
            attrs={"property": name}
        ) or soup.find(
            "meta",
            attrs={"name": name}
        )

        if tag and tag.get("content"):
            return tag["content"].strip()

    return ""


# -----------------------------------------
# 5. HELPER: EXTRACT IMAGE URLS
# -----------------------------------------

def extract_image_urls(soup, page_url):
    images = []

    for img in soup.find_all("img"):

        image_url = (
                img.get("src")
                or img.get("data-src")
                or img.get("data-lazy-src")
                or img.get("data-original")
        )

        # Check responsive image URLs
        if not image_url and img.get("srcset"):
            candidates = img["srcset"].split(",")

            image_url = candidates[-1].strip().split()[0]

        if image_url:

            full_url = urljoin(page_url, image_url)

            if full_url.startswith(("http://", "https://")):
                images.append({
                    "url": full_url,
                    "alt": img.get("alt", ""),
                    "caption": ""
                })

            # Find image caption in figure
            figure = img.find_parent("figure")

            if figure:

                caption = figure.find("figcaption")

                if caption and images:
                    images[-1]["caption"] = caption.get_text(
                        " ",
                        strip=True
                    )

    # Remove duplicate URLs
    unique_images = {}

    for image in images:
        unique_images[image["url"]] = image

    return list(unique_images.values())


# -----------------------------------------
# 6. DOWNLOAD AND CONVERT IMAGE
# -----------------------------------------

def download_image(image_url, image_id):
    try:

        response = session.get(
            image_url,
            timeout=25
        )

        response.raise_for_status()

        image = Image.open(
            BytesIO(response.content)
        )

        image.load()

        # Save transparent images as PNG,
        # other images as JPEG.
        if image.mode in ("RGBA", "LA") or (
                image.mode == "P" and "transparency" in image.info
        ):

            filename = f"{image_id}.png"

            if image.mode != "RGBA":
                image = image.convert("RGBA")

            image.save(
                f"climate_dataset/images/{filename}",
                "PNG"
            )

        else:

            filename = f"{image_id}.jpg"

            image = image.convert("RGB")

            image.save(
                f"climate_dataset/images/{filename}",
                "JPEG",
                quality=95
            )

        return filename

    except Exception as error:

        print("Image download failed:", error)

        return ""


# -----------------------------------------
# 7. SCRAPE EACH ARTICLE
# -----------------------------------------

all_records = []

image_counter = 0

for article_number, article_url in enumerate(
        ARTICLE_URLS, start=1
):

    if "PASTE_" in article_url:
        continue

    print("\nScraping article:", article_url)

    try:

        response = session.get(
            article_url,
            timeout=30
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # Article title
        title = (
                get_meta(soup, "og:title")
                or (soup.find("h1").get_text(" ", strip=True)
                    if soup.find("h1") else "")
        )

        # Publication date
        published_date = get_meta(
            soup,
            "article:published_time",
            "datePublished",
            "pubdate"
        )

        # Article keywords
        keywords = get_meta(
            soup,
            "news_keywords",
            "keywords",
            "article:tag"
        )

        # Article description
        description = get_meta(
            soup,
            "og:description",
            "description"
        )

        # Find images
        images = extract_image_urls(
            soup,
            article_url
        )

        print("Article title:", title)
        print("Images found:", len(images))

        # Download each image
        for image in images:

            image_counter += 1

            filename = download_image(
                image["url"],
                f"image_{image_counter:04d}"
            )

            if not filename:
                continue

            record = {
                "image_id": image_counter,
                "image_filename": filename,
                "article_title": title,
                "published_date": published_date,
                "article_keywords": keywords,
                "article_description": description,
                "image_alt_text": image["alt"],
                "image_caption": image["caption"],
                "image_url": image["url"],
                "article_url": article_url
            }

            all_records.append(record)

            print("Downloaded:", filename)

        # Be polite to websites
        time.sleep(2)

    except Exception as error:

        print("Article scraping failed:", error)

# -----------------------------------------
# 8. EXPORT CSV
# -----------------------------------------

if all_records:
    with open(
            OUTPUT_CSV,
            "w",
            newline="",
            encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_records[0].keys()
        )

        writer.writeheader()

        writer.writerows(all_records)

# -----------------------------------------
# 9. FINISHED
# -----------------------------------------

print("\n--------------------------------")
print("SCRAPING COMPLETED")
print("--------------------------------")

print("Total images downloaded:", len(all_records))
print("CSV saved at:", OUTPUT_CSV)
print("Images saved in: climate_dataset/images/")
