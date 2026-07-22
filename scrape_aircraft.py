import argparse
import json
import os
import re
import sys
from curl_cffi import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

import time
import random

def get_page_content(url):
    """
    Fetches the page content using curl_cffi with rotating browser impersonations.
    Retries until successful or exhausted.
    """
    # List of browser fingerprints to rotate
    impersonations = [
        "chrome", 
        "chrome120", 
        "edge", 
        "safari",
        "safari15_5"
    ]
    
    max_retries = 10
    
    for attempt in range(max_retries):
        impersonation = random.choice(impersonations)
        print(f"Attempt {attempt+1}/{max_retries}: using '{impersonation}'...")
        
        try:
            response = requests.get(url, impersonate=impersonation, timeout=30)
            
            # Check for blocking keywords
            if "Pardon Our Interruption" in response.text or response.status_code == 403:
                print("  Blocked. Retrying...")
            else:
                return response.text
                
        except Exception as e:
            print(f"  Error: {e}")
            
        # Exponential backoff with jitter
        sleep_time = random.uniform(2, 5) + (attempt * 1.5)
        print(f"  Waiting {sleep_time:.1f}s...")
        time.sleep(sleep_time)

    print("Failed to fetch page after multiple attempts.")
    sys.exit(1)

def extract_specs(soup):
    """
    Extracts specification data from div.spec elements.
    """
    specs = {}
    
    # Extract Title/Header
    title_tag = soup.find('h1')
    if title_tag:
        specs['Title'] = title_tag.get_text(strip=True)

    spec_divs = soup.find_all('div', class_='spec')
    for div in spec_divs:
        title_div = div.find('div', class_='spec-title')
        detail_div = div.find('div', class_='spec-detail')
        
        if title_div and detail_div:
            key = title_div.get_text(strip=True)
            value = detail_div.get_text(strip=True)
            specs[key] = value
            
    return specs

def clean_image_url(url):
    """
    Removes 'w' and 'h' parameters from the image URL to get full resolution.
    Also handles relative URLs if necessary (though most seem absolute).
    """
    if not url:
        return None
        
    parsed = urlparse(url)
    query_params = parse_qs(parsed.query)
    
    # Remove width and height parameters
    if 'w' in query_params:
        del query_params['w']
    if 'h' in query_params:
        del query_params['h']
        
    # Reconstruct URL
    new_query = urlencode(query_params, doseq=True)
    new_url = urlunparse((
        parsed.scheme,
        parsed.netloc,
        parsed.path,
        parsed.params,
        new_query,
        parsed.fragment
    ))
    
    return new_url

def extract_images(soup):
    """
    Extracts image URLs from the media carousel.
    """
    image_urls = []
    
    # The carousel items seem to be in div.mc-item
    items = soup.find_all('div', class_='mc-item')
    
    for item in items:
        img_tag = item.find('img')
        if not img_tag:
            continue
            
        # Try different attributes in order of preference for high-res source
        src = img_tag.get('data-fullscreen') or img_tag.get('data-src') or img_tag.get('src')
        
        if src:
            clean_url = clean_image_url(src)
            if clean_url and clean_url not in image_urls:
                image_urls.append(clean_url)
                
    return image_urls

def download_image(url, folder, index):
    """
    Downloads an image to the specified folder.
    """
    try:
        headers = {
             "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        }
        response = requests.get(url, headers=headers, stream=True, impersonate="chrome")
        response.raise_for_status()
        
        # Determine extension from content-type or url
        ext = 'jpg' # Default
        if 'image/png' in response.headers.get('Content-Type', ''):
            ext = 'png'
        elif 'image/jpeg' in response.headers.get('Content-Type', ''):
            ext = 'jpg'
            
        filename = f"{index:03d}.{ext}"
        filepath = os.path.join(folder, filename)
        
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
        print(f"Downloaded: {filepath}")
        return filepath
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Scrape aircraft.com listing data and images.')
    parser.add_argument('url', help='The URL of the aircraft listing')
    parser.add_argument('--output', '-o', default='output', help='Base output directory')
    # Removed --remove-watermark argument as it is now in a separate script
    
    args = parser.parse_args()
    
    print(f"Fetching {args.url}...")
    html = get_page_content(args.url)
    soup = BeautifulSoup(html, 'html.parser')
    
    print("Extracting data...")
    specs = extract_specs(soup)
    images = extract_images(soup)
    
    # Create output directory based on Title or Registration
    folder_name = specs.get('Registration #', specs.get('Title', 'Unknown_Aircraft'))
    # Clean folder name
    folder_name = re.sub(r'[^\w\-_\. ]', '_', folder_name).strip()
    output_dir = os.path.join(args.output, folder_name)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Save Data
    data_file = os.path.join(output_dir, 'data.json')
    output_data = {
        'url': args.url,
        'specifications': specs,
        'image_urls': images
    }
    
    with open(data_file, 'w') as f:
        json.dump(output_data, f, indent=4)
    print(f"Data saved to {data_file}")
    
    # Download Images
    print(f"Found {len(images)} images. Downloading...")
    for i, img_url in enumerate(images):
        download_image(img_url, output_dir, i+1)
        
    print("Done!")

if __name__ == "__main__":
    main()
