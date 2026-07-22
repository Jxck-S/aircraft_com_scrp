import argparse
import subprocess
import sys
import os
import re

def run_scraper(url):
    print(f"--- Step 1: Scraping {url} ---")
    cmd = [
        sys.executable, "scrape_aircraft.py", url
    ]
    # We need to capture output to find where data was saved
    # But we also want to stream it to user.
    # We'll use Popen.
    
    process = subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT, 
        text=True
    )
    
    output_dir = None
    
    for line in process.stdout:
        print(line, end="")
        # Pattern: Data saved to output/C-FXOO/data.json
        match = re.search(r"Data saved to (.+)/data.json", line)
        if match:
            output_dir = match.group(1)
            
    return_code = process.wait()
    if return_code != 0:
        print("Scraper failed.")
        sys.exit(return_code)
        
    if not output_dir:
        print("Could not determine output directory from scraper output.")
        sys.exit(1)
        
    return output_dir.strip()

def run_cleaner(input_dir):
    print(f"\n--- Step 2: Removing Watermarks ---")
    
    # Input: output/C-FXOO
    # Output: output/C-FXOO/clean
    output_dir = os.path.join(input_dir, "clean")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    
    # Local remover script path
    remover_script = "remove_watermark.py"
    
    cmd = [
        sys.executable, remover_script,
        input_dir,
        "--output", output_dir,
    ]
    
    # Run it
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )
    
    for line in process.stdout:
        print(line, end="")
        
    return_code = process.wait()
    if return_code != 0:
        print("Watermark removal failed.")
        sys.exit(return_code)
        
    print("\n--- Processing Complete ---")
    print(f"Clean images are in: {output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Full pipeline: Scrape -> Remove Watermarks')
    parser.add_argument('url', help='The URL of the aircraft listing')
    args = parser.parse_args()
    
    output_dir = run_scraper(args.url)
    print(f"Scraped data to: {output_dir}")
    
    run_cleaner(output_dir)

if __name__ == "__main__":
    main()
