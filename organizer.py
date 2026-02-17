import concurrent.futures
import json
import logging
import re
from pathlib import Path
from typing import List, Dict, Set, Optional, Any
from urllib.parse import urlparse

import requests
import urllib3
from bs4 import BeautifulSoup
from tqdm import tqdm
import ollama

# Initialize module-level logger
logger = logging.getLogger(__name__)

class BookmarkOrganizer:
    """
    Organizes bookmarks by fetching metadata, detecting dead links, 
    and classifying content using a local LLM.
    """

    # Constants
    HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5'
    }
    TIMEOUT = 10
    MAX_DOWNLOAD_SIZE = 500_000  # 500KB

    def __init__(
        self, 
        model_name: str = "gpt-oss", 
        max_threads: int = 10, 
        user_categories: Optional[List[str]] = None, 
        extra_tags: Optional[str] = None, 
        strict_categories: bool = False, 
        debug: bool = False
    ):
        self.model = model_name
        self.max_threads = max_threads
        self.debug = debug
        self.strict_categories = strict_categories
        
        self.bookmarks: List[Dict[str, Any]] = []
        self.broken_bookmarks: List[Dict[str, Any]] = []
        self.seen_urls: Set[str] = set()
        
        self.user_categories = user_categories if user_categories else []
        self.final_categories: List[str] = []
        self.category_map: Dict[str, str] = {}
        self.classified_data: Dict[str, List[Dict[str, Any]]] = {}
        
        # Parse tags
        self.extra_tags = [t.strip() for t in extra_tags.split(",")] if extra_tags else []
        self.allowed_tags_set = set(t.lower() for t in self.extra_tags)

    def load_html_files(self, file_paths: List[str]) -> None:
        """Parses input HTML bookmark files."""
        logger.info(f"📂 Processing {len(file_paths)} input file(s)...")
        new_added = 0
        
        for file_path in file_paths:
            path = Path(file_path)
            if not path.exists():
                logger.warning(f"⚠️ Warning: File not found: {path}")
                continue
            
            try:
                with path.open("r", encoding="utf-8") as f:
                    soup = BeautifulSoup(f.read(), "html.parser")
                
                for link in soup.find_all("a"):
                    url = link.get("href")
                    if not url:
                        continue

                    clean_url = url.rstrip('/')
                    if clean_url not in self.seen_urls:
                        self.seen_urls.add(clean_url)
                        
                        domain = urlparse(url).netloc.replace('www.', '')
                        title = link.text.strip() or domain
                        
                        self.bookmarks.append({
                            "title": title,
                            "url": url,
                            "domain": domain,
                            "add_date": link.get("add_date", ""),
                            "description": "", 
                            "tags": [],
                            "dead_link": False,
                            "error_reason": None
                        })
                        new_added += 1
            except Exception as e:
                logger.error(f"Error reading {file_path}: {e}")

        logger.info(f"✅ Loaded {new_added} unique bookmarks.")

    def enrich_data(self, filter_broken: bool = False) -> None:
        """Fetches metadata for all bookmarks concurrently."""
        if not self.bookmarks:
            return

        logger.info(f"🌍 Visiting websites ({self.max_threads} threads)...")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            # Use map to preserve order, wrap in list to execute immediately
            results = list(tqdm(executor.map(self._fetch_single_bookmark, self.bookmarks), total=len(self.bookmarks)))
        
        if filter_broken:
            self.bookmarks = []
            for b in results:
                if b.get('dead_link'):
                    self.broken_bookmarks.append(b)
                else:
                    self.bookmarks.append(b)
            logger.info(f"📉 Removed {len(self.broken_bookmarks)} broken links.")
        else:
            self.bookmarks = results

    def _fetch_single_bookmark(self, bookmark: Dict[str, Any]) -> Dict[str, Any]:
        """Worker function to fetch metadata for a single bookmark."""
        if not bookmark['url'].startswith('http'):
            return bookmark

        try:
            with requests.get(
                bookmark['url'], 
                headers=self.HEADERS, 
                timeout=self.TIMEOUT, 
                verify=False, 
                stream=True
            ) as response:
                
                if response.status_code >= 400:
                    bookmark['dead_link'] = True
                    bookmark['error_reason'] = f"HTTP {response.status_code}"
                    return bookmark

                content_type = response.headers.get('Content-Type', '').lower()
                if 'text/html' not in content_type:
                    return bookmark

                # Download limited content
                content = b""
                for chunk in response.iter_content(chunk_size=4096):
                    content += chunk
                    if len(content) > self.MAX_DOWNLOAD_SIZE:
                        break
                
                self._extract_metadata_from_soup(bookmark, content)

        except Exception as e:
            bookmark['dead_link'] = True
            bookmark['error_reason'] = str(e)
            if self.debug:
                logger.debug(f"❌ Dead Link {bookmark['url']}: {e}")
            
        return bookmark

    def _extract_metadata_from_soup(self, bookmark: Dict[str, Any], html_content: bytes) -> None:
        """Parses HTML content to update bookmark title and description."""
        try:
            soup = BeautifulSoup(html_content, "html.parser")

            # Extract Description
            desc_candidates = [
                soup.find("meta", property="og:description"),
                soup.find("meta", attrs={"name": "twitter:description"}),
                soup.find("meta", attrs={"name": "description"}),
            ]
            
            desc_text = ""
            for tag in desc_candidates:
                if tag and tag.get("content"):
                    desc_text = tag["content"]
                    break
            
            # Fallback to first paragraph
            if not desc_text:
                first_p = soup.find('p')
                if first_p:
                    desc_text = first_p.get_text()

            if desc_text:
                clean_desc = " ".join(desc_text.split())
                bookmark['description'] = clean_desc[:600]

            # Extract Title
            title_text = ""
            og_title = soup.find("meta", property="og:title")
            if og_title and og_title.get("content"):
                title_text = og_title["content"]
            elif soup.title and soup.title.string:
                title_text = soup.title.string

            if title_text and len(title_text) > len(bookmark['title']):
                bookmark['title'] = title_text.strip()[:150]

        except Exception as e:
            if self.debug:
                logger.debug(f"Parser error for {bookmark['url']}: {e}")

    def save_broken_links(self, filename: str) -> None:
        """Exports broken links to a JSON file."""
        if not self.broken_bookmarks:
            logger.info("🎉 No broken links found.")
            return

        logger.info(f"🗑️ Saving {len(self.broken_bookmarks)} broken links to {filename}...")
        
        data_to_save = [
            {
                "url": b['url'],
                "title": b['title'],
                "error": b.get('error_reason', 'Unknown Error'),
                "original_date": b.get('add_date')
            }
            for b in self.broken_bookmarks
        ]
        
        try:
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(data_to_save, f, indent=4)
            logger.info("✅ Broken links saved.")
        except IOError as e:
            logger.error(f"Failed to save broken links: {e}")

    def generate_categories_from_all(self, batch_size: int = 40, existing_categories: Optional[List[str]] = None) -> None:
        """
        Analyzes ALL bookmarks using Map-Reduce to generate a clean category list.
        If existing_categories are provided, it AUGMENTS them with missing topics.
        """
        if not self.bookmarks:
            logger.warning("⚠️ No data to analyze.")
            return

        mode_str = "AUGMENTING user categories" if existing_categories else "GENERATING from scratch"
        logger.info(f"🧠 Deep analysis ({mode_str})...")
        
        # --- PHASE 1: MAP (Collect suggestions from batches) ---
        all_suggested_categories = []
        chunks = [self.bookmarks[i:i + batch_size] for i in range(0, len(self.bookmarks), batch_size)]
        
        logger.info(f"   -> Processing {len(chunks)} data blocks...")
        
        for i, chunk in enumerate(tqdm(chunks, desc="Analyzing Topics")):
            chunk_text = "\n".join([f"- {b['title']}" for b in chunk])
            
            prompt = f"""
            Analyze these bookmark titles and suggest 3-5 general categories.
            Return ONLY a JSON list of strings.
            
            TITLES:
            {chunk_text}
            
            JSON OUTPUT:
            """
            
            try:
                response = ollama.chat(
                    model=self.model, 
                    format='json', 
                    messages=[{'role': 'user', 'content': prompt}]
                )
                
                cats = json.loads(response['message']['content'])
                if isinstance(cats, dict): cats = list(cats.values())[0]
                if isinstance(cats, list): all_suggested_categories.extend([str(c) for c in cats])
                    
            except Exception as e:
                if self.debug: logger.debug(f"Error in batch {i}: {e}")
                continue

        # --- PHASE 2: REDUCE (Consolidate and Merge) ---
        logger.info(f"🔍 Found {len(all_suggested_categories)} raw suggestions. Consolidating...")
        
        unique_raw_cats = list(set(all_suggested_categories))
        cats_list_str = ", ".join(unique_raw_cats)
        
        # Adjust prompt based on whether we have user categories
        if existing_categories:
            user_cat_str = ", ".join(existing_categories)
            consolidation_prompt = f"""
            You are a Taxonomy Expert.
            
            EXISTING USER CATEGORIES (PRESERVE THESE): 
            {user_cat_str}

            NEW DETECTED TOPICS:
            {cats_list_str}
            
            TASK:
            1. Start with the EXISTING categories.
            2. Examine the NEW detected topics.
            3. If a topic fits into an existing category, MERGE it (ignore it).
            4. If a topic is NEW and important (e.g., user missed "Cooking"), ADD it as a new category.
            5. Return a single combined JSON list of strings.
            
            JSON OUTPUT:
            """
        else:
            consolidation_prompt = f"""
            You are a Taxonomy Expert. I have a chaotic list of categories from bookmarks.
            
            RAW LIST:
            {cats_list_str}
            
            TASK:
            1. Merge synonyms (e.g., "Dev", "Coding" -> "Development").
            2. Group items into broader categories.
            3. Create a final clean list of 10-15 distinct categories.
            4. Return ONLY a JSON list of strings.
            
            JSON OUTPUT:
            """
        
        try:
            response = ollama.chat(
                model=self.model, 
                format='json', 
                messages=[{'role': 'user', 'content': consolidation_prompt}]
            )
            
            final_cats = json.loads(response['message']['content'])
            if isinstance(final_cats, dict): final_cats = list(final_cats.values())[0]
            
            if isinstance(final_cats, list):
                self.final_categories = sorted([str(c).title() for c in final_cats])
                if "Uncategorized" not in self.final_categories:
                    self.final_categories.append("Uncategorized")
                
                self.category_map = {c.lower(): c for c in self.final_categories}
                
                logger.info("✨ Final Categories Structure:")
                for c in self.final_categories:
                    logger.info(f"   - {c}")
            else:
                raise ValueError("LLM returned non-list format")
                
        except Exception as e:
            logger.error(f"❌ Error during consolidation: {e}")
            if existing_categories:
                self.final_categories = existing_categories + ["Uncategorized"]
            else:
                self.final_categories = ["Uncategorized"]
            self.category_map = {c.lower(): c for c in self.final_categories}

    def define_categories(self) -> None:
        """Sets up the classification categories."""
        if not self.bookmarks:
            return

        # Case 1: Strict Mode (User defined ONLY)
        if self.strict_categories and self.user_categories:
            logger.info(f"🔒 STRICT MODE: Using ONLY user categories: {self.user_categories}")
            self.final_categories = list(self.user_categories)
            if "Uncategorized" not in self.final_categories:
                self.final_categories.append("Uncategorized")
            self.category_map = {c.lower(): c for c in self.final_categories}
        
        # Case 2: Augment Mode (User defined + AI Auto-discovery)
        elif self.user_categories:
            logger.info(f"✨ AUGMENT MODE: Combining user categories with AI discovery...")
            self.generate_categories_from_all(existing_categories=self.user_categories)
            
        # Case 3: Full Auto Mode (No user input)
        else:
            logger.info("🧠 AUTO MODE: Generating categories from scratch...")
            self.generate_categories_from_all()

    def detect_tags_deterministically(self, text: str) -> List[str]:
        """Scans text for pre-defined user tags."""
        found_tags = set()
        text_lower = text.lower()
        
        for tag in self.allowed_tags_set:
            if re.search(r'\b' + re.escape(tag) + r'\b', text_lower):
                found_tags.add(tag)
        return list(found_tags)

    def classify_bookmarks(self, batch_size: int = 5) -> None:
        """Classifies bookmarks in batches using Ollama."""
        if not self.bookmarks:
            logger.warning("⚠️ No valid bookmarks to classify.")
            return
        
        logger.info("⚡ Classifying bookmarks...")
        
        for cat in self.final_categories:
            self.classified_data[cat] = []
        self.classified_data["Uncategorized"] = []

        total_batches = (len(self.bookmarks) + batch_size - 1) // batch_size
        
        for i in tqdm(range(0, len(self.bookmarks), batch_size), total=total_batches):
            batch = self.bookmarks[i:i+batch_size]
            self._process_classification_batch(batch)

    def _process_classification_batch(self, batch: List[Dict[str, Any]]) -> None:
        """Helper to process a single batch of bookmarks with LLM."""
        batch_input = []
        
        for idx, b in enumerate(batch):
            full_text = f"{b['title']} {b['description']} {b['url']}"
            found_keywords = self.detect_tags_deterministically(full_text)
            b['tags'] = found_keywords
            
            batch_input.append({
                "id": idx, 
                "title": b['title'], 
                "desc": b['description'][:300], 
                "url": b['url'][:60],
                "detected_keywords": found_keywords 
            })

        prompt = (
            f"You are a Classifier.\n"
            f"Allowed Categories: {json.dumps(self.final_categories)}\n\n"
            f"INPUT ITEMS:\n{json.dumps(batch_input)}\n\n"
            "INSTRUCTIONS:\n"
            "1. Analyze 'title', 'desc', and 'url'.\n"
            "2. CATEGORY: Pick the single best category from the list.\n"
            "3. TAGS: Output a list of lowercase strings.\n"
            "   - MUST include 'detected_keywords'.\n"
            "   - GENERATE NEW TAGS based on content.\n"
            "4. Return JSON List.\n\n"
            "OUTPUT JSON:"
        )

        try:
            response = ollama.chat(
                model=self.model, 
                format='json', 
                messages=[{'role': 'user', 'content': prompt}]
            )
            self._parse_llm_response(batch, response['message']['content'])

        except Exception as e:
            if self.debug:
                logger.debug(f"[DEBUG] Classification Error: {e}")
            self._save_batch_uncategorized(batch)

    def _parse_llm_response(self, batch: List[Dict], json_content: str) -> None:
        """Parses LLM JSON response and assigns categories."""
        try:
            data = json.loads(json_content)
            results = []
            
            if isinstance(data, list):
                results = data
            elif isinstance(data, dict):
                for v in data.values():
                    if isinstance(v, list):
                        results = v
                        break

            processed_ids = set()
            
            if len(results) == len(batch) and 'id' not in results[0]:
                for idx, res in enumerate(results):
                    res['id'] = idx

            for m in results:
                if not isinstance(m, dict): continue

                idx = m.get('id')
                if idx is None or not isinstance(idx, int) or not (0 <= idx < len(batch)):
                    continue

                processed_ids.add(idx)
                
                raw_cat = str(m.get('category', 'Uncategorized')).lower()
                cat = self.category_map.get(raw_cat, "Uncategorized")
                
                ai_tags = m.get('tags', [])
                if isinstance(ai_tags, str): 
                    ai_tags = ai_tags.split(',')
                
                current_tags = set(batch[idx]['tags'])
                if isinstance(ai_tags, list):
                    for t in ai_tags:
                        t_clean = str(t).strip().lower()
                        if 1 < len(t_clean) < 25:
                            current_tags.add(t_clean)
                
                batch[idx]['tags'] = list(current_tags)
                self.classified_data[cat].append(batch[idx])
            
            for idx in range(len(batch)):
                if idx not in processed_ids:
                    self._save_uncategorized(batch[idx])

        except json.JSONDecodeError:
            self._save_batch_uncategorized(batch)

    def _save_uncategorized(self, bookmark: Dict[str, Any]) -> None:
        self.classified_data["Uncategorized"].append(bookmark)

    def _save_batch_uncategorized(self, batch: List[Dict[str, Any]]) -> None:
        for b in batch: 
            self._save_uncategorized(b)

    def export_html(self, output_file: str) -> None:
        """Generates the final Netscape HTML bookmark file."""
        logger.info(f"💾 Exporting valid bookmarks to {output_file}...")
        
        lines = [
            "<!DOCTYPE NETSCAPE-Bookmark-file-1>",
            '<META HTTP-EQUIV="Content-Type" CONTENT="text/html; charset=UTF-8">',
            "<TITLE>Bookmarks</TITLE>",
            "<H1>Bookmarks</H1>",
            "<DL><p>"
        ]
        
        sorted_cats = sorted([c for c in self.classified_data.keys() if c != "Uncategorized"])
        if "Uncategorized" in self.classified_data:
            sorted_cats.append("Uncategorized")

        for cat in sorted_cats:
            items = self.classified_data[cat]
            if not items:
                continue
                
            lines.append(f"    <DT><H3>{cat}</H3><DL><p>")
            
            for item in items:
                add_date = f' ADD_DATE="{item.get("add_date")}"' if item.get("add_date") else ""
                
                tags = item.get("tags", [])
                tags_attr = f' TAGS="{", ".join(tags)}"' if tags else ""
                
                link_line = f'        <DT><A HREF="{item["url"]}"{add_date}{tags_attr}>{item["title"]}</A>'
                lines.append(link_line)
                
            lines.append("    </DL><p>")
            
        lines.append("</DL><p>")
        
        try:
            with open(output_file, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            logger.info("✅ Export Complete.")
        except IOError as e:
            logger.error(f"Failed to write output file: {e}")