import argparse
import logging
import urllib3
from organizer import BookmarkOrganizer

def main():
    parser = argparse.ArgumentParser(description="Organize bookmarks using LLM.")
    parser.add_argument("--input", nargs='+', default=["bookmarks.html"], help="Input HTML bookmark files")
    parser.add_argument("--output", default="organized_bookmarks.html", help="Output HTML file")
    parser.add_argument("--model", default="gpt-oss", help="Ollama model name")
    
    # Optional categories
    parser.add_argument("--categories", type=str, help="Comma-separated categories")
    
    parser.add_argument("--tags", type=str, default="", help="Comma-separated known tags to watch for")
    parser.add_argument("--skip-enrich", action="store_true", help="Skip web scraping")
    parser.add_argument("--save-broken", type=str, help="File path to save broken links JSON")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--strict-categories", action="store_true", help="Prevent adding new categories in Augment Mode")

    args = parser.parse_args()
    
    # Configure Logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger("organizer") # Get the logger for the module
    
    if args.debug:
        logger.setLevel(logging.DEBUG)
        logging.getLogger().setLevel(logging.DEBUG)

    # Suppress SSL warnings
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    user_cats = [c.strip() for c in args.categories.split(",")] if args.categories else None
    
    organizer = BookmarkOrganizer(
        model_name=args.model, 
        user_categories=user_cats, 
        extra_tags=args.tags,
        strict_categories=args.strict_categories,
        debug=args.debug
    )
    
    try:
        organizer.load_html_files(args.input)
        
        if args.skip_enrich:
            if args.save_broken:
                logger.warning("⚠️ WARNING: --save-broken ignored because --skip-enrich is active.")
        else:
            filter_flag = bool(args.save_broken)
            organizer.enrich_data(filter_broken=filter_flag)
            
            if args.save_broken:
                organizer.save_broken_links(args.save_broken)
        
        organizer.define_categories()
        organizer.classify_bookmarks()
        organizer.export_html(args.output)
        
    except KeyboardInterrupt:
        logger.info("\n🛑 Process interrupted by user.")
    except Exception as e:
        logger.critical(f"❌ Critical Error: {e}", exc_info=args.debug)

if __name__ == "__main__":
    main()