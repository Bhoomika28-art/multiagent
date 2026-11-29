import os
import sys
from dotenv import load_dotenv
from pipeline import run_pipeline

load_dotenv()


def main():
    print("=" * 65)
    print("      🔬 Multi-Agent Research System (CLI Runner)")
    print("=" * 65)

    # Check for API keys
    groq_key = os.getenv("GROQ_API_KEY")
    tavily_key = os.getenv("TAVILY_API_KEY")

    if not groq_key:
        print("\n[!] Notice: GROQ_API_KEY is not set in your environment or .env file.")
        entered_key = input("Enter your Groq API Key (or press Enter to exit): ").strip()
        if not entered_key:
            print("Error: A valid Groq API Key is required to run the agents. Exiting.")
            sys.exit(1)
        os.environ["GROQ_API_KEY"] = entered_key
        groq_key = entered_key

    if not tavily_key:
        print("\n[*] Notice: TAVILY_API_KEY is not set. Web search tool will be limited.")
        entered_tavily = input("Enter your Tavily API Key (or press Enter to continue without web search): ").strip()
        if entered_tavily:
            os.environ["TAVILY_API_KEY"] = entered_tavily

    try:
        topic = input("\nEnter your research topic: ").strip()
        while not topic:
            print("Topic cannot be empty.")
            topic = input("Enter your research topic: ").strip()

        # Run multi-agent pipeline
        results = run_pipeline(topic, max_revisions=1)

        # Offer to save output to disk
        print("\n" + "-" * 65)
        save_choice = input("Do you want to save this report to a markdown file? (Y/n): ").strip().lower()
        if save_choice in ("", "y", "yes"):
            safe_filename = "".join(c for c in topic[:40] if c.isalnum() or c in (" ", "_", "-")).rstrip()
            safe_filename = f"{safe_filename.replace(' ', '_').lower()}_report.md"
            with open(safe_filename, "w", encoding="utf-8") as f:
                f.write(results["report"])
            print(f"✓ Report successfully saved to: {safe_filename}")

        print("\nDone! Thank you for using Multi-Agent Research System.")

    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user. Exiting.")
        sys.exit(0)
    except Exception as e:
        print(f"\n[!] Pipeline Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
