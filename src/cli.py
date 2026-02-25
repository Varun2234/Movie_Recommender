# src/cli.py
"""
Command-line interface for the Movie Recommendation Engine.
"""

import argparse
import logging
import sys
from pathlib import Path

from tabulate import tabulate

from src.data_loader import DataLoader
from src.recommender import MovieRecommender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def create_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        description="Movie Recommendation Engine CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --movie "The Dark Knight" --count 5
  python cli.py --movie "Inception" --count 10 --hybrid
  python cli.py --genre "Sci-Fi" --count 10
        """
    )
    
    parser.add_argument(
        "--movie",
        type=str,
        help="Movie title to get recommendations for"
    )
    
    parser.add_argument(
        "--genre",
        type=str,
        help="Genre to get top movies for (comma-separated for multiple)"
    )
    
    parser.add_argument(
        "--count", "-n",
        type=int,
        default=10,
        help="Number of recommendations (default: 10)"
    )
    
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Use hybrid scoring (content + rating)"
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing dataset files"
    )
    
    return parser


def format_recommendations(recommendations: list[dict], hybrid: bool = False) -> str:
    """Format recommendations as a pretty table."""
    if not recommendations:
        return "No recommendations found."
    
    headers = ["#", "Title", "Genres", "Director", "Rating", "Similarity"]
    if hybrid:
        headers.append("Hybrid Score")
    
    rows = []
    for i, rec in enumerate(recommendations, 1):
        genres = ", ".join(rec['genres'][:3])  # Limit genres displayed
        row = [
            i,
            rec['title'][:40],  # Limit title length
            genres[:30],
            rec['director'][:20] if rec['director'] else "N/A",
            f"{rec['vote_average']:.1f}",
            f"{rec['similarity_score']:.4f}"
        ]
        if hybrid:
            row.append(f"{rec['hybrid_score']:.4f}")
        rows.append(row)
    
    return tabulate(rows, headers=headers, tablefmt="grid")


def main() -> int:
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.movie and not args.genre:
        parser.print_help()
        print("\nError: Must specify either --movie or --genre")
        return 1
    
    # Initialize components
    data_dir = Path(args.data_dir)
    
    try:
        logger.info("Loading data...")
        loader = DataLoader(
            data_dir / "tmdb_5000_movies.csv",
            data_dir / "tmdb_5000_credits.csv"
        )
        loader.load_data()
        df = loader.clean_data()
        
        logger.info("Initializing recommender...")
        recommender = MovieRecommender()
        recommender.fit(df)
        
        if args.movie:
            print(f"\n🎬 Getting recommendations for: '{args.movie}'")
            print(f"Count: {args.count}, Hybrid: {args.hybrid}\n")
            
            try:
                recommendations = recommender.get_recommendations(
                    title=args.movie,
                    n=args.count,
                    hybrid=args.hybrid
                )
                print(format_recommendations(recommendations, hybrid=args.hybrid))
                
            except ValueError as e:
                print(f"\n❌ Error: {e}")
                # Suggest similar titles
                suggestions = recommender.search_movies(args.movie, limit=5)
                if suggestions:
                    print("\nDid you mean:")
                    for s in suggestions:
                        print(f"  - {s['title']}")
                return 1
        
        elif args.genre:
            genres = [g.strip() for g in args.genre.split(",")]
            print(f"\n🎭 Top movies in genre(s): {', '.join(genres)}")
            print(f"Count: {args.count}\n")
            
            recommendations = recommender.get_genre_recommendations(
                genres=genres,
                n=args.count
            )
            
            if recommendations:
                headers = ["#", "Title", "Genres", "Director", "Rating", "Year"]
                rows = []
                for i, rec in enumerate(recommendations, 1):
                    genres_str = ", ".join(rec['genres'][:2])
                    rows.append([
                        i,
                        rec['title'][:40],
                        genres_str[:25],
                        rec['director'][:20] if rec['director'] else "N/A",
                        f"{rec['vote_average']:.1f}",
                        rec['release_year'] or "N/A"
                    ])
                print(tabulate(rows, headers=headers, tablefmt="grid"))
            else:
                print("No movies found for the specified genre(s).")
        
        print()  # Empty line at end
        return 0
        
    except FileNotFoundError as e:
        print(f"\n❌ Data file not found: {e}")
        print("Please ensure the TMDB dataset files are in the data/ directory.")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        print(f"\n❌ An error occurred: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())