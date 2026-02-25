# src/api.py
"""
REST API for the Movie Recommendation Engine using FastAPI.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.data_loader import DataLoader        
from src.feature_engine import FeatureEngine    
from src.recommender import MovieRecommender 

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global variables for lifespan management
recommender: Optional[MovieRecommender] = None


class RecommendationResponse(BaseModel):
    """Response model for recommendations."""
    title: str
    genres: list[str]
    director: str
    vote_average: float
    similarity_score: float
    hybrid_score: Optional[float] = None


class MovieDetailResponse(BaseModel):
    """Response model for movie details."""
    id: int
    title: str
    overview: str
    genres: list[str]
    keywords: list[str]
    cast: list[str]
    director: str
    vote_average: float
    vote_count: int
    release_date: Optional[str] = None


class MovieSearchResponse(BaseModel):
    """Response model for movie search."""
    id: int
    title: str
    genres: list[str]
    director: str
    vote_average: float
    release_year: Optional[int] = None


class APIResponse(BaseModel):
    """Standard API response wrapper."""
    success: bool
    data: list | dict
    meta: dict = Field(default_factory=dict)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - load data on startup."""
    global recommender
    
    logger.info("Starting up... Loading movie data...")
    
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    
    try:
        loader = DataLoader(
            data_dir / "tmdb_5000_movies.csv",
            data_dir / "tmdb_5000_credits.csv"
        )
        loader.load_data()
        df = loader.clean_data()
        
        recommender = MovieRecommender()
        recommender.fit(df)
        
        logger.info(f"Loaded {len(df)} movies successfully.")
        
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        raise
    
    yield
    
    # Cleanup
    logger.info("Shutting down...")


app = FastAPI(
    title="Movie Recommendation Engine API",
    description="Content-based movie recommendation system using TMDB 5000 dataset",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=APIResponse)
async def health_check():
    """Health check endpoint."""
    return APIResponse(
        success=True,
        data={"status": "healthy", "movies_loaded": len(recommender.movies_df) if recommender else 0},
        meta={"version": "1.0.0"}
    )


@app.get("/api/recommend", response_model=APIResponse)
async def get_recommendations(
    movie: str = Query(..., description="Movie title to base recommendations on"),
    count: int = Query(10, ge=1, le=50, description="Number of recommendations"),
    hybrid: bool = Query(False, description="Use hybrid scoring (content + rating)"),
    rating_weight: float = Query(0.3, ge=0, le=1, description="Weight for rating in hybrid score")
):
    """
    Get movie recommendations based on content similarity.
    
    - **movie**: Title of the movie to find similar movies for
    - **count**: Number of recommendations (1-50)
    - **hybrid**: Enable hybrid scoring combining similarity and rating
    - **rating_weight**: Weight for rating when using hybrid mode (0-1)
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    try:
        recommendations = recommender.get_recommendations(
            title=movie,
            n=count,
            hybrid=hybrid,
            rating_weight=rating_weight
        )
        
        return APIResponse(
            success=True,
            data=recommendations,
            meta={
                "count": len(recommendations),
                "query": movie,
                "hybrid": hybrid
            }
        )
        
    except ValueError as e:
        # Movie not found
        suggestions = recommender.search_movies(movie, limit=5)
        raise HTTPException(
            status_code=404,
            detail={
                "message": str(e),
                "suggestions": [s['title'] for s in suggestions] if suggestions else []
            }
        )


@app.get("/api/recommend/genre", response_model=APIResponse)
async def get_genre_recommendations(
    genre: str = Query(..., description="Genre name(s), comma-separated for multiple"),
    count: int = Query(10, ge=1, le=50, description="Number of recommendations"),
    min_votes: int = Query(50, ge=0, description="Minimum vote count for reliability")
):
    """
    Get top movies by genre(s).
    
    - **genre**: Single genre or comma-separated list (e.g., "Sci-Fi" or "Sci-Fi,Action")
    - **count**: Number of movies to return (1-50)
    - **min_votes**: Minimum number of votes for inclusion (filter out obscure movies)
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    genres = [g.strip() for g in genre.split(",")]
    recommendations = recommender.get_genre_recommendations(
        genres=genres,
        n=count,
        min_votes=min_votes
    )
    
    return APIResponse(
        success=True,
        data=recommendations,
        meta={
            "count": len(recommendations),
            "genres": genres,
            "min_votes": min_votes
        }
    )


@app.get("/api/movies", response_model=APIResponse)
async def search_movies(
    q: str = Query(..., description="Search query"),
    limit: int = Query(20, ge=1, le=100, description="Maximum results"),
    page: int = Query(1, ge=1, description="Page number")
):
    """
    Search movies by title (partial match, case-insensitive).
    
    - **q**: Search query string
    - **limit**: Results per page (1-100)
    - **page**: Page number for pagination
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    results = recommender.search_movies(q, limit=limit)
    
    # Simple pagination
    start_idx = (page - 1) * limit
    paginated_results = results[start_idx:start_idx + limit]
    
    return APIResponse(
        success=True,
        data=paginated_results,
        meta={
            "query": q,
            "page": page,
            "limit": limit,
            "total_results": len(results),
            "returned": len(paginated_results)
        }
    )


@app.get("/api/movies/{movie_id}", response_model=APIResponse)
async def get_movie_details(movie_id: int):
    """
    Get detailed information about a specific movie by ID.
    
    - **movie_id**: TMDB movie ID
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    details = recommender.get_movie_details(movie_id)
    
    if details is None:
        raise HTTPException(status_code=404, detail=f"Movie with ID {movie_id} not found")
    
    return APIResponse(
        success=True,
        data=details,
        meta={"movie_id": movie_id}
    )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handle unexpected exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    raise HTTPException(status_code=500, detail="Internal server error")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)